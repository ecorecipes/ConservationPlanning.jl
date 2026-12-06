module ConservationPlanningBiodiversityMetricsExt

using BiodiversityMetrics: BiodiversityMetrics, PhyloTree, dark_diversity, faith_pd,
    functional_diversity, parse_newick, species_contributions
using ConservationPlanning: ConservationPlanning, AbsoluteTarget, ConservationProblem,
    MaxCoverageObjective, PlanSpecificationError

function _conception_name_for_q(q::Float64)
    if q == 0.0
        return :richness_q0
    elseif abs(q - 1.0) < 1.0e-10
        return :shannon_q1
    elseif q == 2.0
        return :simpson_q2
    elseif isinf(q)
        return :hill_qInf
    elseif isinteger(q)
        return Symbol(:hill_q, Int(round(q)))
    else
        return Symbol(:hill_q, replace(string(q), "." => "_"))
    end
end

function _contribution_matrix(M_comm::Matrix{Float64}, metric::Symbol, q::Float64)
    N, S = size(M_comm)
    R = zeros(Float64, N, S)
    for i in 1:N
        prof = species_contributions(view(M_comm, i, :); metric, q)
        sp_idx = prof.species_indices
        contrib = prof.contributions
        @inbounds for k in eachindex(sp_idx)
            R[i, sp_idx[k]] = contrib[k]
        end
    end
    return R
end

function _align_tree_columns(
        S::Int,
        tree::PhyloTree,
        species_names::Union{Nothing, Vector{Symbol}}
    )
    if species_names === nothing
        S == length(tree.tips) ||
            throw(
            PlanSpecificationError(
                "community has $S species but phylogeny has $(length(tree.tips)) tips; " *
                    "pass `species_names` to align by name"
            )
        )
        return collect(1:S)
    end
    lookup = Dict{Symbol, Int}(lbl => i for (i, lbl) in enumerate(tree.tips))
    perm = Vector{Int}(undef, S)
    for j in 1:S
        sp = species_names[j]
        haskey(lookup, sp) ||
            throw(
            PlanSpecificationError(
                "species :$sp not found among phylogeny tips $(tree.tips)"
            )
        )
        perm[j] = lookup[sp]
    end
    return perm
end

function _phylo_branch_problem(
        M_comm::Matrix{Float64},
        costs::Vector{Float64},
        budget::Float64,
        tree::PhyloTree,
        unit_names::Vector{Symbol},
        species_names::Union{Nothing, Vector{Symbol}}
    )
    N, S = size(M_comm)
    # Validate species-tree compatibility via BiodiversityMetrics.faith_pd
    faith_pd(M_comm, tree; species = species_names, include_root = true)
    col_to_tip = _align_tree_columns(S, tree, species_names)

    n_nodes = length(tree.parent)
    branch_nodes = Int[]
    branch_pos = zeros(Int, n_nodes)
    for u in 1:n_nodes
        u == tree.root && continue
        if tree.edge_length[u] > 0.0
            push!(branch_nodes, u)
            branch_pos[u] = length(branch_nodes)
        end
    end
    E = length(branch_nodes)
    E >= 1 ||
        throw(PlanSpecificationError("phylogenetic tree has no positive-length non-root branches"))

    R_pd = zeros(Float64, N, E)
    for i in 1:N
        for j in 1:S
            M_comm[i, j] > 0.0 || continue
            cur = tree.tip_indices[col_to_tip[j]]
            while cur != 0
                pos = branch_pos[cur]
                pos > 0 && (R_pd[i, pos] = 1.0)
                cur = tree.parent[cur]
            end
        end
    end

    fw = Float64[tree.edge_length[u] for u in branch_nodes]
    fnames = Symbol[
        isempty(tree.node_names[u]) ? Symbol(:branch_, u) :
            Symbol(:branch_, u, :_, tree.node_names[u])
            for u in branch_nodes
    ]
    return ConservationProblem(
        costs, R_pd;
        unit_names,
        feature_names = fnames,
        feature_weights = fw,
        targets = AbsoluteTarget(1.0),
        objective = MaxCoverageObjective(budget; mode = :capped)
    )
end

function ConservationPlanning.biodiversity_planning_suite(
        comm::AbstractMatrix{<:Real},
        costs::AbstractVector{<:Real};
        budget::Real,
        traits = nothing,
        tree = nothing,
        dark_method::Symbol = :beals,
        include_dark::Bool = true,
        q_orders::AbstractVector{<:Real} = [0.0, 1.0, 2.0],
        unit_names::Union{Nothing, AbstractVector} = nothing,
        species_names::Union{Nothing, AbstractVector} = nothing
    )
    N, S = size(comm)
    (N >= 1 && S >= 1) ||
        throw(PlanSpecificationError("comm must be non-empty, got size ($N, $S)"))
    length(costs) == N ||
        throw(
        PlanSpecificationError(
            "costs has length $(length(costs)), expected $N matching rows of comm"
        )
    )
    B = Float64(budget)
    (isfinite(B) && B >= 0.0) ||
        throw(ArgumentError("budget must be finite and nonnegative, got $budget"))
    dark_method in (:beals, :hypergeometric) ||
        throw(ArgumentError("dark_method must be :beals or :hypergeometric, got :$dark_method"))
    isempty(q_orders) &&
        throw(ArgumentError("q_orders must be non-empty"))

    M_comm = Matrix{Float64}(undef, N, S)
    for idx in eachindex(comm)
        v = Float64(comm[idx])
        (isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("comm entries must be finite and nonnegative, got $(comm[idx])"))
        M_comm[idx] = v
    end

    c_vec = Vector{Float64}(undef, N)
    for i in 1:N
        v = Float64(costs[i])
        (isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("costs[$i] must be finite and nonnegative, got $(costs[i])"))
        c_vec[i] = v
    end

    unames = unit_names === nothing ? Symbol[Symbol(:pu_, i) for i in 1:N] :
        Symbol[Symbol(u) for u in unit_names]
    length(unames) == N ||
        throw(PlanSpecificationError("unit_names has length $(length(unames)), expected $N"))
    allunique(unames) ||
        throw(PlanSpecificationError("unit_names must be distinct"))

    explicit_sp = species_names !== nothing
    snames = explicit_sp ? Symbol[Symbol(s) for s in species_names] :
        Symbol[Symbol(:sp_, j) for j in 1:S]
    length(snames) == S ||
        throw(PlanSpecificationError("species_names has length $(length(snames)), expected $S"))
    allunique(snames) ||
        throw(PlanSpecificationError("species_names must be distinct"))

    suite = Pair{Symbol, ConservationProblem}[]
    seen = Set{Symbol}()

    # 1. Taxonomic / Hill-order species-weighting conceptions
    for q_raw in q_orders
        qf = Float64(q_raw)
        (!isnan(qf) && qf >= 0.0) ||
            throw(ArgumentError("all q_orders must be nonnegative (or Inf), got $q_raw"))
        cname = _conception_name_for_q(qf)
        cname in seen && continue
        push!(seen, cname)
        if cname === :richness_q0
            R_q0 = _contribution_matrix(M_comm, :richness, 0.0)
            prob_q0 = ConservationProblem(
                c_vec, R_q0;
                unit_names = unames,
                feature_names = snames,
                targets = AbsoluteTarget(1.0),
                objective = MaxCoverageObjective(B; mode = :capped)
            )
            push!(suite, :richness_q0 => prob_q0)
        elseif cname === :shannon_q1
            R_q1 = _contribution_matrix(M_comm, :shannon, 1.0)
            prob_q1 = ConservationProblem(
                c_vec, R_q1;
                unit_names = unames,
                feature_names = snames,
                objective = MaxCoverageObjective(B; mode = :uncapped)
            )
            push!(suite, :shannon_q1 => prob_q1)
        elseif cname === :simpson_q2
            R_q2 = _contribution_matrix(M_comm, :simpson, 2.0)
            prob_q2 = ConservationProblem(
                c_vec, R_q2;
                unit_names = unames,
                feature_names = snames,
                objective = MaxCoverageObjective(B; mode = :uncapped)
            )
            push!(suite, :simpson_q2 => prob_q2)
        else
            R_q = _contribution_matrix(M_comm, :hill, qf)
            prob_q = ConservationProblem(
                c_vec, R_q;
                unit_names = unames,
                feature_names = snames,
                objective = MaxCoverageObjective(B; mode = :uncapped)
            )
            push!(suite, cname => prob_q)
        end
    end

    # 2. Dark-diversity-inclusive species-pool / restoration-potential conception
    if include_dark
        dd = dark_diversity(M_comm; method = dark_method)
        R_dark = Matrix{Float64}(undef, N, S)
        @inbounds for j in 1:S, i in 1:N
            obs = M_comm[i, j] > 0.0 ? 1.0 : 0.0
            R_dark[i, j] = clamp(obs + dd.dark_prob[i, j], 0.0, 1.0)
        end
        prob_dark = ConservationProblem(
            c_vec, R_dark;
            unit_names = unames,
            feature_names = snames,
            targets = AbsoluteTarget(1.0),
            objective = MaxCoverageObjective(B; mode = :capped)
        )
        push!(suite, :dark_inclusive => prob_dark)
    end

    # 3. Functional dispersion conception (Villéger et al. 2008; Laliberté & Legendre 2010)
    if traits !== nothing
        fd = functional_diversity(M_comm, traits)
        R_fdis = zeros(Float64, N, S)
        for i in 1:N
            fdis_i = fd.fdis[i]
            (isfinite(fdis_i) && fdis_i > 0.0) || continue
            row_sum = 0.0
            @inbounds for j in 1:S
                row_sum += M_comm[i, j]
            end
            row_sum > 0.0 || continue
            scale = fdis_i / row_sum
            @inbounds for j in 1:S
                v = M_comm[i, j]
                v > 0.0 && (R_fdis[i, j] = v * scale)
            end
        end
        prob_fdis = ConservationProblem(
            c_vec, R_fdis;
            unit_names = unames,
            feature_names = snames,
            objective = MaxCoverageObjective(B; mode = :uncapped)
        )
        push!(suite, :functional_fdis => prob_fdis)
    end

    # 4. Phylogenetic diversity conception (exact branch-length Faith's PD coverage)
    if tree !== nothing
        phylo_tree = if tree isa PhyloTree
            tree
        elseif tree isa AbstractString
            parse_newick(tree)
        else
            throw(
                ArgumentError(
                    "tree must be a BiodiversityMetrics.PhyloTree or Newick string, got $(typeof(tree))"
                )
            )
        end
        prob_pd = _phylo_branch_problem(
            M_comm, c_vec, B, phylo_tree, unames,
            explicit_sp ? snames : nothing
        )
        push!(suite, :phylogenetic_pd => prob_pd)
    end

    return suite
end

end # module ConservationPlanningBiodiversityMetricsExt
