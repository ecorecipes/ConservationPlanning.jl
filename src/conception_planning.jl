# Conception-pluralistic systematic reserve design and cross-conception auditing
# operationalising Newman & Peres-Neto (2026, Ecological Monographs, 10.1002/ecm.70098).

"""
    ConceptionReserveAudit

Immutable result of a conception-pluralistic systematic reserve design audit returned by
[`conception_reserve_audit`](@ref) (Newman & Peres-Neto 2026, *Ecological Monographs*).
Implements `Tables.jl` row access via [`conception_unit_table`](@ref).

Fields:
- `conception_names::Vector{Symbol}`: names of the `K` contested biodiversity conceptions
  audited.
- `solutions::Vector{ConservationSolution}`: optimal reserve plan solved for each
  conception (`length == K`).
- `selection_matrix::BitMatrix`: `K × N` binary selection indicators (`true` when planning
  unit `u` is selected under conception `k`).
- `selection_frequency::Vector{Float64}`: length-`N` fraction of conceptions selecting each
  planning unit, lying in `[0, 1]`.
- `consensus_units::Vector{Int}`: 1-based indices of planning units selected under **all**
  conceptions (`selection_frequency == 1.0`).
- `never_selected_units::Vector{Int}`: 1-based indices of planning units selected under
  **no** conception (`selection_frequency == 0.0`).
- `contested_units::Vector{Int}`: 1-based indices of planning units whose protection
  depends on which biodiversity conception is adopted (`0.0 < selection_frequency < 1.0`).
- `pairwise_jaccard::Matrix{Float64}`: symmetric `K × K` matrix of exact Jaccard overlaps
  `|S_i ∩ S_j| / |S_i ∪ S_j|` between selected site sets (`1.0` on the diagonal and
  between two empty selections).
- `cross_conception_achievement::Matrix{Float64}`: `K × K` matrix whose `(i, j)` entry is
  the fraction of conception `j`'s target or budget-constrained coverage objective achieved
  when deploying the optimal reserve network solved under conception `i` (`1.0` on the
  diagonal).
- `cross_conception_shortfall::Matrix{Float64}`: `K × K` nonnegative matrix
  `max(0.0, 1.0 - cross_conception_achievement[i, j])` quantifying how severely optimising
  conception `i` under-protects conception `j` (`0.0` on the diagonal; asymmetric in
  general).
- `total_costs::Vector{Float64}`: length-`K` total acquisition/management cost of each
  conception's optimal reserve plan.
- `unit_names::Vector{Symbol}`: length-`N` shared planning-unit identifiers.
"""
struct ConceptionReserveAudit
    conception_names::Vector{Symbol}
    solutions::Vector{ConservationSolution}
    selection_matrix::BitMatrix
    selection_frequency::Vector{Float64}
    consensus_units::Vector{Int}
    never_selected_units::Vector{Int}
    contested_units::Vector{Int}
    pairwise_jaccard::Matrix{Float64}
    cross_conception_achievement::Matrix{Float64}
    cross_conception_shortfall::Matrix{Float64}
    total_costs::Vector{Float64}
    unit_names::Vector{Symbol}
end

function _normalise_conception_problems(problems_by_conception)
    out = Pair{Symbol, ConservationProblem}[]
    if problems_by_conception isa NamedTuple
        for (k, v) in pairs(problems_by_conception)
            v isa ConservationProblem ||
                throw(
                ArgumentError(
                    "conception :$k must map to a ConservationProblem, got $(typeof(v))"
                )
            )
            push!(out, Symbol(k) => v)
        end
    elseif problems_by_conception isa AbstractDict
        for (k, v) in pairs(problems_by_conception)
            v isa ConservationProblem ||
                throw(
                ArgumentError(
                    "conception :$k must map to a ConservationProblem, got $(typeof(v))"
                )
            )
            push!(out, Symbol(k) => v)
        end
    elseif problems_by_conception isa AbstractVector
        for (idx, item) in enumerate(problems_by_conception)
            item isa Pair ||
                throw(
                ArgumentError(
                    "element $idx must be a `name => ConservationProblem` Pair, got $(typeof(item))"
                )
            )
            v = last(item)
            v isa ConservationProblem ||
                throw(
                ArgumentError(
                    "conception :$(first(item)) must map to a ConservationProblem, got $(typeof(v))"
                )
            )
            push!(out, Symbol(first(item)) => v)
        end
    else
        throw(
            ArgumentError(
                "problems_by_conception must be a NamedTuple, AbstractDict, or " *
                    "Vector of `name => ConservationProblem` pairs; got $(typeof(problems_by_conception))"
            )
        )
    end
    isempty(out) &&
        throw(
        PlanSpecificationError(
            "conception_reserve_audit requires at least one conception problem"
        )
    )
    cnames = Symbol[first(p) for p in out]
    allunique(cnames) ||
        throw(PlanSpecificationError("conception names must be distinct: $cnames"))
    return out
end

function _weighted_target_achievement(
        prob::ConservationProblem,
        x::AbstractVector{Float64}
    )
    T = resolve_targets(prob)
    rep = feature_representation(prob, x)
    fw = prob.feature_weights
    w_sum = sum(fw)
    acc = 0.0
    @inbounds for j in eachindex(T)
        tj = T[j]
        aj = tj <= 0.0 ? 1.0 : min(1.0, rep[j] / tj)
        acc += fw[j] * aj
    end
    return acc / w_sum
end

function _conception_raw_score(
        prob::ConservationProblem,
        obj::AbstractConservationObjective,
        x::AbstractVector{Float64}
    )
    M = n_features(prob)
    fw = prob.feature_weights
    if obj isa MaxUtilityObjective
        rep = feature_representation(prob, x)
        return dot(fw, rep)
    elseif obj isa MaxCoverageObjective
        mode = prob.targets === nothing ? :uncapped : obj.mode
        if mode === :uncapped
            rep = feature_representation(prob, x)
            return dot(fw, rep)
        elseif mode === :features
            rep = feature_representation(prob, x)
            met = _targets_met(prob, rep)
            acc = 0.0
            @inbounds for j in 1:M
                met[j] && (acc += fw[j])
            end
            return acc
        else
            A_c, L_c = _effective_linear_system(prob, Matrix{Float64}(prob.representation))
            lin_rep = Vector{Float64}(transpose(A_c) * x)
            acc = 0.0
            @inbounds for j in 1:M
                acc += fw[j] * min(L_c[j], lin_rep[j])
            end
            return acc
        end
    elseif obj isa MinSetObjective || obj isa MinShortfallObjective ||
            obj isa MinLargestShortfallObjective
        return _weighted_target_achievement(prob, x)
    elseif obj isa CVaRPortfolioObjective || obj isa RobustMinShortfallObjective
        prob.scenarios === nothing && return _weighted_target_achievement(prob, x)
        S = n_scenarios(prob)
        T = resolve_targets(prob)
        w_sum = sum(fw)
        acc = 0.0
        for sc in 1:S
            p_sc = with_parameters(prob, sc)
            rep_sc = feature_representation(p_sc, x)
            sc_ach = 0.0
            @inbounds for j in 1:M
                tj = T[j]
                aj = tj <= 0.0 ? 1.0 : min(1.0, rep_sc[j] / tj)
                sc_ach += fw[j] * aj
            end
            acc += prob.scenario_weights[sc] * (sc_ach / w_sum)
        end
        return acc
    else
        rep = feature_representation(prob, x)
        return dot(fw, rep)
    end
end

"""
    conception_reserve_audit(problems_by_conception;
                             optimizer,
                             objective = nothing,
                             budget = nothing,
                             time_limit = nothing,
                             mip_gap = nothing,
                             boundary_formulation::Symbol = :simple,
                             decision_type::Symbol = :binary,
                             silent::Bool = true) -> ConceptionReserveAudit
    conception_reserve_audit(problems_by_conception,
                             objective::AbstractConservationObjective;
                             optimizer, kwargs...) -> ConceptionReserveAudit

Audit systematic reserve designs across multiple contested biodiversity conceptions
(Newman & Peres-Neto 2026, *Ecological Monographs*).

Accepts a `NamedTuple`, `AbstractDict`, or `Vector{Pair}` mapping each conception name
(`Symbol`) to a single-zone [`ConservationProblem`](@ref) over the **same** planning units
(identical unit counts and `unit_names`). Solves every conception via [`solve_plan`](@ref),
partitions planning units into consensus (`selection_frequency == 1.0`), contested
(`0.0 < selection_frequency < 1.0`), and excluded (`selection_frequency == 0.0`) sites,
computes exact pairwise Jaccard overlap between selected reserve sets, and evaluates
asymmetric cross-conception achievement and shortfall matrices across all `(i, j)` pairs.

# Objective resolution
For each conception `k`:
1. If `objective` is passed explicitly, that [`AbstractConservationObjective`](@ref) is
   used.
2. Otherwise, if `budget` is passed, [`MaxCoverageObjective`](@ref)`(budget)` is used
   (`:capped` when `prob.targets !== nothing`, `:uncapped` otherwise).
3. Otherwise, `prob.objective` is used if attached (as on problems constructed by
   [`biodiversity_planning_suite`](@ref)).
4. Otherwise, if `prob.targets !== nothing`, [`MinSetObjective`](@ref) is used.

# Cross-conception achievement and shortfall
Entry `(i, j)` evaluates the reserve network solved under conception `i` against conception
`j`:
- For [`MinSetObjective`](@ref): feature-weight-averaged capped target achievement
  ``\\sum_m w_{j,m} \\min(1, r_m^{(i \\to j)} / T_{j,m}) / \\sum_m w_{j,m}``.
- For budget-constrained [`MaxCoverageObjective`](@ref) and [`MaxUtilityObjective`](@ref):
  ratio ``V_j(x^{(i)}) / V_j(x^{(j)})`` of conception `j`'s gross coverage or utility
  objective achieved by plan `i` relative to conception `j`'s own optimum.
- For shortfall objectives: ratio of weighted target achievement relative to conception
  `j`'s own optimal plan.

In all cases `cross_conception_shortfall[i, j] = max(0.0, 1.0 - cross_conception_achievement[i, j])`,
with `1.0` achievement and `0.0` shortfall on the diagonal.
"""
function conception_reserve_audit(
        problems_by_conception;
        optimizer,
        objective::Union{Nothing, AbstractConservationObjective} = nothing,
        budget::Union{Nothing, Real} = nothing,
        time_limit::Union{Nothing, Real} = nothing,
        mip_gap::Union{Nothing, Real} = nothing,
        boundary_formulation::Symbol = :simple,
        decision_type::Symbol = :binary,
        silent::Bool = true
    )
    items = _normalise_conception_problems(problems_by_conception)
    K = length(items)
    cnames = Symbol[first(p) for p in items]
    probs = ConservationProblem[last(p) for p in items]

    ref_prob = probs[1]
    N = n_units(ref_prob)
    ref_units = ref_prob.unit_names
    for k in 1:K
        pk = probs[k]
        pk.zones === nothing ||
            throw(
            PlanSpecificationError(
                "conception_reserve_audit supports single-zone problems only " *
                    "(conception :$(cnames[k]) has $(n_zones(pk)) zones)"
            )
        )
        n_units(pk) == N ||
            throw(
            PlanSpecificationError(
                "conception :$(cnames[k]) has $(n_units(pk)) planning units, " *
                    "expected $N matching :$(cnames[1])"
            )
        )
        pk.unit_names == ref_units ||
            throw(
            PlanSpecificationError(
                "conception :$(cnames[k]) has unit_names $(pk.unit_names), " *
                    "which differ from :$(cnames[1]) ($(ref_units))"
            )
        )
    end

    objs = Vector{AbstractConservationObjective}(undef, K)
    sols = Vector{ConservationSolution}(undef, K)
    for k in 1:K
        obj_k = _resolve_problem_objective(probs[k], objective, budget)
        objs[k] = obj_k
        sols[k] = solve_plan(
            probs[k], obj_k;
            optimizer, time_limit, mip_gap,
            boundary_formulation, decision_type, silent
        )
    end

    sel_mat = BitMatrix(undef, K, N)
    for k in 1:K
        xk = sols[k].selected
        @inbounds for u in 1:N
            sel_mat[k, u] = xk[u] > 0.5
        end
    end

    sel_freq = Vector{Float64}(undef, N)
    consensus = Int[]
    never_sel = Int[]
    contested = Int[]
    inv_K = 1.0 / Float64(K)
    for u in 1:N
        cnt = 0
        @inbounds for k in 1:K
            sel_mat[k, u] && (cnt += 1)
        end
        sel_freq[u] = Float64(cnt) * inv_K
        if cnt == K
            push!(consensus, u)
        elseif cnt == 0
            push!(never_sel, u)
        else
            push!(contested, u)
        end
    end

    jac = Matrix{Float64}(undef, K, K)
    for i in 1:K
        jac[i, i] = 1.0
        for j in (i + 1):K
            inter = 0
            uni = 0
            @inbounds for u in 1:N
                ai = sel_mat[i, u]
                bj = sel_mat[j, u]
                (ai && bj) && (inter += 1)
                (ai || bj) && (uni += 1)
            end
            v = uni == 0 ? 1.0 : Float64(inter) / Float64(uni)
            jac[i, j] = v
            jac[j, i] = v
        end
    end

    own_score = Float64[_conception_raw_score(probs[j], objs[j], sols[j].selected) for j in 1:K]
    ach = Matrix{Float64}(undef, K, K)
    sf = Matrix{Float64}(undef, K, K)
    for j in 1:K
        denom = own_score[j]
        obj_j = objs[j]
        for i in 1:K
            if i == j
                ach[i, j] = 1.0
                sf[i, j] = 0.0
            else
                val = _conception_raw_score(probs[j], obj_j, sols[i].selected)
                ratio = if obj_j isa MinSetObjective
                    val
                elseif denom > 0.0
                    val / denom
                else
                    1.0
                end
                if ratio < 0.0 && ratio > -1.0e-12
                    ratio = 0.0
                elseif ratio > 1.0 && ratio < 1.0 + 1.0e-12
                    ratio = 1.0
                end
                ach[i, j] = ratio
                sf[i, j] = max(0.0, 1.0 - ratio)
            end
        end
    end

    costs_vec = Float64[sols[k].cost for k in 1:K]
    return ConceptionReserveAudit(
        cnames,
        sols,
        sel_mat,
        sel_freq,
        consensus,
        never_sel,
        contested,
        jac,
        ach,
        sf,
        costs_vec,
        copy(ref_units)
    )
end

function conception_reserve_audit(
        problems_by_conception,
        objective::AbstractConservationObjective;
        optimizer,
        time_limit::Union{Nothing, Real} = nothing,
        mip_gap::Union{Nothing, Real} = nothing,
        boundary_formulation::Symbol = :simple,
        decision_type::Symbol = :binary,
        silent::Bool = true
    )
    return conception_reserve_audit(
        problems_by_conception;
        optimizer, objective, time_limit, mip_gap,
        boundary_formulation, decision_type, silent
    )
end

@inline function _conception_unit_status(cnt::Int, k::Int)
    if cnt == k
        return :consensus
    elseif cnt == 0
        return :excluded
    else
        return :contested
    end
end

function _make_conception_unit_row(
        col_names::Tuple{Vararg{Symbol}},
        unit_name::Symbol,
        freq::Float64,
        sel::BitMatrix,
        u::Int,
        K::Int
    )
    cnt = 0
    @inbounds for k in 1:K
        sel[k, u] && (cnt += 1)
    end
    st = _conception_unit_status(cnt, K)
    ind = ntuple(k -> sel[k, u], K)
    return NamedTuple{col_names}((unit_name, freq, st, ind...))
end

"""
    conception_unit_table(audit::ConceptionReserveAudit) -> Vector{<:NamedTuple}

Return a `Tables.jl`-compatible row table summarising every planning unit in `audit`:
- `unit::Symbol`: planning-unit identifier.
- `selection_frequency::Float64`: fraction of audited conceptions selecting the unit.
- `status::Symbol`: `:consensus` (selected under all conceptions), `:contested` (selected
  under some but not all conceptions), or `:excluded` (never selected).
- One `Bool` column per conception in `audit.conception_names` indicating whether that
  conception's optimal reserve selects the unit (prefixed with `conception_` only if a
  conception name collides with `:unit`, `:selection_frequency`, or `:status`).
"""
function conception_unit_table(audit::ConceptionReserveAudit)
    K = length(audit.conception_names)
    N = length(audit.unit_names)
    reserved = (:unit, :selection_frequency, :status)
    used = Set{Symbol}(reserved)
    c_cols = Vector{Symbol}(undef, K)
    for k in 1:K
        nm = audit.conception_names[k]
        col = nm in used ? Symbol(:conception_, nm) : nm
        while col in used
            col = Symbol(col, :_)
        end
        push!(used, col)
        c_cols[k] = col
    end
    col_names = (reserved..., c_cols...)
    N == 0 && return NamedTuple[]
    first_row = _make_conception_unit_row(
        col_names, audit.unit_names[1], audit.selection_frequency[1],
        audit.selection_matrix, 1, K
    )
    T = typeof(first_row)
    rows = Vector{T}(undef, N)
    rows[1] = first_row
    for u in 2:N
        rows[u] = _make_conception_unit_row(
            col_names, audit.unit_names[u], audit.selection_frequency[u],
            audit.selection_matrix, u, K
        )
    end
    return rows
end
