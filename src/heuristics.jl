# Pure-Julia, solver-free conservation planning heuristics:
# 1. Marxan-style Simulated Annealing (`solve_simulated_annealing`) with incremental delta
#    updates, geometric cooling, iterative improvement, and multi-restart selection frequency.
# 2. Moilanen (2007) Core-Area Zonation (`zonation_ranking`, `zonation_plan`) with CAZ and
#    ABF rules and optional boundary-length edge weighting.
# 3. Margules, Nicholls & Pressey (1988) Greedy Complementarity (`solve_greedy`).

# ==============================================================================
# 1. Marxan-style Simulated Annealing
# ==============================================================================

"""
    SimulatedAnnealingResult

Immutable result returned by [`solve_simulated_annealing`](@ref) across `restarts`
independent seeded Markov chains.

Fields:
- `best::ConservationSolution`: best solution across all restarts (lowest objective among
  solutions meeting every target, or lowest penalised Marxan energy if none is feasible).
- `solutions::Vector{ConservationSolution}`: the `restarts` final solutions.
- `selection_frequency::Vector{Float64}`: length-`N` fraction of restarts in which each
  planning unit was selected (Marxan "summed solution" / irreplaceability proxy).
- `energies::Vector{Float64}`: final Marxan penalised energies of each restart.
- `restarts::Int`: number of independent restarts executed.
- `iterations::Int`: annealing iterations per restart.
"""
struct SimulatedAnnealingResult
    best::ConservationSolution
    solutions::Vector{ConservationSolution}
    selection_frequency::Vector{Float64}
    energies::Vector{Float64}
    restarts::Int
    iterations::Int
end

function _extract_boundary_adj(prob::ConservationProblem)
    N = n_units(prob)
    perim = zeros(Float64, N)
    nbrs = [Tuple{Int, Float64}[] for _ in 1:N]
    B = prob.boundary_matrix
    B === nothing && return perim, nbrs
    rows = rowvals(B)
    vals = nonzeros(B)
    for k in 1:N
        for idx in nzrange(B, k)
            i = rows[idx]
            bik = vals[idx]
            perim[i] += bik
            if i != k && bik > 0.0
                push!(nbrs[i], (k, bik))
            end
        end
    end
    return perim, nbrs
end

function _extract_conn_adj(prob::ConservationProblem)
    N = n_units(prob)
    in_nbrs = [Tuple{Int, Float64}[] for _ in 1:N]
    out_nbrs = [Tuple{Int, Float64}[] for _ in 1:N]
    neg_nbrs = [Tuple{Int, Float64}[] for _ in 1:N]
    if prob.signed_connectivity !== nothing
        scp = prob.signed_connectivity
        if scp.positive_penalty > 0.0
            Wp = scp.positive_weights
            rows = rowvals(Wp)
            vals = nonzeros(Wp)
            for k in 1:N
                for idx in nzrange(Wp, k)
                    i = rows[idx]
                    i == k && continue
                    w = scp.positive_penalty * vals[idx]
                    w > 0.0 || continue
                    if scp.asymmetric_positive
                        push!(in_nbrs[k], (i, w))
                        push!(out_nbrs[i], (k, w))
                    else
                        push!(in_nbrs[k], (i, w))
                        push!(out_nbrs[i], (k, w))
                        push!(in_nbrs[i], (k, w))
                        push!(out_nbrs[k], (i, w))
                    end
                end
            end
        end
        if scp.negative_penalty > 0.0
            Wn = scp.negative_weights
            rows_n = rowvals(Wn)
            vals_n = nonzeros(Wn)
            for k in 1:N
                for idx in nzrange(Wn, k)
                    i = rows_n[idx]
                    i == k && continue
                    w = scp.negative_penalty * vals_n[idx]
                    w > 0.0 || continue
                    push!(neg_nbrs[i], (k, w))
                    push!(neg_nbrs[k], (i, w))
                end
            end
        end
        return in_nbrs, out_nbrs, neg_nbrs
    end
    W = prob.connectivity_matrix
    W === nothing && return in_nbrs, out_nbrs, neg_nbrs
    rows = rowvals(W)
    vals = nonzeros(W)
    for k in 1:N
        for idx in nzrange(W, k)
            i = rows[idx]
            i == k && continue
            wik = vals[idx]
            wik > 0.0 || continue
            push!(in_nbrs[k], (i, wik))
            push!(out_nbrs[i], (k, wik))
        end
    end
    return in_nbrs, out_nbrs, neg_nbrs
end

function _extract_unit_features(A::SparseMatrixCSC{Float64, Int})
    N, M = size(A)
    unit_feats = [Tuple{Int, Float64}[] for _ in 1:N]
    rows = rowvals(A)
    vals = nonzeros(A)
    for j in 1:M
        for idx in nzrange(A, j)
            i = rows[idx]
            v = vals[idx]
            v > 0.0 && push!(unit_feats[i], (j, v))
        end
    end
    return unit_feats
end

function _calibrate_spf(
        prob::ConservationProblem, A::SparseMatrixCSC{Float64, Int},
        L::Vector{Float64}, perim::Vector{Float64},
        spf::Union{Nothing, Real, AbstractVector{<:Real}}
    )
    M = n_features(prob)
    N = n_units(prob)
    if spf isa AbstractVector
        length(spf) == M ||
            throw(ArgumentError("spf vector length $(length(spf)) must match n_features = $M"))
        out = Float64.(spf)
        all(v -> isfinite(v) && v >= 0.0, out) ||
            throw(ArgumentError("spf entries must be finite and nonnegative"))
        return out
    end
    mult = spf === nothing ? 1.0 : Float64(spf)
    (isfinite(mult) && mult > 0.0) ||
        throw(ArgumentError("spf multiplier must be finite and positive, got $spf"))
    # Estimate each feature's marginal acquisition + boundary cost per unit of target.
    blm = prob.boundary_penalty
    base_cost = mean(prob.costs) + blm * mean(perim)
    base_cost = base_cost > 0.0 ? base_cost : 1.0
    out = zeros(Float64, M)
    rows = rowvals(A)
    vals = nonzeros(A)
    for j in 1:M
        lj = L[j]
        if lj <= 0.0
            out[j] = 0.0
            continue
        end
        # Collect (unit_cost / a_ij, a_ij) for available/locked_in units covering feature j.
        pairs_j = Tuple{Float64, Float64}[]
        for idx in nzrange(A, j)
            i = rows[idx]
            prob.status[i] === :locked_out && continue
            aij = vals[idx]
            aij > 0.0 || continue
            ci = prob.costs[i] + blm * perim[i]
            push!(pairs_j, (ci / aij, aij))
        end
        if isempty(pairs_j)
            out[j] = mult * 10.0 * base_cost / max(lj, 1.0e-9)
            continue
        end
        sort!(pairs_j; by = first)
        acc = 0.0
        marginal = pairs_j[end][1]
        for (ratio, aij) in pairs_j
            acc += aij
            marginal = ratio
            acc >= lj && break
        end
        floor_val = base_cost / max(lj, 1.0e-9)
        out[j] = mult * 4.0 * max(marginal, floor_val) * prob.feature_weights[j]
    end
    return out
end

function _sa_flip_delta(
        i::Int, x::BitVector, rep::Vector{Float64},
        costs::Vector{Float64}, blm::Float64, perim::Vector{Float64},
        b_nbrs::Vector{Vector{Tuple{Int, Float64}}},
        cpen::Float64,
        in_nbrs::Vector{Vector{Tuple{Int, Float64}}},
        out_nbrs::Vector{Vector{Tuple{Int, Float64}}},
        neg_nbrs::Vector{Vector{Tuple{Int, Float64}}},
        unit_feats::Vector{Vector{Tuple{Int, Float64}}},
        L::Vector{Float64}, spf_vec::Vector{Float64}
    )
    sign = x[i] ? -1.0 : 1.0
    d_cost = sign * costs[i]

    d_bound = 0.0
    if blm > 0.0
        shared_sel = 0.0
        for (k, bik) in b_nbrs[i]
            x[k] && (shared_sel += bik)
        end
        d_bound = sign * (perim[i] - 2.0 * shared_sel)
    end

    d_conn = 0.0
    if cpen > 0.0
        incoming_missing = 0.0
        for (k, wki) in in_nbrs[i]
            !x[k] && (incoming_missing += wki)
        end
        outgoing_active = 0.0
        for (k, wik) in out_nbrs[i]
            x[k] && (outgoing_active += wik)
        end
        neg_active = 0.0
        for (k, wneg) in neg_nbrs[i]
            x[k] && (neg_active += wneg)
        end
        d_conn = sign * (incoming_missing - outgoing_active + neg_active)
    end

    d_pen = 0.0
    for (j, aij) in unit_feats[i]
        lj = L[j]
        lj <= 0.0 && continue
        old_sf = max(0.0, lj - rep[j])
        new_sf = max(0.0, lj - (rep[j] + sign * aij))
        d_pen += spf_vec[j] * (new_sf - old_sf)
    end

    return d_cost + blm * d_bound + cpen * d_conn + d_pen
end

function _sa_apply_flip!(
        i::Int, x::BitVector, rep::Vector{Float64},
        unit_feats::Vector{Vector{Tuple{Int, Float64}}}
    )
    sign = x[i] ? -1.0 : 1.0
    x[i] = !x[i]
    for (j, aij) in unit_feats[i]
        rep[j] += sign * aij
    end
    return nothing
end

function _sa_total_energy(
        prob::ConservationProblem, x::BitVector,
        A::SparseMatrixCSC{Float64, Int}, L::Vector{Float64},
        spf_vec::Vector{Float64}
    )
    xf = Float64.(x)
    cost = _plan_cost(prob, xf)
    blen = boundary_length(prob, xf)
    cval = connectivity_penalty_value(prob, xf)
    rep = Vector{Float64}(transpose(A) * xf)
    pen = 0.0
    for j in eachindex(L)
        sf = max(0.0, L[j] - rep[j])
        pen += spf_vec[j] * sf
    end
    return cost + prob.boundary_penalty * blen + prob.connectivity_penalty * cval + pen, rep
end

function _run_single_sa(
        prob::ConservationProblem, A::SparseMatrixCSC{Float64, Int},
        L::Vector{Float64}, spf_vec::Vector{Float64},
        perim::Vector{Float64},
        b_nbrs::Vector{Vector{Tuple{Int, Float64}}},
        in_nbrs::Vector{Vector{Tuple{Int, Float64}}},
        out_nbrs::Vector{Vector{Tuple{Int, Float64}}},
        neg_nbrs::Vector{Vector{Tuple{Int, Float64}}},
        unit_feats::Vector{Vector{Tuple{Int, Float64}}},
        available::Vector{Int},
        iterations::Int,
        t_init::Union{Nothing, Float64},
        t_final::Union{Nothing, Float64},
        iterative_improvement::Bool,
        rng::AbstractRNG
    )
    N = n_units(prob)
    blm = prob.boundary_penalty
    cpen = prob.connectivity_penalty
    costs = prob.costs

    x = falses(N)
    for i in 1:N
        if prob.status[i] === :locked_in
            x[i] = true
        elseif prob.status[i] === :available
            x[i] = rand(rng) < 0.5
        end
    end
    energy, rep = _sa_total_energy(prob, x, A, L, spf_vec)
    n_avail = length(available)
    if n_avail == 0
        xf = Float64.(x)
        sol = _build_solution_from_selection(
            prob, xf, nothing, energy, NaN, :heuristic,
            0.0, :simulated_annealing, MinSetObjective()
        )
        return sol, energy
    end

    # Calibrate temperature schedule from sampled energy deltas when not provided.
    T0 = if t_init !== nothing
        t_init
    else
        sample_sum = 0.0
        n_samp = min(max(2 * n_avail, 20), 200)
        for _ in 1:n_samp
            i = available[rand(rng, 1:n_avail)]
            dE = _sa_flip_delta(
                i, x, rep, costs, blm, perim, b_nbrs, cpen,
                in_nbrs, out_nbrs, neg_nbrs, unit_feats, L, spf_vec
            )
            sample_sum += abs(dE)
        end
        max((sample_sum / n_samp) / log(2.0), 1.0e-3)
    end
    Tf = t_final !== nothing ? t_final : max(1.0e-4 * T0, 1.0e-9)
    ratio = Tf / T0

    best_x = copy(x)
    best_e = energy

    for step in 1:iterations
        T = T0 * ratio^((step - 1) / max(iterations - 1, 1))
        i = available[rand(rng, 1:n_avail)]
        dE = _sa_flip_delta(
            i, x, rep, costs, blm, perim, b_nbrs, cpen,
            in_nbrs, out_nbrs, neg_nbrs, unit_feats, L, spf_vec
        )
        if dE <= 0.0 || rand(rng) < exp(-dE / T)
            _sa_apply_flip!(i, x, rep, unit_feats)
            energy += dE
            if energy < best_e
                best_e = energy
                copyto!(best_x, x)
            end
        end
    end

    copyto!(x, best_x)
    energy, rep = _sa_total_energy(prob, x, A, L, spf_vec)

    if iterative_improvement
        improved = true
        passes = 0
        while improved && passes < 50
            improved = false
            passes += 1
            for i in available
                dE = _sa_flip_delta(
                    i, x, rep, costs, blm, perim, b_nbrs, cpen,
                    in_nbrs, out_nbrs, neg_nbrs, unit_feats, L, spf_vec
                )
                if dE < -1.0e-10
                    _sa_apply_flip!(i, x, rep, unit_feats)
                    energy += dE
                    improved = true
                end
            end
        end
    end

    energy, _ = _sa_total_energy(prob, x, A, L, spf_vec)
    xf = Float64.(x)
    obj = _plan_cost(prob, xf) + blm * boundary_length(prob, xf) +
        cpen * connectivity_penalty_value(prob, xf)
    sol = _build_solution_from_selection(
        prob, xf, nothing, obj, NaN, :heuristic, 0.0,
        :simulated_annealing, MinSetObjective()
    )
    return sol, energy
end

"""
    solve_simulated_annealing(prob::ConservationProblem;
                              iterations::Integer = 10_000,
                              restarts::Integer = 10,
                              spf = nothing,
                              initial_temp = nothing,
                              final_temp = nothing,
                              iterative_improvement::Bool = true,
                              seed::Integer = 42) -> SimulatedAnnealingResult

Solve a single-zone minimum-set conservation planning problem using Marxan-style Simulated
Annealing (Ball, Possingham & Watts 2009; Beyer et al. 2016) with zero external solver
dependencies and deterministic seeding via `Random.Xoshiro(seed)`.

Minimises Marxan's exact penalised objective

```math
E(x) = \\sum_{i=1}^{N} c_i x_i + \\mathrm{BLM}\\, B(x) + \\lambda_c C(x)
       + \\sum_{j=1}^{M} \\mathrm{SPF}_j \\max(0, T_j - R_j(x))
```

across `restarts` independent Markov chains with `O(deg(i))` incremental single-unit flip
updates, geometric cooling, and optional 1-opt iterative improvement polish. Returns a
[`SimulatedAnnealingResult`](@ref) containing the best plan, all restart solutions, and
the Marxan summed-solution `selection_frequency`.
"""
function solve_simulated_annealing(
        prob::ConservationProblem;
        iterations::Integer = 10_000,
        restarts::Integer = 10,
        spf::Union{Nothing, Real, AbstractVector{<:Real}} = nothing,
        initial_temp::Union{Nothing, Real} = nothing,
        final_temp::Union{Nothing, Real} = nothing,
        iterative_improvement::Bool = true,
        seed::Integer = 42
    )
    prob.zones === nothing ||
        throw(PlanSpecificationError("solve_simulated_annealing supports single-zone problems only"))
    prob.targets === nothing &&
        throw(PlanSpecificationError("solve_simulated_annealing requires targets; attach them with `with_targets`"))
    iterations >= 1 || throw(ArgumentError("iterations must be >= 1, got $iterations"))
    restarts >= 1 || throw(ArgumentError("restarts must be >= 1, got $restarts"))
    t0 = initial_temp === nothing ? nothing : Float64(initial_temp)
    tf = final_temp === nothing ? nothing : Float64(final_temp)
    if t0 !== nothing && (!isfinite(t0) || t0 <= 0.0)
        throw(ArgumentError("initial_temp must be finite and positive, got $initial_temp"))
    end
    if tf !== nothing && (!isfinite(tf) || tf <= 0.0)
        throw(ArgumentError("final_temp must be finite and positive, got $final_temp"))
    end

    t_start = time()
    A, L = _effective_linear_system(prob, Matrix{Float64}(prob.representation))
    perim, b_nbrs = _extract_boundary_adj(prob)
    in_nbrs, out_nbrs, neg_nbrs = _extract_conn_adj(prob)
    unit_feats = _extract_unit_features(A)
    spf_vec = _calibrate_spf(prob, A, L, perim, spf)
    available = [i for i in 1:n_units(prob) if prob.status[i] === :available]

    rng = Xoshiro(UInt64(seed))
    sols = Vector{ConservationSolution}(undef, Int(restarts))
    energies = Vector{Float64}(undef, Int(restarts))
    freq = zeros(Float64, n_units(prob))

    for r in 1:Int(restarts)
        r_seed = rand(rng, UInt64)
        sub_rng = Xoshiro(r_seed)
        r_t = @elapsed begin
            s_r, e_r = _run_single_sa(
                prob, A, L, spf_vec, perim, b_nbrs, in_nbrs, out_nbrs, neg_nbrs,
                unit_feats, available, Int(iterations), t0, tf,
                iterative_improvement, sub_rng
            )
        end
        sols[r] = ConservationSolution(
            s_r.selected, s_r.zone_allocation,
            s_r.objective_value, s_r.cost, s_r.boundary_length,
            s_r.connectivity_penalty, s_r.feature_representation,
            s_r.targets_met, s_r.mip_gap, s_r.status, r_t,
            s_r.method, s_r.problem, s_r.objective
        )
        energies[r] = e_r
        freq .+= s_r.selected
    end
    freq ./= Float64(restarts)

    # Choose best feasible restart (lowest exact objective); fall back to lowest energy.
    best_idx = 1
    found_feasible = false
    for r in 1:Int(restarts)
        feas = all(sols[r].targets_met)
        if feas
            if !found_feasible || sols[r].objective_value < sols[best_idx].objective_value
                best_idx = r
                found_feasible = true
            end
        elseif !found_feasible && energies[r] < energies[best_idx]
            best_idx = r
        end
    end

    total_time = time() - t_start
    b = sols[best_idx]
    best_sol = ConservationSolution(
        b.selected, b.zone_allocation, b.objective_value,
        b.cost, b.boundary_length, b.connectivity_penalty,
        b.feature_representation, b.targets_met, b.mip_gap,
        b.status, total_time, b.method, b.problem, b.objective
    )
    return SimulatedAnnealingResult(
        best_sol, sols, freq, energies, Int(restarts),
        Int(iterations)
    )
end

# ==============================================================================
# 2. Core-Area Zonation (Moilanen 2007)
# ==============================================================================

"""
    ZonationResult

Immutable hierarchical prioritisation result produced by [`zonation_ranking`](@ref)
(Moilanen 2007).

Fields:
- `unit_names::Vector{Symbol}`: planning-unit labels.
- `feature_names::Vector{Symbol}`: feature labels.
- `removal_order::Vector{Int}`: planning-unit indices ordered from first removed (lowest
  conservation priority) to last remaining (highest core-area priority).
- `rank::Vector{Int}`: integer priority rank of each unit (`1` = least valuable, `N` = most
  valuable core area).
- `priority::Vector{Float64}`: normalised priority score in `[0, 1]` for each unit
  (`(rank[i] - 1) / max(N - 1, 1)`).
- `fraction_protected::Vector{Float64}`: length-`N + 1` landscape fraction protected from
  `0.0` (0 units) to `1.0` (`N` units).
- `cumulative_cost::Vector{Float64}`: length-`N + 1` cumulative cost of the top-`k`
  highest-priority units (`k = 0:N`).
- `mean_representation::Vector{Float64}`: mean across features of the representation
  proportion (or persistence probability) retained by the top-`k` units.
- `min_representation::Vector{Float64}`: minimum across features of the representation
  proportion (or persistence probability) retained by the top-`k` units.
- `feature_curves::Matrix{Float64}`: `(N + 1) × M` matrix giving each feature's retained
  proportion (or persistence probability) at every top-`k` priority level.
- `rule::Symbol`: removal rule used (`:caz` or `:abf`).
"""
struct ZonationResult
    unit_names::Vector{Symbol}
    feature_names::Vector{Symbol}
    removal_order::Vector{Int}
    rank::Vector{Int}
    priority::Vector{Float64}
    fraction_protected::Vector{Float64}
    cumulative_cost::Vector{Float64}
    mean_representation::Vector{Float64}
    min_representation::Vector{Float64}
    feature_curves::Matrix{Float64}
    rule::Symbol
end

"""
    zonation_ranking(prob::ConservationProblem;
                     rule::Symbol = :caz,
                     use_cost::Bool = true,
                     edge_penalty::Real = 0.0) -> ZonationResult

Compute Moilanen (2007) iterative-removal spatial conservation prioritisation (Zonation)
for a single-zone [`ConservationProblem`](@ref), requiring no external solver.

At each step, remaining removable units `i ∈ S` are scored by marginal conservation loss:
- Core-Area Zonation (`rule = :caz`, default):
  `δ_i = (1 / c_i) * max_j (w_j * r_{ij} / R_j^{rem})`, protecting core high-suitability
  occurrences of every feature even in species-poor sites.
- Additive Benefit Function (`rule = :abf`):
  `δ_i = (1 / c_i) * ∑_j (w_j * r_{ij} / R_j^{rem})`, favouring species-rich units.

When `edge_penalty > 0` and `prob.boundary_matrix !== nothing`, `δ_i` is scaled by
`1 + edge_penalty * (shared_boundary_in_S / perimeter_i)` (Moilanen & Wintle 2007),
retaining compact interior cores longer than fragmented edge units. Locked-out units are
removed first; locked-in units are removed last (highest priority).
"""
function zonation_ranking(
        prob::ConservationProblem;
        rule::Symbol = :caz,
        use_cost::Bool = true,
        edge_penalty::Real = 0.0
    )
    prob.zones === nothing ||
        throw(PlanSpecificationError("zonation_ranking supports single-zone problems only"))
    rule in (:caz, :abf) ||
        throw(ArgumentError("rule must be :caz or :abf, got :$rule"))
    ep = Float64(edge_penalty)
    (isfinite(ep) && ep >= 0.0) ||
        throw(ArgumentError("edge_penalty must be finite and nonnegative, got $edge_penalty"))

    N = n_units(prob)
    M = n_features(prob)
    R = Matrix{Float64}(prob.representation)
    fw = prob.feature_weights
    costs = prob.costs
    perim, b_nbrs = _extract_boundary_adj(prob)
    use_edge = ep > 0.0 && prob.boundary_matrix !== nothing

    active = trues(N)
    removal_order = Vector{Int}(undef, N)
    pos = 0

    # Remove locked_out units first (lowest priority).
    for i in 1:N
        if prob.status[i] === :locked_out
            active[i] = false
            pos += 1
            removal_order[pos] = i
        end
    end

    # Track remaining feature sums across active units.
    rem = zeros(Float64, M)
    for j in 1:M
        s = 0.0
        for i in 1:N
            active[i] && (s += R[i, j])
        end
        rem[j] = s
    end

    # Track active shared boundary length per unit if edge_penalty > 0.
    active_shared = zeros(Float64, N)
    if use_edge
        for i in 1:N
            active[i] || continue
            s = 0.0
            for (k, bik) in b_nbrs[i]
                active[k] && (s += bik)
            end
            active_shared[i] = s
        end
    end

    # Remove available units iteratively by minimum marginal loss δ_i.
    avail_remaining = count(i -> active[i] && prob.status[i] === :available, 1:N)
    for _ in 1:avail_remaining
        best_i = 0
        best_delta = Inf
        for i in 1:N
            (active[i] && prob.status[i] === :available) || continue
            raw_loss = 0.0
            if rule === :caz
                for j in 1:M
                    rj = rem[j]
                    rj > 0.0 || continue
                    val = fw[j] * R[i, j] / rj
                    val > raw_loss && (raw_loss = val)
                end
            else
                for j in 1:M
                    rj = rem[j]
                    rj > 0.0 || continue
                    raw_loss += fw[j] * R[i, j] / rj
                end
            end
            if use_edge && perim[i] > 0.0
                raw_loss *= (1.0 + ep * (active_shared[i] / perim[i]))
            end
            delta = if use_cost
                costs[i] > 0.0 ? raw_loss / costs[i] :
                    (raw_loss > 0.0 ? Inf : 0.0)
            else
                raw_loss
            end
            if best_i == 0 || delta < best_delta
                best_i = i
                best_delta = delta
            end
        end
        active[best_i] = false
        pos += 1
        removal_order[pos] = best_i
        for j in 1:M
            rem[j] = max(0.0, rem[j] - R[best_i, j])
        end
        if use_edge
            for (k, bik) in b_nbrs[best_i]
                active[k] && (active_shared[k] = max(0.0, active_shared[k] - bik))
            end
        end
    end

    # Remove locked_in units last (highest priority), ordered by marginal loss too.
    locked_remaining = count(i -> active[i] && prob.status[i] === :locked_in, 1:N)
    for _ in 1:locked_remaining
        best_i = 0
        best_delta = Inf
        for i in 1:N
            active[i] || continue
            raw_loss = 0.0
            for j in 1:M
                rj = rem[j]
                rj > 0.0 || continue
                val = fw[j] * R[i, j] / rj
                raw_loss = rule === :caz ? max(raw_loss, val) : (raw_loss + val)
            end
            if best_i == 0 || raw_loss < best_delta
                best_i = i
                best_delta = raw_loss
            end
        end
        active[best_i] = false
        pos += 1
        removal_order[pos] = best_i
        for j in 1:M
            rem[j] = max(0.0, rem[j] - R[best_i, j])
        end
    end

    rank = Vector{Int}(undef, N)
    priority = Vector{Float64}(undef, N)
    denom = max(N - 1, 1)
    for (k, i) in enumerate(removal_order)
        rank[i] = k
        priority[i] = N == 1 ? 1.0 : (k - 1) / denom
    end

    # Build top-k performance curves (k = 0..N units kept from end of removal_order).
    frac_prot = Float64[k / N for k in 0:N]
    cum_cost = zeros(Float64, N + 1)
    feat_curves = zeros(Float64, N + 1, M)
    mean_rep = zeros(Float64, N + 1)
    min_rep = zeros(Float64, N + 1)

    is_prob = prob.targets isa ProbabilisticCoverageTarget
    totals = feature_totals(prob)
    acc_linear = zeros(Float64, M)
    acc_logfail = zeros(Float64, M)
    acc_certain = falses(M)

    for k in 1:N
        u = removal_order[N - k + 1]
        cum_cost[k + 1] = cum_cost[k] + costs[u]
        if is_prob
            for j in 1:M
                p = clamp(R[u, j], 0.0, 1.0)
                if p >= 1.0 - 1.0e-15
                    acc_certain[j] = true
                elseif p > 0.0
                    acc_logfail[j] += log1p(-p)
                end
                feat_curves[k + 1, j] = acc_certain[j] ? 1.0 :
                    clamp(1.0 - exp(acc_logfail[j]), 0.0, 1.0)
            end
        else
            for j in 1:M
                acc_linear[j] += R[u, j]
                feat_curves[k + 1, j] = totals[j] > 0.0 ?
                    clamp(acc_linear[j] / totals[j], 0.0, 1.0) : 1.0
            end
        end
        row = @view feat_curves[k + 1, :]
        mean_rep[k + 1] = mean(row)
        min_rep[k + 1] = minimum(row)
    end

    return ZonationResult(
        copy(prob.unit_names), copy(prob.feature_names), removal_order,
        rank, priority, frac_prot, cum_cost, mean_rep, min_rep,
        feat_curves, rule
    )
end

"""
    zonation_plan(prob::ConservationProblem, z::ZonationResult;
                  fraction = nothing, budget = nothing) -> ConservationSolution

Extract a binary [`ConservationSolution`](@ref) from a [`ZonationResult`](@ref) by keeping
either the top `fraction ∈ [0, 1]` of planning units or the highest-priority prefix whose
cumulative cost fits within `budget`. Exactly one of `fraction` or `budget` must be given.
"""
function zonation_plan(
        prob::ConservationProblem, z::ZonationResult;
        fraction::Union{Nothing, Real} = nothing,
        budget::Union{Nothing, Real} = nothing
    )
    (fraction === nothing) != (budget === nothing) ||
        throw(ArgumentError("provide exactly one of `fraction` or `budget`"))
    N = n_units(prob)
    length(z.removal_order) == N ||
        throw(PlanSpecificationError("ZonationResult has $(length(z.removal_order)) units, expected $N"))
    x = zeros(Float64, N)
    if fraction !== nothing
        f = Float64(fraction)
        (isfinite(f) && 0.0 <= f <= 1.0) ||
            throw(ArgumentError("fraction must lie in [0, 1], got $fraction"))
        k = round(Int, f * N)
        for idx in 1:k
            u = z.removal_order[N - idx + 1]
            prob.status[u] === :locked_out || (x[u] = 1.0)
        end
        for i in 1:N
            prob.status[i] === :locked_in && (x[i] = 1.0)
        end
    else
        b = Float64(budget)
        (isfinite(b) && b >= 0.0) ||
            throw(ArgumentError("budget must be finite and nonnegative, got $budget"))
        spent = 0.0
        for i in 1:N
            if prob.status[i] === :locked_in
                x[i] = 1.0
                spent += prob.costs[i]
            end
        end
        for idx in 1:N
            u = z.removal_order[N - idx + 1]
            (x[u] > 0.5 || prob.status[u] === :locked_out) && continue
            if spent + prob.costs[u] <= b + 1.0e-12
                x[u] = 1.0
                spent += prob.costs[u]
            end
        end
    end
    cost = _plan_cost(prob, x)
    blen = boundary_length(prob, x)
    cval = connectivity_penalty_value(prob, x)
    obj = cost + prob.boundary_penalty * blen + prob.connectivity_penalty * cval
    return _build_solution_from_selection(
        prob, x, nothing, obj, NaN, :heuristic, 0.0,
        :zonation, nothing
    )
end

# ==============================================================================
# 3. Greedy Complementarity (Margules, Nicholls & Pressey 1988)
# ==============================================================================

"""
    solve_greedy(prob::ConservationProblem;
                 budget = nothing) -> ConservationSolution

Classic iterative greedy complementarity reserve selection (Margules, Nicholls & Pressey
1988), requiring no external solver.

Starting from `:locked_in` units, repeatedly adds the available planning unit maximising
weighted unmet-target gain per unit cost:

```math
\\text{score}_i = \\frac{1}{c_i} \\sum_{j : \\mathrm{rem}_j > 0}
                  w_j \\frac{\\min(a_{ij}, \\mathrm{rem}_j)}{L_j},
```

using exact log-failure coefficients `(a_{ij}, L_j)` for
[`ProbabilisticCoverageTarget`](@ref) and linear representation `(r_{ij}, T_j)` for
deterministic targets (or total weighted feature representation per unit cost when
`prob.targets === nothing` and `budget` is specified). Stops once every target is satisfied
or no remaining affordable unit improves coverage.
"""
function solve_greedy(
        prob::ConservationProblem;
        budget::Union{Nothing, Real} = nothing
    )
    prob.zones === nothing ||
        throw(PlanSpecificationError("solve_greedy supports single-zone problems only"))
    if prob.targets === nothing && budget === nothing
        throw(PlanSpecificationError("solve_greedy requires targets or a finite budget"))
    end
    b_limit = if budget === nothing
        Inf
    else
        b = Float64(budget)
        (isfinite(b) && b >= 0.0) ||
            throw(ArgumentError("budget must be finite and nonnegative, got $budget"))
        b
    end

    t_start = time()
    N = n_units(prob)
    M = n_features(prob)
    fw = prob.feature_weights
    costs = prob.costs

    has_targets = prob.targets !== nothing
    A, L = has_targets ?
        _effective_linear_system(prob, Matrix{Float64}(prob.representation)) :
        (prob.representation, zeros(Float64, M))
    unit_feats = _extract_unit_features(A)

    selected = falses(N)
    rep = zeros(Float64, M)
    spent = 0.0
    for i in 1:N
        if prob.status[i] === :locked_in
            selected[i] = true
            spent += costs[i]
            for (j, aij) in unit_feats[i]
                rep[j] += aij
            end
        end
    end

    while true
        if has_targets
            all_met = true
            for j in 1:M
                if rep[j] + 1.0e-12 * max(1.0, L[j]) < L[j]
                    all_met = false
                    break
                end
            end
            all_met && break
        end

        best_i = 0
        best_score = 0.0
        for i in 1:N
            (selected[i] || prob.status[i] !== :available) && continue
            spent + costs[i] <= b_limit + 1.0e-12 || continue
            gain = 0.0
            if has_targets
                for (j, aij) in unit_feats[i]
                    rem_j = L[j] - rep[j]
                    rem_j > 1.0e-12 * max(1.0, L[j]) || continue
                    gain += fw[j] * (min(aij, rem_j) / L[j])
                end
            else
                for (j, aij) in unit_feats[i]
                    gain += fw[j] * aij
                end
            end
            gain > 0.0 || continue
            score = costs[i] > 0.0 ? gain / costs[i] : Inf
            if best_i == 0 || score > best_score
                best_i = i
                best_score = score
            end
        end
        best_i == 0 && break
        selected[best_i] = true
        spent += costs[best_i]
        for (j, aij) in unit_feats[best_i]
            rep[j] += aij
        end
    end

    elapsed = time() - t_start
    xf = Float64.(selected)
    obj = _plan_cost(prob, xf) + prob.boundary_penalty * boundary_length(prob, xf) +
        prob.connectivity_penalty * connectivity_penalty_value(prob, xf)
    return _build_solution_from_selection(
        prob, xf, nothing, obj, NaN, :heuristic, elapsed,
        :greedy,
        has_targets ? MinSetObjective() :
            MaxUtilityObjective(b_limit)
    )
end
