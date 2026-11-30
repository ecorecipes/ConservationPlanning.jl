# Evaluation, irreplaceability, trade-off Pareto frontiers, open-region compositional
# algebra (Catlab-free core, ADR 0009), and plan/feature summaries.

# ==============================================================================
# Pure-Julia standard normal CDF (zero external dependency, ~1e-15 accuracy)
# ==============================================================================

# Marsaglia / West (2009, Wilmott Magazine) rational approximation to Φ(z),
# accurate to better than 1e-15 across all real z without SpecialFunctions.
function _normcdf(x::Float64)
    z = abs(x)
    if z > 37.0
        return x > 0.0 ? 1.0 : 0.0
    end
    expntl = exp(-0.5 * z * z)
    if z < 7.071067811865475
        build = (((((0.03526249659989109 * z + 0.7003830644436881) * z +
                    6.37396220353165) * z + 33.912866078383) * z +
                  112.0792914978709) * z + 221.2135961699311) * z + 220.2068679123761
        den = ((((((0.08838834764831844 * z + 1.755667163182642) * z +
                   16.06417757920695) * z + 86.78073220294608) * z +
                 296.5642487796737) * z + 637.3336333788311) * z +
               793.8265125199484) * z + 440.4137358247522
        tail = expntl * build / den
    else
        tail = expntl /
               (z + 1.0 / (z + 2.0 / (z + 3.0 / (z + 4.0 / (z + 0.65))))) /
               2.5066282746310005
    end
    return x > 0.0 ? 1.0 - tail : tail
end

# ==============================================================================
# 1. Irreplaceability (Ferrier 2000 & Cabeza-Moilanen 2006 replacement cost)
# ==============================================================================

"""
    FerrierResult

Immutable result returned by [`ferrier_irreplaceability`](@ref) (Ferrier, Pressey &
Barrett 2000).

Fields:
- `unit_names::Vector{Symbol}`: planning-unit labels.
- `feature_names::Vector{Symbol}`: feature labels.
- `scores::Vector{Float64}`: combined site irreplaceability scores `I_i ∈ [0, 1]`
  (`I_i = 1 - ∏_j (1 - I_{ij})`), equal to `1.0` whenever removing unit `i` renders at
  least one feature's target impossible to reach.
- `feature_scores::Matrix{Float64}`: `N × M` per-unit, per-feature irreplaceability
  scores `I_{ij} ∈ [0, 1]`.
"""
struct FerrierResult
    unit_names::Vector{Symbol}
    feature_names::Vector{Symbol}
    scores::Vector{Float64}
    feature_scores::Matrix{Float64}
end

"""
    ferrier_irreplaceability(prob::ConservationProblem) -> FerrierResult

Compute the fast analytical site irreplaceability predictor of Ferrier, Pressey & Barrett
(2000) without an external solver.

For each feature `j` with effective target `T_j > 0` (working in exact log-failure space
for [`ProbabilisticCoverageTarget`](@ref)):
- Locked-out units and units with zero feature amount have `I_{ij} = 0`.
- Essential units whose exclusion reduces total available representation below `T_j` have
  `I_{ij} = 1.0` exactly.
- Other sites are scored by the normal approximation to subset-sum exceedance
  probabilities with and without site `i`, and combined across features via
  `I_i = 1 - ∏_j (1 - I_{ij})`.
"""
function ferrier_irreplaceability(prob::ConservationProblem)
    prob.zones === nothing ||
        throw(PlanSpecificationError("ferrier_irreplaceability supports single-zone problems only"))
    prob.targets === nothing &&
        throw(PlanSpecificationError("ferrier_irreplaceability requires targets; attach them with `with_targets`"))

    N = n_units(prob)
    M = n_features(prob)
    A_sp, L = _effective_linear_system(prob, Matrix{Float64}(prob.representation))
    A = Matrix{Float64}(A_sp)
    fscores = zeros(Float64, N, M)

    for j in 1:M
        tj = L[j]
        tj <= 0.0 && continue
        # Available or locked-in sites with positive amount of feature j.
        sites = Int[]
        total_avail = 0.0
        for i in 1:N
            prob.status[i] === :locked_out && continue
            aij = A[i, j]
            if aij > 0.0
                push!(sites, i)
                total_avail += aij
            end
        end
        nj = length(sites)
        nj == 0 && continue
        mean_r = total_avail / nj
        kj = clamp(tj / mean_r, 1.0, Float64(nj))

        for i in sites
            rij = A[i, j]
            rem_total = total_avail - rij
            if rem_total + 1e-12 * max(1.0, tj) < tj
                fscores[i, j] = 1.0
                continue
            end
            if nj == 1
                fscores[i, j] = 1.0
                continue
            end
            # Sample variance of feature j across the other (nj - 1) sites holding j.
            mean_other = rem_total / (nj - 1)
            ss = 0.0
            for m in sites
                m == i && continue
                d = A[m, j] - mean_other
                ss += d * d
            end
            s2 = nj > 2 ? ss / (nj - 2) : 0.0

            r_inc = rij + (kj - 1.0) * mean_other
            r_exc = kj * mean_other
            fpc_inc = max(0.0, 1.0 - (kj - 1.0) / (nj - 1))
            fpc_exc = max(0.0, 1.0 - kj / (nj - 1))
            sd_inc = sqrt(max(0.0, (kj - 1.0) * fpc_inc * s2))
            sd_exc = sqrt(max(0.0, kj * fpc_exc * s2))

            p_inc = sd_inc > 1e-14 ? (1.0 - _normcdf((tj - r_inc) / sd_inc)) :
                    (r_inc >= tj - 1e-12 ? 1.0 : 0.0)
            p_exc = sd_exc > 1e-14 ? (1.0 - _normcdf((tj - r_exc) / sd_exc)) :
                    (r_exc >= tj - 1e-12 ? 1.0 : 0.0)

            weight_exc = (nj - kj) / kj
            denom = p_inc + p_exc * weight_exc
            raw_irr = if denom > 1e-15
                (p_inc - p_exc) / denom
            else
                rij / max(tj, 1e-15)
            end
            fscores[i, j] = clamp(raw_irr, 0.0, 1.0)
        end
    end

    scores = zeros(Float64, N)
    for i in 1:N
        prod_comp = 1.0
        for j in 1:M
            prod_comp *= (1.0 - fscores[i, j])
        end
        scores[i] = clamp(1.0 - prod_comp, 0.0, 1.0)
    end
    return FerrierResult(copy(prob.unit_names), copy(prob.feature_names), scores, fscores)
end

"""
    ReplacementCostResult

Immutable result returned by [`replacement_cost_irreplaceability`](@ref) (Cabeza &
Moilanen 2006).

Fields:
- `unit_names::Vector{Symbol}`: planning-unit labels.
- `replacement_cost::Vector{Float64}`: exact objective increase when each selected unit
  is locked out and the optimisation is re-solved (`0.0` for unselected units; `Inf` for
  essential units whose exclusion makes the problem infeasible).
- `relative_increase::Vector{Float64}`: `replacement_cost[i] / baseline_objective` (or
  `Inf` for essential units).
- `essential::BitVector`: `true` where locking out unit `i` makes the problem infeasible.
- `baseline_objective::Float64`: objective value of the reference solution `sol`.
"""
struct ReplacementCostResult
    unit_names::Vector{Symbol}
    replacement_cost::Vector{Float64}
    relative_increase::Vector{Float64}
    essential::BitVector
    baseline_objective::Float64
end

"""
    replacement_cost_irreplaceability(prob::ConservationProblem,
                                      sol::ConservationSolution;
                                      optimizer,
                                      objective = nothing,
                                      mode::Symbol = :global,
                                      boundary_formulation::Symbol = :simple,
                                      decision_type::Symbol = :binary,
                                      time_limit = nothing,
                                      mip_gap = nothing) -> ReplacementCostResult

Compute exact replacement-cost irreplaceability (Cabeza & Moilanen 2006) for every
selected planning unit in `sol` by locking out unit `i` and re-solving the optimisation
problem with `optimizer`.

Keywords:
- `mode = :global` (default, Cabeza & Moilanen 2006): locks out unit `i` while allowing
  all other available planning units to reconfigure freely.
- `mode = :local` (matching R `prioritizr::eval_replacement_importance(..., rescale = FALSE)`):
  locks out unit `i` while locking in every other unit already selected in `sol`,
  measuring the marginal cost of replacing only unit `i` given the rest of the reserve.

For minimisation objectives (such as [`MinSetObjective`](@ref)), replacement cost is
`max(0.0, obj_without_i - baseline_objective)`. For maximisation objectives (such as
[`MaxUtilityObjective`](@ref)), it is `max(0.0, baseline_objective - obj_without_i)`.
If locking out unit `i` renders the problem infeasible, `replacement_cost[i] = Inf` and
`essential[i] = true`. Unselected units have `replacement_cost[i] = 0.0`.
"""
function replacement_cost_irreplaceability(prob::ConservationProblem,
                                           sol::ConservationSolution;
                                           optimizer,
                                           objective::Union{Nothing,
                                                            AbstractConservationObjective}=nothing,
                                           mode::Symbol=:global,
                                           boundary_formulation::Symbol=:simple,
                                           decision_type::Symbol=:binary,
                                           time_limit::Union{Nothing,Real}=nothing,
                                           mip_gap::Union{Nothing,Real}=nothing)
    mode in (:global, :local) ||
        throw(ArgumentError("mode must be :global or :local, got :$mode"))
    obj = objective !== nothing ? objective :
          (sol.objective !== nothing ? sol.objective : MinSetObjective())
    is_max = obj isa MaxCoverageObjective || obj isa MaxUtilityObjective
    N = n_units(prob)
    base_obj = sol.objective_value
    rc = zeros(Float64, N)
    rel = zeros(Float64, N)
    ess = falses(N)
    denom = max(abs(base_obj), 1e-12)
    selected_units = Int[k for k in 1:N if sol.selected[k] > 0.5]

    for i in selected_units
        alt_prob = lock_out(prob, [i])
        if mode === :local
            others = Int[k for k in selected_units if k != i]
            if prob.zones === nothing
                alt_prob = lock_in(alt_prob, others)
            else
                zspec = alt_prob.zones
                lz = copy(zspec.locked_zones)
                X = sol.zone_allocation
                for k in others
                    z_k = argmax(@view X[k, :])
                    if X[k, z_k] > 0.5
                        lz[k] = zspec.zone_names[z_k]
                    end
                end
                new_z = ZoneSpec(zspec.zone_names, zspec.costs, zspec.contributions;
                                 zone_boundary=zspec.zone_boundary, locked_zones=lz)
                alt_prob = with_zones(alt_prob, new_z)
            end
        end
        alt_sol = try
            solve_plan(alt_prob, obj; optimizer, time_limit, mip_gap,
                       boundary_formulation, decision_type, silent=true)
        catch err
            if err isa InfeasiblePlanError
                nothing
            else
                rethrow(err)
            end
        end
        if alt_sol === nothing
            rc[i] = Inf
            rel[i] = Inf
            ess[i] = true
        else
            diff = is_max ? (base_obj - alt_sol.objective_value) :
                   (alt_sol.objective_value - base_obj)
            rc[i] = max(0.0, diff)
            rel[i] = rc[i] / denom
        end
    end

    return ReplacementCostResult(copy(prob.unit_names), rc, rel, ess, base_obj)
end

# ==============================================================================
# 2. Trade-off Pareto Frontiers (Budget & BLM sweeps)
# ==============================================================================

"""
    BudgetFrontier

Immutable cost-versus-performance Pareto frontier returned by
[`pareto_frontier_budget`](@ref) or [`convolve_pareto_frontiers`](@ref).

Fields:
- `budgets::Vector{Float64}`: budget levels swept (or realised costs after convolution).
- `costs::Vector{Float64}`: realised plan costs at each frontier point.
- `values::Vector{Float64}`: objective values at each frontier point.
- `mean_representation::Vector{Float64}`: mean feature representation (or `NaN` for
  abstract convolved frontiers without explicit solutions).
- `solutions::Vector{ConservationSolution}`: solved plans at each point (empty when
  produced purely by algebraic frontier convolution).
- `objective_sense::Symbol`: `:max` (higher `values` is better) or `:min` (lower `values`
  is better).
"""
struct BudgetFrontier
    budgets::Vector{Float64}
    costs::Vector{Float64}
    values::Vector{Float64}
    mean_representation::Vector{Float64}
    solutions::Vector{ConservationSolution}
    objective_sense::Symbol
end

function _prune_cost_value_indices(costs::Vector{Float64}, values::Vector{Float64},
                                   sense::Symbol; tol::Float64=1e-9)
    n = length(costs)
    keep = Int[]
    # Sort by increasing cost, then best value first.
    ord = sortperm(1:n;
                   by=i -> (costs[i], sense === :max ? -values[i] : values[i]))
    best_val = sense === :max ? -Inf : Inf
    for idx in ord
        c = costs[idx]
        v = values[idx]
        if isempty(keep)
            push!(keep, idx)
            best_val = v
            continue
        end
        last_c = costs[keep[end]]
        if abs(c - last_c) <= tol
            # Same cost: replace if strictly better value.
            if (sense === :max && v > best_val + tol) ||
               (sense === :min && v < best_val - tol)
                keep[end] = idx
                best_val = v
            end
        else
            # Higher cost: keep only if value strictly improves over best seen so far.
            if (sense === :max && v > best_val + tol) ||
               (sense === :min && v < best_val - tol)
                push!(keep, idx)
                best_val = v
            end
        end
    end
    return keep
end

"""
    pareto_frontier_budget(prob::ConservationProblem,
                           budgets::AbstractVector{<:Real};
                           optimizer,
                           objective_builder = MaxUtilityObjective,
                           prune::Bool = true,
                           boundary_formulation::Symbol = :simple,
                           decision_type::Symbol = :binary,
                           time_limit = nothing,
                           mip_gap = nothing) -> BudgetFrontier

Compute the cost-versus-performance Pareto frontier across `budgets` by solving
`objective_builder(b)` for each budget `b ∈ budgets` with `optimizer`.

When `prune = true` (default), dominated points (higher or equal cost with no strict
improvement in objective value) are pruned to leave the exact non-dominated frontier.
"""
function pareto_frontier_budget(prob::ConservationProblem,
                                budgets::AbstractVector{<:Real};
                                optimizer,
                                objective_builder=MaxUtilityObjective,
                                prune::Bool=true,
                                boundary_formulation::Symbol=:simple,
                                decision_type::Symbol=:binary,
                                time_limit::Union{Nothing,Real}=nothing,
                                mip_gap::Union{Nothing,Real}=nothing)
    isempty(budgets) && throw(ArgumentError("budgets must be non-empty"))
    b_sorted = sort(Float64.(budgets))
    all(b -> isfinite(b) && b >= 0.0, b_sorted) ||
        throw(ArgumentError("all budgets must be finite and nonnegative"))

    first_obj = objective_builder(b_sorted[1])
    sense = (first_obj isa MaxUtilityObjective || first_obj isa MaxCoverageObjective) ?
            :max : :min

    bs = Float64[]
    cs = Float64[]
    vs = Float64[]
    mrs = Float64[]
    sols = ConservationSolution[]
    totals = feature_totals(prob)

    for b in b_sorted
        obj = objective_builder(b)
        sol = try
            solve_plan(prob, obj; optimizer, time_limit, mip_gap,
                       boundary_formulation, decision_type, silent=true)
        catch err
            if err isa InfeasiblePlanError
                nothing
            else
                rethrow(err)
            end
        end
        sol === nothing && continue
        push!(bs, b)
        push!(cs, sol.cost)
        push!(vs, sol.objective_value)
        mr = if prob.targets isa ProbabilisticCoverageTarget
            mean(sol.feature_representation)
        else
            mean(totals[j] > 0.0 ? sol.feature_representation[j] / totals[j] : 1.0
                 for j in eachindex(totals))
        end
        push!(mrs, mr)
        push!(sols, sol)
    end

    if prune && !isempty(cs)
        keep = _prune_cost_value_indices(cs, vs, sense)
        bs = bs[keep]
        cs = cs[keep]
        vs = vs[keep]
        mrs = mrs[keep]
        sols = sols[keep]
    end

    return BudgetFrontier(bs, cs, vs, mrs, sols, sense)
end

"""
    BLMFrontier

Immutable cost-versus-compactness (boundary length) trade-off frontier returned by
[`pareto_frontier_blm`](@ref).

Fields:
- `blm_values::Vector{Float64}`: Boundary Length Modifier values swept.
- `costs::Vector{Float64}`: realised acquisition/management costs.
- `boundary_lengths::Vector{Float64}`: realised reserve perimeters `B(x)`.
- `solutions::Vector{ConservationSolution}`: solved plans at each BLM level.
- `is_pareto::BitVector`: `true` for points non-dominated in `(cost, boundary_length)`.
"""
struct BLMFrontier
    blm_values::Vector{Float64}
    costs::Vector{Float64}
    boundary_lengths::Vector{Float64}
    solutions::Vector{ConservationSolution}
    is_pareto::BitVector
end

"""
    pareto_frontier_blm(prob::ConservationProblem,
                        blm_values::AbstractVector{<:Real};
                        optimizer,
                        objective::AbstractConservationObjective = MinSetObjective(),
                        boundary_formulation::Symbol = :simple,
                        decision_type::Symbol = :binary,
                        time_limit = nothing,
                        mip_gap = nothing) -> BLMFrontier

Sweep the Boundary Length Modifier across `blm_values`, solving `objective` with
`with_boundary_penalty(prob, blm)` at each value, and identify the Pareto-efficient
`(cost, boundary_length)` trade-off frontier.
"""
function pareto_frontier_blm(prob::ConservationProblem,
                             blm_values::AbstractVector{<:Real};
                             optimizer,
                             objective::AbstractConservationObjective=MinSetObjective(),
                             boundary_formulation::Symbol=:simple,
                             decision_type::Symbol=:binary,
                             time_limit::Union{Nothing,Real}=nothing,
                             mip_gap::Union{Nothing,Real}=nothing)
    prob.boundary_matrix === nothing &&
        throw(PlanSpecificationError("pareto_frontier_blm requires a boundary_matrix on prob"))
    isempty(blm_values) && throw(ArgumentError("blm_values must be non-empty"))
    blms = sort(Float64.(blm_values))
    all(b -> isfinite(b) && b >= 0.0, blms) ||
        throw(ArgumentError("all blm_values must be finite and nonnegative"))

    K = length(blms)
    costs = Vector{Float64}(undef, K)
    blens = Vector{Float64}(undef, K)
    sols = Vector{ConservationSolution}(undef, K)
    for (k, blm) in enumerate(blms)
        pk = with_boundary_penalty(prob, blm)
        sol = solve_plan(pk, objective; optimizer, time_limit, mip_gap,
                         boundary_formulation, decision_type, silent=true)
        costs[k] = sol.cost
        blens[k] = sol.boundary_length
        sols[k] = sol
    end

    tol = 1e-9
    is_p = trues(K)
    for i in 1:K
        for j in 1:K
            i == j && continue
            if costs[j] <= costs[i] + tol && blens[j] <= blens[i] + tol &&
               (costs[j] < costs[i] - tol || blens[j] < blens[i] - tol)
                is_p[i] = false
                break
            end
        end
    end
    return BLMFrontier(blms, costs, blens, sols, is_p)
end

# ==============================================================================
# 3. Open-Region Compositional Algebra (Catlab-free core, ADR 0009)
# ==============================================================================

"""
    OpenConservationRegion(name::Symbol, problem::ConservationProblem, ports)

A Catlab-free compositional conservation region: a [`ConservationProblem`](@ref) equipped
with named boundary-interface `ports::Dict{Symbol,Vector{Int}}` identifying planning units
along borders shared with neighbouring jurisdictions or sub-watersheds.

Two regions are composed along their shared boundary via [`glue_regions`](@ref), obeying
exact boundary-length additivity
`B(x₁ ∪ x₂) = B₁(x₁) + B₂(x₂) - 2 ∑_{(i,k) ∈ shared} b_{ik} x_{1,i} x_{2,k}` and strict
associativity. See `docs/src/categorical.md` for the structured-cospan blueprint.
"""
struct OpenConservationRegion
    name::Symbol
    problem::ConservationProblem
    ports::Dict{Symbol,Vector{Int}}

    function OpenConservationRegion(name::Union{Symbol,AbstractString},
                                    problem::ConservationProblem,
                                    ports::AbstractDict=Dict{Symbol,Vector{Int}}())
        N = n_units(problem)
        pdict = Dict{Symbol,Vector{Int}}()
        for (k, idxs) in pairs(ports)
            pk = Symbol(k)
            vec_i = _resolve_unit_indices(problem, idxs)
            pdict[pk] = vec_i
        end
        return new(Symbol(name), problem, pdict)
    end
end

function _resolve_shared_edge(reg1::OpenConservationRegion, reg2::OpenConservationRegion, e)
    p1, p2 = reg1.problem, reg2.problem
    length(e) == 3 ||
        throw(ArgumentError("each shared edge must be a 3-tuple (unit1, unit2, length), got $e"))
    u1, u2, w_raw = e
    i = u1 isa Integer ? Int(u1) : findfirst(==(Symbol(u1)), p1.unit_names)
    k = u2 isa Integer ? Int(u2) : findfirst(==(Symbol(u2)), p2.unit_names)
    (i !== nothing && 1 <= i <= n_units(p1)) ||
        throw(ArgumentError("shared edge unit $u1 not found in region :$(reg1.name)"))
    (k !== nothing && 1 <= k <= n_units(p2)) ||
        throw(ArgumentError("shared edge unit $u2 not found in region :$(reg2.name)"))
    w = Float64(w_raw)
    (isfinite(w) && w > 0.0) ||
        throw(ArgumentError("shared edge length must be finite and positive, got $w_raw"))
    return (i, k, w)
end

function _glue_targets(p1::ConservationProblem, p2::ConservationProblem)
    t1, t2 = p1.targets, p2.targets
    (t1 === nothing || t2 === nothing) && return nothing
    if t1 isa AbsoluteTarget && t2 isa AbsoluteTarget
        v1 = resolve_targets(p1)
        v2 = resolve_targets(p2)
        return AbsoluteTarget(v1 .+ v2)
    elseif t1 isa RelativeTarget && t2 isa RelativeTarget
        M = n_features(p1)
        f1 = t1.uniform ? fill(t1.fractions[1], M) : t1.fractions
        f2 = t2.uniform ? fill(t2.fractions[1], M) : t2.fractions
        if f1 == f2
            return t1.uniform ? RelativeTarget(f1[1]) : RelativeTarget(f1)
        end
        return nothing
    elseif t1 isa ProbabilisticCoverageTarget && t2 isa ProbabilisticCoverageTarget
        M = n_features(p1)
        f1 = t1.uniform ? fill(t1.thresholds[1], M) : t1.thresholds
        f2 = t2.uniform ? fill(t2.thresholds[1], M) : t2.thresholds
        if f1 == f2
            return t1.uniform ? ProbabilisticCoverageTarget(f1[1]) :
                   ProbabilisticCoverageTarget(f1)
        end
        return nothing
    end
    return nothing
end

"""
    glue_regions(reg1::OpenConservationRegion,
                 reg2::OpenConservationRegion,
                 shared_edges;
                 name = Symbol(reg1.name, :_, reg2.name)) -> OpenConservationRegion
    glue_regions(reg1::OpenConservationRegion,
                 reg2::OpenConservationRegion,
                 port1::Symbol,
                 port2::Symbol;
                 edge_lengths = 1.0,
                 name = Symbol(reg1.name, :_, reg2.name)) -> OpenConservationRegion

Glue two [`OpenConservationRegion`](@ref)s along `shared_edges` (a vector of
`(unit1, unit2, length)` tuples referencing planning units in `reg1` and `reg2`, or two
equal-length named boundary ports `port1` and `port2`).

Each glued edge `(i, k, b_{ik})` internalises length `b_{ik}` from both regions' external
perimeters (`B[i, i] -= b_{ik}`, `B[N₁ + k, N₁ + k] -= b_{ik}`) and inserts symmetric
shared border entries `B[i, N₁ + k] = B[N₁ + k, i] = b_{ik}`. Consequently, total unit
perimeters are invariant and reserve boundary length satisfies the exact compositional
identity

```math
B_{\\text{glued}}(x_1 \\cup x_2)
= B_1(x_1) + B_2(x_2) - 2 \\sum_{(i, k) \\in \\text{shared}} b_{ik} x_{1,i} x_{2,k}.
```

Gluing is strictly associative when planning-unit names are disjoint across regions.
"""
function glue_regions(reg1::OpenConservationRegion,
                      reg2::OpenConservationRegion,
                      shared_edges::AbstractVector;
                      name::Union{Symbol,AbstractString}=Symbol(reg1.name, :_, reg2.name),
                      drop_ports1::AbstractSet{Symbol}=Set{Symbol}(),
                      drop_ports2::AbstractSet{Symbol}=Set{Symbol}())
    p1, p2 = reg1.problem, reg2.problem
    p1.feature_names == p2.feature_names ||
        throw(PlanSpecificationError("cannot glue regions with mismatched features: " *
                                     "$(p1.feature_names) vs $(p2.feature_names)"))
    (p1.zones === nothing && p2.zones === nothing) ||
        throw(PlanSpecificationError("glue_regions currently supports single-zone regions only"))

    N1, N2 = n_units(p1), n_units(p2)
    N = N1 + N2
    unames = vcat(p1.unit_names, p2.unit_names)
    allunique(unames) ||
        throw(PlanSpecificationError("cannot glue regions with colliding unit names; " *
                                     "assign distinct unit_names to each region"))

    edges = Tuple{Int,Int,Float64}[_resolve_shared_edge(reg1, reg2, e)
                                   for e in shared_edges]

    B_glued = if p1.boundary_matrix === nothing && p2.boundary_matrix === nothing &&
                 isempty(edges)
        nothing
    else
        B1 = p1.boundary_matrix === nothing ? spzeros(Float64, N1, N1) : p1.boundary_matrix
        B2 = p2.boundary_matrix === nothing ? spzeros(Float64, N2, N2) : p2.boundary_matrix
        B = blockdiag(B1, B2)
        for (i, k, bik) in edges
            k2 = N1 + k
            if B[i, i] > 0.0
                B[i, i] + 1e-12 >= bik ||
                    throw(PlanSpecificationError("shared edge length $bik exceeds external " *
                                                 "perimeter $(B[i, i]) of unit $(p1.unit_names[i])"))
                B[i, i] = max(0.0, B[i, i] - bik)
            end
            if B[k2, k2] > 0.0
                B[k2, k2] + 1e-12 >= bik ||
                    throw(PlanSpecificationError("shared edge length $bik exceeds external " *
                                                 "perimeter $(B[k2, k2]) of unit $(p2.unit_names[k])"))
                B[k2, k2] = max(0.0, B[k2, k2] - bik)
            end
            B[i, k2] += bik
            B[k2, i] += bik
        end
        dropzeros!(B)
    end

    W_glued = if p1.connectivity_matrix === nothing && p2.connectivity_matrix === nothing
        nothing
    else
        W1 = p1.connectivity_matrix === nothing ? spzeros(Float64, N1, N1) :
             p1.connectivity_matrix
        W2 = p2.connectivity_matrix === nothing ? spzeros(Float64, N2, N2) :
             p2.connectivity_matrix
        blockdiag(W1, W2)
    end

    scens = if p1.scenarios !== nothing && p2.scenarios !== nothing &&
               p1.scenario_names == p2.scenario_names
        [vcat(p1.scenarios[s], p2.scenarios[s]) for s in 1:n_scenarios(p1)]
    else
        nothing
    end

    prob_glued = ConservationProblem(vcat(p1.costs, p2.costs),
                                     vcat(p1.representation, p2.representation);
                                     unit_names=unames,
                                     feature_names=p1.feature_names,
                                     status=vcat(p1.status, p2.status),
                                     feature_weights=p1.feature_weights,
                                     targets=_glue_targets(p1, p2),
                                     boundary_matrix=B_glued,
                                     boundary_penalty=max(p1.boundary_penalty,
                                                          p2.boundary_penalty),
                                     connectivity_matrix=W_glued,
                                     connectivity_penalty=max(p1.connectivity_penalty,
                                                              p2.connectivity_penalty),
                                     scenarios=scens,
                                     scenario_names=scens === nothing ? nothing :
                                                    p1.scenario_names,
                                     scenario_weights=scens === nothing ? nothing :
                                                      p1.scenario_weights)

    new_ports = Dict{Symbol,Vector{Int}}()
    for (pk, idxs) in pairs(reg1.ports)
        pk in drop_ports1 && continue
        new_ports[pk] = copy(idxs)
    end
    for (pk, idxs) in pairs(reg2.ports)
        pk in drop_ports2 && continue
        shifted = Int[k + N1 for k in idxs]
        if haskey(new_ports, pk)
            append!(new_ports[pk], shifted)
        else
            new_ports[pk] = shifted
        end
    end
    return OpenConservationRegion(Symbol(name), prob_glued, new_ports)
end

function glue_regions(reg1::OpenConservationRegion,
                      reg2::OpenConservationRegion,
                      port1::Symbol,
                      port2::Symbol;
                      edge_lengths::Union{Real,AbstractVector{<:Real}}=1.0,
                      name::Union{Symbol,AbstractString}=Symbol(reg1.name, :_, reg2.name))
    haskey(reg1.ports, port1) ||
        throw(PlanSpecificationError("region :$(reg1.name) has no port :$port1"))
    haskey(reg2.ports, port2) ||
        throw(PlanSpecificationError("region :$(reg2.name) has no port :$port2"))
    u1 = reg1.ports[port1]
    u2 = reg2.ports[port2]
    length(u1) == length(u2) ||
        throw(PlanSpecificationError("port :$port1 (length $(length(u1))) and port :$port2 " *
                                     "(length $(length(u2))) must have equal length"))
    L = length(u1)
    lens = edge_lengths isa Real ? fill(Float64(edge_lengths), L) : Float64.(edge_lengths)
    length(lens) == L ||
        throw(ArgumentError("edge_lengths has length $(length(lens)), expected $L"))
    edges = Tuple{Int,Int,Float64}[(u1[r], u2[r], lens[r]) for r in 1:L]
    return glue_regions(reg1, reg2, edges; name,
                        drop_ports1=Set{Symbol}([port1]),
                        drop_ports2=Set{Symbol}([port2]))
end

"""
    convolve_pareto_frontiers(f1::BudgetFrontier, f2::BudgetFrontier;
                              max_budget::Real = Inf) -> BudgetFrontier
    convolve_pareto_frontiers(p1::AbstractVector{<:Tuple{Real,Real}},
                              p2::AbstractVector{<:Tuple{Real,Real}};
                              sense::Symbol = :max,
                              max_budget::Real = Inf) -> Vector{Tuple{Float64,Float64}}

Tropical / min-plus Pareto convolution (pruned Minkowski sum) of two regional
budget-versus-performance Pareto frontiers `f1` and `f2`.

Forms `{(c₁ + c₂, v₁ + v₂) : (c₁, v₁) ∈ f1, (c₂, v₂) ∈ f2, c₁ + c₂ ≤ max_budget}` and
retains the exact non-dominated envelope. For additive costs and additive objectives
(such as [`MaxUtilityObjective`](@ref) across disjoint regions with `BLM = 0`), the
convolved regional frontier equals the global MILP Pareto frontier identically (matching
`CategoricalDecisionAnalysis.pareto_sum`).
"""
function convolve_pareto_frontiers(p1::AbstractVector{<:Tuple{Real,Real}},
                                   p2::AbstractVector{<:Tuple{Real,Real}};
                                   sense::Symbol=:max,
                                   max_budget::Real=Inf)
    sense in (:max, :min) ||
        throw(ArgumentError("sense must be :max or :min, got :$sense"))
    mb = Float64(max_budget)
    (mb >= 0.0) || throw(ArgumentError("max_budget must be nonnegative, got $max_budget"))
    (isempty(p1) || isempty(p2)) && return Tuple{Float64,Float64}[]

    costs = Float64[]
    vals = Float64[]
    for (c1, v1) in p1, (c2, v2) in p2
        c = Float64(c1) + Float64(c2)
        c <= mb + 1e-12 || continue
        push!(costs, c)
        push!(vals, Float64(v1) + Float64(v2))
    end
    isempty(costs) && return Tuple{Float64,Float64}[]
    keep = _prune_cost_value_indices(costs, vals, sense)
    return Tuple{Float64,Float64}[(costs[i], vals[i]) for i in keep]
end

function convolve_pareto_frontiers(f1::BudgetFrontier, f2::BudgetFrontier;
                                   max_budget::Real=Inf)
    f1.objective_sense === f2.objective_sense ||
        throw(PlanSpecificationError("cannot convolve frontiers with opposite senses: " *
                                     ":$(f1.objective_sense) vs :$(f2.objective_sense)"))
    p1 = Tuple{Float64,Float64}[(f1.costs[i], f1.values[i]) for i in eachindex(f1.costs)]
    p2 = Tuple{Float64,Float64}[(f2.costs[i], f2.values[i]) for i in eachindex(f2.costs)]
    pts = convolve_pareto_frontiers(p1, p2; sense=f1.objective_sense, max_budget)
    cs = Float64[p[1] for p in pts]
    vs = Float64[p[2] for p in pts]
    mrs = fill(NaN, length(pts))
    return BudgetFrontier(copy(cs), cs, vs, mrs, ConservationSolution[], f1.objective_sense)
end

# ==============================================================================
# 4. Plan & Feature Summaries
# ==============================================================================

"""
    FeatureSummaryTable

Tabular per-feature summary returned by [`feature_summary`](@ref), implementing the
`Tables.jl` row interface.

Fields:
- `feature::Vector{Symbol}`: feature names.
- `target::Vector{Float64}`: resolved target level (`NaN` when the problem has no targets).
- `represented::Vector{Float64}`: achieved representation (or persistence probability).
- `total_available::Vector{Float64}`: total available amount in the landscape (`1.0` for
  probabilistic persistence scale).
- `fraction_total::Vector{Float64}`: `represented / total_available` (or persistence
  probability).
- `shortfall::Vector{Float64}`: `max(0.0, target - represented)` (`0.0` when no targets).
- `met::Vector{Bool}`: whether each feature satisfies its target (`true` when no targets).
- `weight::Vector{Float64}`: feature importance weights.
"""
struct FeatureSummaryTable
    feature::Vector{Symbol}
    target::Vector{Float64}
    represented::Vector{Float64}
    total_available::Vector{Float64}
    fraction_total::Vector{Float64}
    shortfall::Vector{Float64}
    met::Vector{Bool}
    weight::Vector{Float64}
end

"""
    feature_summary(sol::ConservationSolution) -> FeatureSummaryTable

Return a per-feature summary table (`Tables.jl`-compatible) for `sol`.
"""
function feature_summary(sol::ConservationSolution)
    prob = sol.problem
    M = n_features(prob)
    has_t = prob.targets !== nothing
    T = has_t ? resolve_targets(prob) : fill(NaN, M)
    is_prob = prob.targets isa ProbabilisticCoverageTarget
    totals = is_prob ? ones(Float64, M) : feature_totals(prob)
    rep = copy(sol.feature_representation)
    frac = Float64[totals[j] > 0.0 ? rep[j] / totals[j] : 1.0 for j in 1:M]
    sf = Float64[has_t ? max(0.0, T[j] - rep[j]) : 0.0 for j in 1:M]
    met = has_t ? copy(sol.targets_met) : trues(M)
    return FeatureSummaryTable(copy(prob.feature_names), T, rep, totals, frac, sf, met,
                               copy(prob.feature_weights))
end

"""
    plan_summary(sol::ConservationSolution) -> NamedTuple

Return a concise named-tuple summary of `sol`: number and fraction of units selected,
total cost, boundary length, connectivity penalty, objective value, targets met, mean and
maximum relative target shortfall, MIP gap, solver status, and solve time.
"""
function plan_summary(sol::ConservationSolution)
    prob = sol.problem
    N = n_units(prob)
    M = n_features(prob)
    n_sel = count(v -> v > 0.5, sol.selected)
    total_sel = sum(sol.selected)
    has_t = prob.targets !== nothing
    n_met = has_t ? count(sol.targets_met) : M
    mean_sf = 0.0
    max_sf = 0.0
    if has_t
        T = resolve_targets(prob)
        sfs = Float64[T[j] > 0.0 ? max(0.0, T[j] - sol.feature_representation[j]) / T[j] :
                      0.0 for j in 1:M]
        mean_sf = mean(sfs)
        max_sf = maximum(sfs)
    end
    return (; method=sol.method, status=sol.status, n_units=N, n_selected=n_sel,
            total_selection=total_sel, fraction_selected=total_sel / N,
            cost=sol.cost, boundary_length=sol.boundary_length,
            connectivity_penalty=sol.connectivity_penalty,
            objective_value=sol.objective_value, n_features=M, targets_met=n_met,
            all_targets_met=(!has_t || n_met == M),
            mean_relative_shortfall=mean_sf, max_relative_shortfall=max_sf,
            mip_gap=sol.mip_gap, solve_time=sol.solve_time)
end
