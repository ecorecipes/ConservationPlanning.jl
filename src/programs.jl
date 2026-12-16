# Solver-agnostic JuMP MILP/LP builders and solver dispatch for conservation planning.
# Every mathematical programme is constructed here once without attaching a solver, so
# users may inspect, extend, or pass any JuMP-compatible optimiser (e.g. HiGHS.Optimizer).

const _MOI = JuMP.MOI

"""
    ConservationProgram

A solver-agnostic `JuMP.Model` compiled from a [`ConservationProblem`](@ref) and an
[`AbstractConservationObjective`](@ref) by [`build_program`](@ref).

Fields:
- `objective::AbstractConservationObjective`: the objective descriptor.
- `model::JuMP.Model`: the solver-free `JuMP.Model` (ready for inspection, custom
  constraints, or passing to [`solve_plan`](@ref)).
- `variables::NamedTuple`: named handles to decision and auxiliary variables (`x`, and
  optionally `u`, `v`, `s`, `y`, `t`, `eta`, `z`).
- `constraints::NamedTuple`: named handles to the model's constraint arrays.
- `boundary_formulation::Symbol`: `:simple` (pairwise Glover/Padberg/Beyer) or `:knapsack`
  (compact vertex-aggregated Beyer/Glover).
- `decision_type::Symbol`: `:binary` (MILP) or `:proportion` (LP relaxation).
- `problem::ConservationProblem`: the source conservation problem.
"""
struct ConservationProgram{O <: AbstractConservationObjective, V <: NamedTuple, C <: NamedTuple}
    objective::O
    model::JuMP.Model
    variables::V
    constraints::C
    boundary_formulation::Symbol
    decision_type::Symbol
    problem::ConservationProblem
end

"""
    ConservationSolution

Immutable result returned by [`solve_plan`](@ref), [`solve_simulated_annealing`](@ref),
[`solve_greedy`](@ref), and [`zonation_plan`](@ref).

Fields:
- `selected::Vector{Float64}`: length-`N` selection vector in `[0, 1]` (binary `0.0`/`1.0`
  for binary plans; total unit protection `∑_z X[i, z]` for multi-zone plans).
- `zone_allocation::Union{Nothing,Matrix{Float64}}`: `nothing` for single-zone plans, or
  `N × Z` zone-allocation matrix `X[i, z]` for multi-zone plans.
- `objective_value::Float64`: objective value achieved by the solution.
- `cost::Float64`: total acquisition/management cost evaluated directly against `problem`.
- `boundary_length::Float64`: exact reserve perimeter `B(x)` evaluated against `problem`.
- `connectivity_penalty::Float64`: exact asymmetric connectivity penalty `C(x)`.
- `feature_representation::Vector{Float64}`: achieved representation (or exact persistence
  probability under [`ProbabilisticCoverageTarget`](@ref)) for each feature.
- `targets_met::Vector{Bool}`: whether each feature satisfies its target (empty when
  `problem.targets === nothing`).
- `mip_gap::Float64`: relative MIP optimality gap (`0.0` for proved optimal MILP/LP; `NaN`
  for heuristics without dual bounds).
- `status::Symbol`: solver or heuristic status (`:optimal`, `:time_limit`, `:heuristic`,
  etc.).
- `solve_time::Float64`: wall-clock solve time in seconds.
- `method::Symbol`: solution method (`:milp`, `:lp`, `:simulated_annealing`, `:greedy`,
  `:zonation`, or `:evaluated`).
- `problem::ConservationProblem`: reference to the source problem.
- `objective::Union{Nothing,AbstractConservationObjective}`: objective solved, if any.
"""
struct ConservationSolution
    selected::Vector{Float64}
    zone_allocation::Union{Nothing, Matrix{Float64}}
    objective_value::Float64
    cost::Float64
    boundary_length::Float64
    connectivity_penalty::Float64
    feature_representation::Vector{Float64}
    targets_met::Vector{Bool}
    mip_gap::Float64
    status::Symbol
    solve_time::Float64
    method::Symbol
    problem::ConservationProblem
    objective::Union{Nothing, AbstractConservationObjective}
end

# ------------------------------------------------------------------------------
# Internal helpers for log-linearized probabilistic targets and linear expressions
# ------------------------------------------------------------------------------

function _effective_linear_system(
        prob::ConservationProblem,
        R_mat::AbstractMatrix{Float64}
    )
    N, M = size(R_mat)
    T_raw = resolve_targets(prob)
    if !(prob.targets isa ProbabilisticCoverageTarget)
        return SparseMatrixCSC{Float64, Int}(R_mat), T_raw
    end
    # Exact log-failure linearization: 1 - ∏ (1 - p_{ij})^{x_i} ≥ T_j
    # ⇔ ∑_{p<1} (-log(1 - p_{ij})) x_i + ∑_{p=1} (-log(1 - T_j)) x_i ≥ -log(1 - T_j).
    A = zeros(Float64, N, M)
    L = zeros(Float64, M)
    for j in 1:M
        tj = T_raw[j]
        if tj <= 0.0
            L[j] = 0.0
        elseif tj >= 1.0 - 1.0e-15
            L[j] = 1.0
            for i in 1:N
                if R_mat[i, j] >= 1.0 - 1.0e-15
                    A[i, j] = 1.0
                end
            end
        else
            lj = -log1p(-tj)
            L[j] = lj
            for i in 1:N
                p = clamp(R_mat[i, j], 0.0, 1.0)
                if p >= 1.0 - 1.0e-15
                    A[i, j] = lj
                elseif p > 0.0
                    A[i, j] = -log1p(-p)
                end
            end
        end
    end
    return sparse(A), L
end

function _feature_expr_single(A::SparseMatrixCSC{Float64, Int}, x, j::Int)
    expr = JuMP.AffExpr(0.0)
    rows = rowvals(A)
    vals = nonzeros(A)
    for idx in nzrange(A, j)
        JuMP.add_to_expression!(expr, vals[idx], x[rows[idx]])
    end
    return expr
end

function _feature_expr_multizone(C::Array{Float64, 3}, x, j::Int)
    N = size(C, 1)
    Z = size(C, 3)
    expr = JuMP.AffExpr(0.0)
    for z in 1:Z, i in 1:N
        v = C[i, j, z]
        v == 0.0 && continue
        JuMP.add_to_expression!(expr, v, x[i, z])
    end
    return expr
end

function _cost_expr(prob::ConservationProblem, x)
    expr = JuMP.AffExpr(0.0)
    if prob.zones === nothing
        N = n_units(prob)
        for i in 1:N
            ci = prob.costs[i]
            ci == 0.0 && continue
            JuMP.add_to_expression!(expr, ci, x[i])
        end
    else
        N = n_units(prob)
        Z = n_zones(prob)
        C = prob.zones.costs
        for z in 1:Z, i in 1:N
            ciz = C[i, z]
            ciz == 0.0 && continue
            JuMP.add_to_expression!(expr, ciz, x[i, z])
        end
    end
    return expr
end

function _add_boundary_terms!(
        model::JuMP.Model, prob::ConservationProblem, x,
        formulation::Symbol
    )
    if prob.boundary_matrix === nothing || prob.boundary_penalty == 0.0
        return JuMP.AffExpr(0.0), nothing, nothing
    end
    B = prob.boundary_matrix
    N = n_units(prob)
    rows = rowvals(B)
    vals = nonzeros(B)
    perim = zeros(Float64, N)
    edges = Tuple{Int, Int, Float64}[]
    for k in 1:N
        for idx in nzrange(B, k)
            i = rows[idx]
            bik = vals[idx]
            perim[i] += bik
            if i < k && bik > 0.0
                push!(edges, (i, k, bik))
            end
        end
    end

    return if prob.zones === nothing
        expr = JuMP.AffExpr(0.0)
        for i in 1:N
            perim[i] == 0.0 && continue
            JuMP.add_to_expression!(expr, perim[i], x[i])
        end
        isempty(edges) && return expr, nothing, nothing

        if formulation === :simple
            E = length(edges)
            u = JuMP.@variable(
                model, [1:E], lower_bound = 0.0, upper_bound = 1.0,
                base_name = "u"
            )
            c_le1 = Vector{JuMP.ConstraintRef}(undef, E)
            c_le2 = Vector{JuMP.ConstraintRef}(undef, E)
            c_ge = Vector{JuMP.ConstraintRef}(undef, E)
            for (e, (i, k, bik)) in enumerate(edges)
                c_le1[e] = JuMP.@constraint(model, u[e] <= x[i])
                c_le2[e] = JuMP.@constraint(model, u[e] <= x[k])
                c_ge[e] = JuMP.@constraint(model, u[e] >= x[i] + x[k] - 1.0)
                JuMP.add_to_expression!(expr, -2.0 * bik, u[e])
            end
            return expr, u, (; boundary_le1 = c_le1, boundary_le2 = c_le2, boundary_ge = c_ge)
        else
            # Compact vertex-aggregated Glover/Beyer formulation (:knapsack):
            # w_i = x_i * ∑_{k ≠ i} B_{ik} x_k,  2 ∑_{i < k} B_{ik} x_i x_k = ∑_i w_i.
            nbrs = [Tuple{Int, Float64}[] for _ in 1:N]
            deg_single = zeros(Float64, N)
            for (i, k, bik) in edges
                push!(nbrs[i], (k, bik))
                push!(nbrs[k], (i, bik))
                deg_single[i] += bik
                deg_single[k] += bik
            end
            active = Int[]
            for i in 1:N
                deg_single[i] > 0.0 && push!(active, i)
            end
            A_len = length(active)
            u = JuMP.@variable(model, [1:A_len], lower_bound = 0.0, base_name = "u")
            c_cap = Vector{JuMP.ConstraintRef}(undef, A_len)
            c_nbr = Vector{JuMP.ConstraintRef}(undef, A_len)
            c_lb = Vector{JuMP.ConstraintRef}(undef, A_len)
            for (idx_a, i) in enumerate(active)
                di = deg_single[i]
                JuMP.set_upper_bound(u[idx_a], di)
                nbr_expr = JuMP.AffExpr(0.0)
                for (k, bik) in nbrs[i]
                    JuMP.add_to_expression!(nbr_expr, bik, x[k])
                end
                c_cap[idx_a] = JuMP.@constraint(model, u[idx_a] <= di * x[i])
                c_nbr[idx_a] = JuMP.@constraint(model, u[idx_a] <= nbr_expr)
                c_lb[idx_a] = JuMP.@constraint(
                    model,
                    u[idx_a] >= nbr_expr - di * (1.0 - x[i])
                )
                JuMP.add_to_expression!(expr, -1.0, u[idx_a])
            end
            return expr, u, (; boundary_cap = c_cap, boundary_nbr = c_nbr, boundary_lb = c_lb)
        end
    else
        Z = n_zones(prob)
        ZB = prob.zones.zone_boundary
        expr = JuMP.AffExpr(0.0)
        for z in 1:Z, i in 1:N
            w = ZB[z, z] * perim[i]
            w == 0.0 && continue
            JuMP.add_to_expression!(expr, w, x[i, z])
        end
        isempty(edges) && return expr, nothing, nothing

        if formulation === :simple
            pairs = Tuple{Int, Int, Int, Int, Float64}[]
            for (i, k, bik) in edges
                for z1 in 1:Z, z2 in 1:Z
                    zw = ZB[z1, z2]
                    zw > 0.0 && push!(pairs, (i, k, z1, z2, bik * zw))
                end
            end
            isempty(pairs) && return expr, nothing, nothing
            P = length(pairs)
            u = JuMP.@variable(
                model, [1:P], lower_bound = 0.0, upper_bound = 1.0,
                base_name = "u"
            )
            c_le1 = Vector{JuMP.ConstraintRef}(undef, P)
            c_le2 = Vector{JuMP.ConstraintRef}(undef, P)
            c_ge = Vector{JuMP.ConstraintRef}(undef, P)
            for (p_idx, (i, k, z1, z2, w)) in enumerate(pairs)
                c_le1[p_idx] = JuMP.@constraint(model, u[p_idx] <= x[i, z1])
                c_le2[p_idx] = JuMP.@constraint(model, u[p_idx] <= x[k, z2])
                c_ge[p_idx] = JuMP.@constraint(model, u[p_idx] >= x[i, z1] + x[k, z2] - 1.0)
                JuMP.add_to_expression!(expr, -2.0 * w, u[p_idx])
            end
            return expr, u, (; boundary_le1 = c_le1, boundary_le2 = c_le2, boundary_ge = c_ge)
        else
            nbrs = [Tuple{Int, Float64}[] for _ in 1:N]
            deg = zeros(Float64, N)
            for (i, k, bik) in edges
                push!(nbrs[i], (k, bik))
                push!(nbrs[k], (i, bik))
                deg[i] += bik
                deg[k] += bik
            end
            zmax = [maximum(@view ZB[z1, :]) for z1 in 1:Z]
            active = Tuple{Int, Int, Float64}[]
            for i in 1:N
                deg[i] == 0.0 && continue
                for z1 in 1:Z
                    cap = deg[i] * zmax[z1]
                    cap > 0.0 && push!(active, (i, z1, cap))
                end
            end
            isempty(active) && return expr, nothing, nothing
            A_len = length(active)
            u = JuMP.@variable(model, [1:A_len], lower_bound = 0.0, base_name = "u")
            c_cap = Vector{JuMP.ConstraintRef}(undef, A_len)
            c_nbr = Vector{JuMP.ConstraintRef}(undef, A_len)
            c_lb = Vector{JuMP.ConstraintRef}(undef, A_len)
            for (idx_a, (i, z1, cap)) in enumerate(active)
                JuMP.set_upper_bound(u[idx_a], cap)
                nbr_expr = JuMP.AffExpr(0.0)
                for (k, bik) in nbrs[i], z2 in 1:Z
                    zw = ZB[z1, z2]
                    zw == 0.0 && continue
                    JuMP.add_to_expression!(nbr_expr, bik * zw, x[k, z2])
                end
                c_cap[idx_a] = JuMP.@constraint(model, u[idx_a] <= cap * x[i, z1])
                c_nbr[idx_a] = JuMP.@constraint(model, u[idx_a] <= nbr_expr)
                c_lb[idx_a] = JuMP.@constraint(
                    model,
                    u[idx_a] >=
                        nbr_expr - cap * (1.0 - x[i, z1])
                )
                JuMP.add_to_expression!(expr, -1.0, u[idx_a])
            end
            return expr, u, (; boundary_cap = c_cap, boundary_nbr = c_nbr, boundary_lb = c_lb)
        end
    end
end

function _add_connectivity_terms!(model::JuMP.Model, prob::ConservationProblem, x)
    if prob.connectivity_penalty == 0.0 ||
            (prob.connectivity_matrix === nothing && prob.signed_connectivity === nothing)
        return JuMP.AffExpr(0.0), nothing, nothing
    end
    N = n_units(prob)
    Z = n_zones(prob)
    xtot = if prob.zones === nothing
        [JuMP.AffExpr(0.0, x[i] => 1.0) for i in 1:N]
    else
        [sum(x[i, z] for z in 1:Z) for i in 1:N]
    end

    if prob.signed_connectivity !== nothing
        scp = prob.signed_connectivity
        expr = JuMP.AffExpr(0.0)
        pos_arcs = Tuple{Int, Int, Float64}[]
        if scp.positive_penalty > 0.0
            Wp = scp.positive_weights
            rows = rowvals(Wp)
            vals = nonzeros(Wp)
            if scp.asymmetric_positive
                in_deg = zeros(Float64, N)
                for k in 1:N
                    for idx in nzrange(Wp, k)
                        i = rows[idx]
                        i == k && continue
                        w = scp.positive_penalty * vals[idx]
                        w > 0.0 || continue
                        in_deg[k] += w
                        push!(pos_arcs, (i, k, w))
                    end
                end
                for k in 1:N
                    in_deg[k] == 0.0 && continue
                    JuMP.add_to_expression!(expr, in_deg[k], xtot[k])
                end
            else
                # Symmetric positive corridors: ∑_{i < k} w_sym * (x_i + x_k - 2 min(x_i, x_k))
                sym_pairs = Dict{Tuple{Int, Int}, Float64}()
                for k in 1:N
                    for idx in nzrange(Wp, k)
                        i = rows[idx]
                        i == k && continue
                        w = scp.positive_penalty * vals[idx]
                        w > 0.0 || continue
                        a, b = i < k ? (i, k) : (k, i)
                        sym_pairs[(a, b)] = get(sym_pairs, (a, b), 0.0) + w
                    end
                end
                for ((a, b), w) in sym_pairs
                    JuMP.add_to_expression!(expr, w, xtot[a])
                    JuMP.add_to_expression!(expr, w, xtot[b])
                    push!(pos_arcs, (a, b, 2.0 * w))
                end
            end
        end

        neg_pairs = Tuple{Int, Int, Float64}[]
        if scp.negative_penalty > 0.0
            Wn = scp.negative_weights
            rows_n = rowvals(Wn)
            vals_n = nonzeros(Wn)
            np_dict = Dict{Tuple{Int, Int}, Float64}()
            for k in 1:N
                for idx in nzrange(Wn, k)
                    i = rows_n[idx]
                    i == k && continue
                    w = scp.negative_penalty * vals_n[idx]
                    w > 0.0 || continue
                    a, b = i < k ? (i, k) : (k, i)
                    np_dict[(a, b)] = get(np_dict, (a, b), 0.0) + w
                end
            end
            for ((a, b), w) in np_dict
                push!(neg_pairs, (a, b, w))
            end
        end

        Ep = length(pos_arcs)
        En = length(neg_pairs)
        (Ep == 0 && En == 0) && return expr, nothing, nothing

        E = Ep + En
        v = JuMP.@variable(model, [1:E], lower_bound = 0.0, upper_bound = 1.0, base_name = "v")
        c_le1 = Vector{JuMP.ConstraintRef}(undef, E)
        c_le2 = Vector{JuMP.ConstraintRef}(undef, E)
        c_ge = Vector{JuMP.ConstraintRef}(undef, E)
        for (e, (i, k, w)) in enumerate(pos_arcs)
            c_le1[e] = JuMP.@constraint(model, v[e] <= xtot[i])
            c_le2[e] = JuMP.@constraint(model, v[e] <= xtot[k])
            c_ge[e] = JuMP.@constraint(model, v[e] >= xtot[i] + xtot[k] - 1.0)
            JuMP.add_to_expression!(expr, -w, v[e])
        end
        for (idx_n, (i, k, w)) in enumerate(neg_pairs)
            e = Ep + idx_n
            c_le1[e] = JuMP.@constraint(model, v[e] <= xtot[i])
            c_le2[e] = JuMP.@constraint(model, v[e] <= xtot[k])
            c_ge[e] = JuMP.@constraint(model, v[e] >= xtot[i] + xtot[k] - 1.0)
            JuMP.add_to_expression!(expr, w, v[e])
        end
        return expr, v, (; conn_le1 = c_le1, conn_le2 = c_le2, conn_ge = c_ge)
    end

    W = prob.connectivity_matrix
    W === nothing && return JuMP.AffExpr(0.0), nothing, nothing
    rows = rowvals(W)
    vals = nonzeros(W)
    in_deg = zeros(Float64, N)
    arcs = Tuple{Int, Int, Float64}[]
    for k in 1:N
        for idx in nzrange(W, k)
            i = rows[idx]
            i == k && continue
            wik = vals[idx]
            wik > 0.0 || continue
            in_deg[k] += wik
            push!(arcs, (i, k, wik))
        end
    end
    isempty(arcs) && return JuMP.AffExpr(0.0), nothing, nothing

    expr = JuMP.AffExpr(0.0)
    for k in 1:N
        in_deg[k] == 0.0 && continue
        JuMP.add_to_expression!(expr, in_deg[k], xtot[k])
    end

    E = length(arcs)
    v = JuMP.@variable(model, [1:E], lower_bound = 0.0, upper_bound = 1.0, base_name = "v")
    c_le1 = Vector{JuMP.ConstraintRef}(undef, E)
    c_le2 = Vector{JuMP.ConstraintRef}(undef, E)
    c_ge = Vector{JuMP.ConstraintRef}(undef, E)
    for (e, (i, k, wik)) in enumerate(arcs)
        c_le1[e] = JuMP.@constraint(model, v[e] <= xtot[i])
        c_le2[e] = JuMP.@constraint(model, v[e] <= xtot[k])
        c_ge[e] = JuMP.@constraint(model, v[e] >= xtot[i] + xtot[k] - 1.0)
        JuMP.add_to_expression!(expr, -wik, v[e])
    end
    return expr, v, (; conn_le1 = c_le1, conn_le2 = c_le2, conn_ge = c_ge)
end

function _boundary_scale_divisor(
        prob::ConservationProblem,
        objective::AbstractConservationObjective
    )
    if objective isa Union{
            MinShortfallObjective, MinLargestShortfallObjective,
            CVaRPortfolioObjective, RobustMinShortfallObjective,
        } &&
            objective.boundary_scale === :relative && prob.boundary_matrix !== nothing
        return max(1.0, sum(prob.boundary_matrix) / 2.0)
    end
    return 1.0
end

function _effective_target_levels(prob::ConservationProblem)
    if prob.zones === nothing && prob.targets isa ProbabilisticCoverageTarget
        _, L = _effective_linear_system(prob, Matrix{Float64}(prob.representation))
        return L
    end
    return resolve_targets(prob)
end

function _objective_characteristic_scale(
        prob::ConservationProblem,
        objective::AbstractConservationObjective
    )
    M = n_features(prob)
    if objective isa MinSetObjective
        if prob.zones === nothing
            return sum(prob.costs)
        end
        N = n_units(prob)
        Z = n_zones(prob)
        total = 0.0
        for i in 1:N
            total += mean(@view prob.zones.costs[i, 1:Z])
        end
        return total
    elseif objective isa MaxUtilityObjective
        return dot(prob.feature_weights, feature_totals(prob))
    elseif objective isa MaxCoverageObjective
        mode = prob.targets === nothing ? :uncapped : objective.mode
        if mode === :uncapped
            return dot(prob.feature_weights, feature_totals(prob))
        elseif mode === :features
            return sum(prob.feature_weights)
        else
            return dot(prob.feature_weights, _effective_target_levels(prob))
        end
    elseif objective isa Union{
            MinShortfallObjective, CVaRPortfolioObjective,
            RobustMinShortfallObjective,
        }
        if objective.relative
            return sum(prob.feature_weights)
        end
        lvls = prob.targets === nothing ? feature_totals(prob) :
            _effective_target_levels(prob)
        return dot(prob.feature_weights, lvls)
    elseif objective isa MinLargestShortfallObjective
        if objective.relative
            return maximum(prob.feature_weights)
        end
        lvls = prob.targets === nothing ? feature_totals(prob) :
            _effective_target_levels(prob)
        max_w = 0.0
        for j in 1:M
            val = prob.feature_weights[j] * lvls[j]
            val > max_w && (max_w = val)
        end
        return max_w
    else
        throw(PlanSpecificationError("unsupported objective type $(typeof(objective))"))
    end
end

"""
    calibrate_blm(prob::ConservationProblem,
                  objective::AbstractConservationObjective;
                  target_ratio::Real = 0.1) -> Float64

Return a scale-appropriate Boundary Length Modifier (`BLM`) estimate so that the boundary
penalty contributes approximately `target_ratio` (default `0.1`, i.e. 10%) of the primary
objective scale for `prob` and `objective`.

Specifically, computes `target_ratio * obj_scale / b_eff`, where `obj_scale` is the
characteristic magnitude of `objective` (total landscape cost for [`MinSetObjective`](@ref),
total weighted representation for [`MaxUtilityObjective`](@ref), `[0, ∑ w_j]` or `[0, max w_j]`
for relative shortfall objectives, etc.) and `b_eff` is the effective landscape boundary
scale (`max(1.0, sum(B) / 2)` for `:raw` boundary scaling, or `1.0` for `:relative`
shortfall boundary scaling, adjusted by `maximum(zone_boundary)` for multi-zone problems).

Throws [`PlanSpecificationError`](@ref) if `prob.boundary_matrix === nothing`, or
`ArgumentError` if `target_ratio` is not finite and positive.
"""
function calibrate_blm(
        prob::ConservationProblem,
        objective::AbstractConservationObjective;
        target_ratio::Real = 0.1
    )
    tr = Float64(target_ratio)
    (isfinite(tr) && tr > 0.0) ||
        throw(ArgumentError("target_ratio must be finite and positive, got $target_ratio"))
    prob.boundary_matrix === nothing &&
        throw(PlanSpecificationError("calibrate_blm requires a boundary_matrix on prob"))
    b_tot = max(1.0, sum(prob.boundary_matrix) / 2.0)
    if prob.zones !== nothing
        zmax = maximum(prob.zones.zone_boundary)
        zmax > 0.0 && (b_tot *= zmax)
    end
    b_eff = b_tot / _boundary_scale_divisor(prob, objective)
    obj_scale = _objective_characteristic_scale(prob, objective)
    obj_scale = obj_scale > 0.0 ? obj_scale : 1.0
    return tr * obj_scale / b_eff
end

function _shortfall_weight(w_j::Float64, T_j::Float64, relative::Bool)
    T_j <= 0.0 && return 0.0
    return relative ? w_j / T_j : w_j
end

# ------------------------------------------------------------------------------
# Main builder: build_program
# ------------------------------------------------------------------------------

"""
    build_program(prob::ConservationProblem,
                  objective::AbstractConservationObjective;
                  boundary_formulation::Symbol = :simple,
                  decision_type::Symbol = :binary) -> ConservationProgram

Compile `prob` and `objective` into a solver-agnostic [`ConservationProgram`](@ref)
wrapping a `JuMP.Model`.

Keywords:
- `boundary_formulation`: `:simple` (default; pairwise Glover/Padberg/Beyer linearization
  `u_{ik} ≤ x_i`, `u_{ik} ≤ x_k`, `u_{ik} ≥ x_i + x_k - 1`) or `:knapsack` (compact
  vertex-aggregated Beyer/Glover linearization using `N` auxiliary variables instead of
  `|E|`; provably equivalent to `:simple` on binary plans).
- `decision_type`: `:binary` (default; MILP `x ∈ {0, 1}`) or `:proportion` (LP
  relaxation `x ∈ [0, 1]`).
"""
function build_program(
        prob::ConservationProblem,
        objective::AbstractConservationObjective;
        boundary_formulation::Symbol = :simple,
        decision_type::Symbol = :binary
    )
    boundary_formulation in (:simple, :knapsack) ||
        throw(ArgumentError("boundary_formulation must be :simple or :knapsack, got :$boundary_formulation"))
    decision_type in (:binary, :proportion) ||
        throw(ArgumentError("decision_type must be :binary or :proportion, got :$decision_type"))

    if prob.targets isa ProbabilisticCoverageTarget && prob.zones !== nothing
        throw(PlanSpecificationError("ProbabilisticCoverageTarget is only defined for single-zone problems"))
    end

    N = n_units(prob)
    M = n_features(prob)
    Z = n_zones(prob)
    model = JuMP.Model()

    # Decision variables and lock-in / lock-out / exclusivity constraints.
    var_dict = Dict{Symbol, Any}()
    con_dict = Dict{Symbol, Any}()

    if prob.zones === nothing
        x = JuMP.@variable(
            model, [1:N], lower_bound = 0.0, upper_bound = 1.0,
            base_name = "x"
        )
        if decision_type === :binary
            for i in 1:N
                JuMP.set_binary(x[i])
            end
        end
        for i in 1:N
            if prob.status[i] === :locked_in
                JuMP.fix(x[i], 1.0; force = true)
            elseif prob.status[i] === :locked_out
                JuMP.fix(x[i], 0.0; force = true)
            end
        end
        var_dict[:x] = x
    else
        x = JuMP.@variable(
            model, [1:N, 1:Z], lower_bound = 0.0, upper_bound = 1.0,
            base_name = "x"
        )
        if decision_type === :binary
            for i in 1:N, z in 1:Z
                JuMP.set_binary(x[i, z])
            end
        end
        excl = Vector{JuMP.ConstraintRef}(undef, N)
        znames = prob.zones.zone_names
        for i in 1:N
            excl[i] = JuMP.@constraint(model, sum(x[i, z] for z in 1:Z) <= 1.0)
            if prob.status[i] === :locked_out
                for z in 1:Z
                    JuMP.fix(x[i, z], 0.0; force = true)
                end
            elseif prob.zones.locked_zones[i] !== nothing
                z0 = findfirst(==(prob.zones.locked_zones[i]), znames)
                for z in 1:Z
                    JuMP.fix(x[i, z], z == z0 ? 1.0 : 0.0; force = true)
                end
            elseif prob.status[i] === :locked_in
                JuMP.@constraint(model, sum(x[i, z] for z in 1:Z) == 1.0)
            end
        end
        var_dict[:x] = x
        con_dict[:zone_exclusivity] = excl
    end

    # Spatial penalty terms (boundary length & asymmetric connectivity).
    b_expr, u_vars, b_cons = _add_boundary_terms!(model, prob, x, boundary_formulation)
    u_vars === nothing || (var_dict[:u] = u_vars)
    if b_cons !== nothing
        for (k, v) in pairs(b_cons)
            con_dict[k] = v
        end
    end

    c_expr, v_vars, c_cons = _add_connectivity_terms!(model, prob, x)
    v_vars === nothing || (var_dict[:v] = v_vars)
    if c_cons !== nothing
        for (k, v) in pairs(c_cons)
            con_dict[k] = v
        end
    end

    b_divisor = _boundary_scale_divisor(prob, objective)
    penalty_expr = JuMP.AffExpr(0.0)
    if prob.boundary_penalty > 0.0 && prob.boundary_matrix !== nothing
        JuMP.add_to_expression!(penalty_expr, prob.boundary_penalty / b_divisor, b_expr)
    end
    if prob.connectivity_penalty > 0.0 &&
            (prob.connectivity_matrix !== nothing || prob.signed_connectivity !== nothing)
        JuMP.add_to_expression!(penalty_expr, prob.connectivity_penalty, c_expr)
    end

    cost_e = _cost_expr(prob, x)

    # Objective-specific constraints and objective function.
    if objective isa MinSetObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("MinSetObjective requires targets; attach them with `with_targets`"))
        if prob.zones === nothing
            A, L = _effective_linear_system(prob, Matrix{Float64}(prob.representation))
            tcons = Vector{JuMP.ConstraintRef}(undef, M)
            for j in 1:M
                tcons[j] = JuMP.@constraint(model, _feature_expr_single(A, x, j) >= L[j])
            end
            con_dict[:targets] = tcons
        else
            T = resolve_targets(prob)
            C = prob.zones.contributions
            tcons = Vector{JuMP.ConstraintRef}(undef, M)
            for j in 1:M
                tcons[j] = JuMP.@constraint(model, _feature_expr_multizone(C, x, j) >= T[j])
            end
            con_dict[:targets] = tcons
        end
        JuMP.@objective(model, Min, cost_e + penalty_expr)

    elseif objective isa MaxUtilityObjective
        con_dict[:budget] = JuMP.@constraint(model, cost_e <= objective.budget)
        util_expr = JuMP.AffExpr(0.0)
        if prob.zones === nothing
            R = prob.representation
            for j in 1:M
                JuMP.add_to_expression!(
                    util_expr, prob.feature_weights[j],
                    _feature_expr_single(R, x, j)
                )
            end
        else
            C = prob.zones.contributions
            for j in 1:M
                JuMP.add_to_expression!(
                    util_expr, prob.feature_weights[j],
                    _feature_expr_multizone(C, x, j)
                )
            end
        end
        JuMP.@objective(model, Max, util_expr - penalty_expr)

    elseif objective isa MaxCoverageObjective
        con_dict[:budget] = JuMP.@constraint(model, cost_e <= objective.budget)
        mode = prob.targets === nothing ? :uncapped : objective.mode
        if mode === :uncapped
            if objective.mode === :features && prob.targets === nothing
                throw(PlanSpecificationError("MaxCoverageObjective(mode=:features) requires targets"))
            end
            util_expr = JuMP.AffExpr(0.0)
            if prob.zones === nothing
                R = prob.representation
                for j in 1:M
                    JuMP.add_to_expression!(
                        util_expr, prob.feature_weights[j],
                        _feature_expr_single(R, x, j)
                    )
                end
            else
                C = prob.zones.contributions
                for j in 1:M
                    JuMP.add_to_expression!(
                        util_expr, prob.feature_weights[j],
                        _feature_expr_multizone(C, x, j)
                    )
                end
            end
            JuMP.@objective(model, Max, util_expr - penalty_expr)
        elseif mode === :features
            y_feat = JuMP.@variable(
                model, [1:M], lower_bound = 0.0, upper_bound = 1.0,
                base_name = "y"
            )
            if decision_type === :binary
                for j in 1:M
                    JuMP.set_binary(y_feat[j])
                end
            end
            cov = Vector{JuMP.ConstraintRef}(undef, M)
            if prob.zones === nothing
                A_f, L_f = _effective_linear_system(
                    prob,
                    Matrix{Float64}(prob.representation)
                )
                for j in 1:M
                    cov[j] = JuMP.@constraint(
                        model,
                        _feature_expr_single(A_f, x, j) >=
                            L_f[j] * y_feat[j]
                    )
                end
            else
                T_f = resolve_targets(prob)
                C_f = prob.zones.contributions
                for j in 1:M
                    cov[j] = JuMP.@constraint(
                        model,
                        _feature_expr_multizone(C_f, x, j) >=
                            T_f[j] * y_feat[j]
                    )
                end
            end
            cov_obj = JuMP.AffExpr(0.0)
            for j in 1:M
                JuMP.add_to_expression!(cov_obj, prob.feature_weights[j], y_feat[j])
            end
            var_dict[:y] = y_feat
            con_dict[:coverage] = cov
            JuMP.@objective(model, Max, cov_obj - penalty_expr)
        else
            # :capped coverage
            y_cap = JuMP.@variable(model, [1:M], lower_bound = 0.0, base_name = "y")
            cov = Vector{JuMP.ConstraintRef}(undef, M)
            if prob.zones === nothing
                A_c, L_c = _effective_linear_system(
                    prob,
                    Matrix{Float64}(prob.representation)
                )
                for j in 1:M
                    JuMP.set_upper_bound(y_cap[j], L_c[j])
                    cov[j] = JuMP.@constraint(
                        model,
                        y_cap[j] <= _feature_expr_single(A_c, x, j)
                    )
                end
            else
                T_c = resolve_targets(prob)
                C_c = prob.zones.contributions
                for j in 1:M
                    JuMP.set_upper_bound(y_cap[j], T_c[j])
                    cov[j] = JuMP.@constraint(
                        model,
                        y_cap[j] <=
                            _feature_expr_multizone(C_c, x, j)
                    )
                end
            end
            cap_obj = JuMP.AffExpr(0.0)
            for j in 1:M
                JuMP.add_to_expression!(cap_obj, prob.feature_weights[j], y_cap[j])
            end
            var_dict[:y] = y_cap
            con_dict[:coverage] = cov
            JuMP.@objective(model, Max, cap_obj - penalty_expr)
        end

    elseif objective isa MinShortfallObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("MinShortfallObjective requires targets"))
        con_dict[:budget] = JuMP.@constraint(model, cost_e <= objective.budget)
        s_sf = JuMP.@variable(model, [1:M], lower_bound = 0.0, base_name = "s")
        scons = Vector{JuMP.ConstraintRef}(undef, M)
        sf_expr = JuMP.AffExpr(0.0)
        if prob.zones === nothing
            A_sf, L_sf = _effective_linear_system(
                prob,
                Matrix{Float64}(prob.representation)
            )
            for j in 1:M
                scons[j] = JuMP.@constraint(
                    model,
                    _feature_expr_single(A_sf, x, j) + s_sf[j] >=
                        L_sf[j]
                )
                wj = _shortfall_weight(prob.feature_weights[j], L_sf[j], objective.relative)
                wj == 0.0 || JuMP.add_to_expression!(sf_expr, wj, s_sf[j])
            end
        else
            T_sf = resolve_targets(prob)
            C_sf = prob.zones.contributions
            for j in 1:M
                scons[j] = JuMP.@constraint(
                    model,
                    _feature_expr_multizone(C_sf, x, j) + s_sf[j] >=
                        T_sf[j]
                )
                wj = _shortfall_weight(prob.feature_weights[j], T_sf[j], objective.relative)
                wj == 0.0 || JuMP.add_to_expression!(sf_expr, wj, s_sf[j])
            end
        end
        var_dict[:s] = s_sf
        con_dict[:shortfall] = scons
        JuMP.@objective(model, Min, sf_expr + penalty_expr)

    elseif objective isa MinLargestShortfallObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("MinLargestShortfallObjective requires targets"))
        con_dict[:budget] = JuMP.@constraint(model, cost_e <= objective.budget)
        s_lsf = JuMP.@variable(model, [1:M], lower_bound = 0.0, base_name = "s")
        t_lsf = JuMP.@variable(model, lower_bound = 0.0, base_name = "t")
        scons = Vector{JuMP.ConstraintRef}(undef, M)
        mcons = Vector{JuMP.ConstraintRef}(undef, M)
        if prob.zones === nothing
            A_lsf, L_lsf = _effective_linear_system(
                prob,
                Matrix{Float64}(prob.representation)
            )
            for j in 1:M
                scons[j] = JuMP.@constraint(
                    model,
                    _feature_expr_single(A_lsf, x, j) + s_lsf[j] >=
                        L_lsf[j]
                )
                wj = _shortfall_weight(
                    prob.feature_weights[j], L_lsf[j],
                    objective.relative
                )
                mcons[j] = JuMP.@constraint(model, wj * s_lsf[j] <= t_lsf)
            end
        else
            T_lsf = resolve_targets(prob)
            C_lsf = prob.zones.contributions
            for j in 1:M
                scons[j] = JuMP.@constraint(
                    model,
                    _feature_expr_multizone(C_lsf, x, j) +
                        s_lsf[j] >= T_lsf[j]
                )
                wj = _shortfall_weight(
                    prob.feature_weights[j], T_lsf[j],
                    objective.relative
                )
                mcons[j] = JuMP.@constraint(model, wj * s_lsf[j] <= t_lsf)
            end
        end
        var_dict[:s] = s_lsf
        var_dict[:t] = t_lsf
        con_dict[:shortfall] = scons
        con_dict[:minimax] = mcons
        JuMP.@objective(model, Min, t_lsf + penalty_expr)

    elseif objective isa CVaRPortfolioObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("CVaRPortfolioObjective requires targets"))
        prob.scenarios === nothing &&
            throw(PlanSpecificationError("CVaRPortfolioObjective requires scenarios; attach them with `with_scenarios`"))
        prob.zones === nothing ||
            throw(PlanSpecificationError("CVaRPortfolioObjective is only supported for single-zone problems"))
        con_dict[:budget] = JuMP.@constraint(model, cost_e <= objective.budget)
        S = n_scenarios(prob)
        s_cv = JuMP.@variable(model, [1:M, 1:S], lower_bound = 0.0, base_name = "s")
        eta = JuMP.@variable(model, base_name = "eta")
        z = JuMP.@variable(model, [1:S], lower_bound = 0.0, base_name = "z")
        scons = Matrix{JuMP.ConstraintRef}(undef, M, S)
        cvar_cons = Vector{JuMP.ConstraintRef}(undef, S)
        exp_loss = JuMP.AffExpr(0.0)
        p = prob.scenario_weights
        for sc in 1:S
            A_sc, L_sc = _effective_linear_system(prob, prob.scenarios[sc])
            L_expr = JuMP.AffExpr(0.0)
            for j in 1:M
                scons[j, sc] = JuMP.@constraint(
                    model,
                    _feature_expr_single(A_sc, x, j) +
                        s_cv[j, sc] >= L_sc[j]
                )
                wj = _shortfall_weight(prob.feature_weights[j], L_sc[j], objective.relative)
                wj == 0.0 || JuMP.add_to_expression!(L_expr, wj, s_cv[j, sc])
            end
            cvar_cons[sc] = JuMP.@constraint(model, z[sc] >= L_expr - eta)
            JuMP.add_to_expression!(exp_loss, p[sc], L_expr)
        end
        cvar_expr = JuMP.AffExpr(0.0, eta => 1.0)
        inv_alpha = 1.0 / objective.alpha
        for sc in 1:S
            JuMP.add_to_expression!(cvar_expr, inv_alpha * p[sc], z[sc])
        end
        var_dict[:s] = s_cv
        var_dict[:eta] = eta
        var_dict[:z] = z
        con_dict[:shortfall] = scons
        con_dict[:cvar] = cvar_cons
        lam = objective.lambda
        JuMP.@objective(model, Min, (1.0 - lam) * exp_loss + lam * cvar_expr + penalty_expr)

    elseif objective isa RobustMinShortfallObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("RobustMinShortfallObjective requires targets"))
        prob.scenarios === nothing &&
            throw(PlanSpecificationError("RobustMinShortfallObjective requires scenarios; attach them with `with_scenarios`"))
        prob.zones === nothing ||
            throw(PlanSpecificationError("RobustMinShortfallObjective is only supported for single-zone problems"))
        con_dict[:budget] = JuMP.@constraint(model, cost_e <= objective.budget)
        S = n_scenarios(prob)
        s = JuMP.@variable(model, [1:M, 1:S], lower_bound = 0.0, base_name = "s")
        t = JuMP.@variable(model, lower_bound = 0.0, base_name = "t")
        scons = Matrix{JuMP.ConstraintRef}(undef, M, S)
        rob_cons = Vector{JuMP.ConstraintRef}(undef, S)
        for sc in 1:S
            A_sc, L_sc = _effective_linear_system(prob, prob.scenarios[sc])
            L_expr = JuMP.AffExpr(0.0)
            for j in 1:M
                scons[j, sc] = JuMP.@constraint(
                    model,
                    _feature_expr_single(A_sc, x, j) +
                        s[j, sc] >= L_sc[j]
                )
                wj = _shortfall_weight(prob.feature_weights[j], L_sc[j], objective.relative)
                wj == 0.0 || JuMP.add_to_expression!(L_expr, wj, s[j, sc])
            end
            rob_cons[sc] = JuMP.@constraint(model, L_expr <= t)
        end
        var_dict[:s] = s
        var_dict[:t] = t
        con_dict[:shortfall] = scons
        con_dict[:robust] = rob_cons
        JuMP.@objective(model, Min, t + penalty_expr)
    else
        throw(PlanSpecificationError("unsupported objective type $(typeof(objective))"))
    end

    vars = (; (k => var_dict[k] for k in sort!(collect(keys(var_dict))))...)
    cons = (; (k => con_dict[k] for k in sort!(collect(keys(con_dict))))...)
    return ConservationProgram(
        objective, model, vars, cons, boundary_formulation,
        decision_type, prob
    )
end

# ------------------------------------------------------------------------------
# Solver dispatch: solve_plan
# ------------------------------------------------------------------------------

function _term_status_symbol(st)
    st == _MOI.OPTIMAL && return :optimal
    st == _MOI.LOCALLY_SOLVED && return :locally_solved
    st == _MOI.TIME_LIMIT && return :time_limit
    st == _MOI.INFEASIBLE && return :infeasible
    st == _MOI.INFEASIBLE_OR_UNBOUNDED && return :infeasible_or_unbounded
    st == _MOI.DUAL_INFEASIBLE && return :unbounded
    return Symbol(lowercase(string(st)))
end

function _safe_mip_gap(model::JuMP.Model, decision_type::Symbol, status::Symbol)
    decision_type === :proportion && return status === :optimal ? 0.0 : NaN
    gap = try
        Float64(JuMP.relative_gap(model))
    catch
        status === :optimal ? 0.0 : NaN
    end
    if isnan(gap) && status === :optimal
        return 0.0
    end
    return isfinite(gap) ? max(0.0, gap) : gap
end

function _build_solution_from_selection(
        prob::ConservationProblem,
        x_sel::Vector{Float64},
        X_zone::Union{Nothing, Matrix{Float64}},
        obj_val::Float64,
        mip_gap::Float64,
        status::Symbol,
        solve_time::Float64,
        method::Symbol,
        objective::Union{
            Nothing,
            AbstractConservationObjective,
        }
    )
    if X_zone === nothing
        cost = _plan_cost(prob, x_sel)
        blen = boundary_length(prob, x_sel)
        cpen = connectivity_penalty_value(prob, x_sel)
        rep = feature_representation(prob, x_sel)
    else
        cost = _plan_cost(prob, X_zone)
        blen = boundary_length(prob, X_zone)
        cpen = connectivity_penalty_value(prob, X_zone)
        rep = feature_representation(prob, X_zone)
    end
    met = _targets_met(prob, rep)
    return ConservationSolution(
        x_sel, X_zone, obj_val, cost, blen, cpen, rep, met,
        mip_gap, status, solve_time, method, prob, objective
    )
end

"""
    solve_plan(prog::ConservationProgram;
               optimizer,
               time_limit = nothing,
               mip_gap = nothing,
               silent::Bool = true) -> ConservationSolution
    solve_plan(prob::ConservationProblem,
               objective::AbstractConservationObjective;
               optimizer,
               time_limit = nothing,
               mip_gap = nothing,
               boundary_formulation::Symbol = :simple,
               decision_type::Symbol = :binary,
               silent::Bool = true) -> ConservationSolution
    solve_plan(prob::ConservationProblem;
               optimizer,
               objective = nothing,
               time_limit = nothing,
               mip_gap = nothing,
               boundary_formulation::Symbol = :simple,
               decision_type::Symbol = :binary,
               silent::Bool = true) -> ConservationSolution

Solve a [`ConservationProgram`](@ref) (or build and solve one from `prob` and `objective`)
using any JuMP-compatible `optimizer` (for example `HiGHS.Optimizer`).

When `objective` is omitted in the single-argument form, `solve_plan(prob; optimizer)`
uses `prob.objective` if attached (for example on problems built by
[`biodiversity_planning_suite`](@ref)), or defaults to [`MinSetObjective`](@ref) when
`prob.targets !== nothing`.

Throws [`InfeasiblePlanError`](@ref) if the model has no feasible primal solution.
"""
function solve_plan(
        prog::ConservationProgram;
        optimizer,
        time_limit::Union{Nothing, Real} = nothing,
        mip_gap::Union{Nothing, Real} = nothing,
        silent::Bool = true
    )
    optimizer === nothing &&
        throw(
        ArgumentError(
            "solve_plan requires a JuMP optimizer (for example HiGHS.Optimizer); " *
                "for solver-free heuristics use solve_simulated_annealing, zonation_ranking, or solve_greedy"
        )
    )
    if time_limit !== nothing
        tl = Float64(time_limit)
        (isfinite(tl) && tl > 0.0) ||
            throw(ArgumentError("time_limit must be finite and positive, got $time_limit"))
    end
    if mip_gap !== nothing
        mg = Float64(mip_gap)
        (isfinite(mg) && mg >= 0.0) ||
            throw(ArgumentError("mip_gap must be finite and nonnegative, got $mip_gap"))
    end

    model = prog.model
    JuMP.set_optimizer(model, optimizer)
    if silent && _MOI.supports(JuMP.backend(model), _MOI.Silent())
        JuMP.set_silent(model)
    end
    if time_limit !== nothing
        JuMP.set_time_limit_sec(model, Float64(time_limit))
    end
    if mip_gap !== nothing && prog.decision_type === :binary
        try
            JuMP.set_optimizer_attribute(
                model, _MOI.RelativeGapTolerance(),
                Float64(mip_gap)
            )
        catch
            # Optimiser does not expose RelativeGapTolerance; continue with its default.
        end
    end

    elapsed = @elapsed JuMP.optimize!(model)
    st = _term_status_symbol(JuMP.termination_status(model))
    primal = JuMP.primal_status(model)
    if primal != _MOI.FEASIBLE_POINT && primal != _MOI.NEARLY_FEASIBLE_POINT
        throw(
            InfeasiblePlanError(
                st,
                "programme $(typeof(prog.objective)) returned termination " *
                    "status :$st with primal status $primal"
            )
        )
    end
    if st === :time_limit
        @warn "solve_plan reached time_limit before proving optimality" objective = typeof(prog.objective)
    end

    prob = prog.problem
    x_var = prog.variables.x
    if prob.zones === nothing
        raw = Float64.(JuMP.value.(x_var))
        x_sel = prog.decision_type === :binary ?
            Float64[v >= 0.5 ? 1.0 : 0.0 for v in raw] :
            Float64[clamp(v, 0.0, 1.0) for v in raw]
        X_zone = nothing
    else
        raw = Float64.(JuMP.value.(x_var))
        X_zone = if prog.decision_type === :binary
            M_bin = zeros(Float64, size(raw))
            for i in axes(raw, 1)
                z_best = argmax(@view raw[i, :])
                if raw[i, z_best] >= 0.5
                    M_bin[i, z_best] = 1.0
                end
            end
            M_bin
        else
            clamp.(raw, 0.0, 1.0)
        end
        x_sel = vec(sum(X_zone; dims = 2))
    end

    raw_obj = JuMP.objective_value(model)
    obj_val = if raw_obj isa Real
        Float64(raw_obj)
    else
        throw(PlanSpecificationError("expected scalar objective value from JuMP model, got $(typeof(raw_obj))"))
    end
    gap = _safe_mip_gap(model, prog.decision_type, st)
    method = prog.decision_type === :binary ? :milp : :lp
    sol = _build_solution_from_selection(
        prob, x_sel, X_zone, obj_val, gap, st, elapsed,
        method, prog.objective
    )
    has_positive_budget = hasproperty(prog.objective, :budget) &&
        prog.objective.budget > 0.0
    if sol.cost == 0.0 && prob.boundary_penalty > 0.0 && has_positive_budget
        @warn "solve_plan selected an empty reserve (cost == 0.0) despite a positive " *
            "budget; boundary_penalty ($(prob.boundary_penalty)) likely dominates the " *
            "primary objective scale. Use `calibrate_blm(prob, objective)` or set " *
            "`boundary_scale = :relative` on shortfall objectives." objective = typeof(prog.objective) boundary_penalty = prob.boundary_penalty budget = prog.objective.budget
    end
    return sol
end

function solve_plan(
        prob::ConservationProblem,
        objective::AbstractConservationObjective;
        optimizer,
        time_limit::Union{Nothing, Real} = nothing,
        mip_gap::Union{Nothing, Real} = nothing,
        boundary_formulation::Symbol = :simple,
        decision_type::Symbol = :binary,
        silent::Bool = true
    )
    prog = build_program(prob, objective; boundary_formulation, decision_type)
    return solve_plan(prog; optimizer, time_limit, mip_gap, silent)
end

function _resolve_problem_objective(
        prob::ConservationProblem,
        objective::Union{Nothing, AbstractConservationObjective},
        budget::Union{Nothing, Real} = nothing
    )
    if objective !== nothing
        return objective
    elseif budget !== nothing
        mode = prob.targets === nothing ? :uncapped : :capped
        return MaxCoverageObjective(budget; mode)
    elseif prob.objective !== nothing
        return prob.objective
    elseif prob.targets !== nothing
        return MinSetObjective()
    else
        throw(
            PlanSpecificationError(
                "problem has neither an attached objective nor targets; pass an " *
                    "`AbstractConservationObjective` explicitly or attach `objective` / " *
                    "`targets` to the ConservationProblem"
            )
        )
    end
end

function solve_plan(
        prob::ConservationProblem;
        optimizer,
        objective::Union{Nothing, AbstractConservationObjective} = nothing,
        time_limit::Union{Nothing, Real} = nothing,
        mip_gap::Union{Nothing, Real} = nothing,
        boundary_formulation::Symbol = :simple,
        decision_type::Symbol = :binary,
        silent::Bool = true
    )
    obj = _resolve_problem_objective(prob, objective)
    return solve_plan(
        prob, obj; optimizer, time_limit, mip_gap,
        boundary_formulation, decision_type, silent
    )
end
