# Multi-period dynamic reserve design and staged-intervention scheduling (Costello &
# Polasky 2004; Meir, Andelman & Possingham 2004; Moilanen & Cabeza 2007).
# Solver-agnostic JuMP MILP/LP formulation supporting per-period budget caps, discounting,
# directed prerequisite chains, irreversible or reversible decisions, and habitat loss
# probabilities.

"""
    DynamicConservationProblem(base_problem::ConservationProblem,
                               n_periods::Integer;
                               period_budgets,
                               discount_factor::Real = 1.0,
                               prerequisites = Pair{Int,Int}[],
                               prerequisite_lag::Integer = 0,
                               loss_probabilities = nothing,
                               irreversible::Bool = true,
                               period_names = nothing)

Immutable multi-period dynamic conservation planning problem wrapping a single-zone
[`ConservationProblem`](@ref) over `T = n_periods` discrete planning periods.

Models staged unit/intervention activation decisions `x[i, t] ∈ {0, 1}` with active status
`y[i, t]`:
- When `irreversible = true` (default), each unit can be activated at most once
  (`∑_t x[i, t] ≤ 1`), remains permanently active thereafter
  (`y[i, t] = ∑_{τ ≤ t} x[i, τ]`), and incurs its acquisition cost `c_i` only in the period
  it is activated.
- When `irreversible = false`, activation is reversible/recurring per period
  (`y[i, t] = x[i, t]`), incurring `c_i` in every period it is active.

Keywords:
- `period_budgets`: nonnegative per-period budget caps (length-`T` vector, or scalar
  broadcast to all `T` periods; `Inf` disables the cap in that period).
- `discount_factor`: per-period discount factor `δ ∈ (0, 1]` (default `1.0`); period `t`
  carries weight `δ^(t - 1)`.
- `prerequisites`: vector of directed `i => j` pairs requiring unit/intervention `i` to be
  active by period `t - prerequisite_lag` before unit `j` may be active in period `t`
  (`y[j, t] ≤ y[i, t - prerequisite_lag]`, and `y[j, t] = 0` for `t ≤ prerequisite_lag`).
- `prerequisite_lag`: integer period lag `≥ 0` for prerequisite constraints (`0` = same or
  earlier period; `1` = strictly earlier period, e.g. pilot trial before full rollout).
- `loss_probabilities`: optional per-period habitat loss probabilities for unprotected
  units (`nothing` = zero loss, length-`N` vector constant across periods, or `N × T`
  matrix in `[0, 1]`). A unit activated in period `t` retains expected survival fraction
  `s[i, t] = ∏_{τ=1}^{t-1} (1 - p[i, τ])`, incentivising early protection of high-threat
  units.
- `irreversible`: whether activation is permanent (default `true`).
- `period_names`: optional length-`T` vector of unique period labels (`:t_1, ..., :t_T` by
  default).
"""
struct DynamicConservationProblem
    base_problem::ConservationProblem
    n_periods::Int
    period_budgets::Vector{Float64}
    discount_factor::Float64
    prerequisites::Vector{Pair{Int, Int}}
    prerequisite_lag::Int
    loss_probabilities::Matrix{Float64}
    survival_factors::Matrix{Float64}
    irreversible::Bool
    period_names::Vector{Symbol}

    function DynamicConservationProblem(
            base_problem::ConservationProblem,
            n_periods::Integer;
            period_budgets::Union{Real, AbstractVector{<:Real}},
            discount_factor::Real = 1.0,
            prerequisites::AbstractVector{<:Pair{<:Integer, <:Integer}} = Pair{Int, Int}[],
            prerequisite_lag::Integer = 0,
            loss_probabilities::Union{
                Nothing, AbstractVector{<:Real}, AbstractMatrix{<:Real},
            } = nothing,
            irreversible::Bool = true,
            period_names::Union{Nothing, AbstractVector} = nothing
        )
        base_problem.zones === nothing ||
            throw(PlanSpecificationError("DynamicConservationProblem currently supports single-zone problems only"))
        T = Int(n_periods)
        T >= 1 || throw(ArgumentError("n_periods must be >= 1, got $n_periods"))
        N = n_units(base_problem)

        budgets = if period_budgets isa Real
            b = Float64(period_budgets)
            (!isnan(b) && b >= 0.0) ||
                throw(ArgumentError("period_budgets must be nonnegative (and not NaN), got $period_budgets"))
            fill(b, T)
        else
            length(period_budgets) == T ||
                throw(PlanSpecificationError("period_budgets has length $(length(period_budgets)), expected $T"))
            out = Vector{Float64}(undef, T)
            for t in 1:T
                b = Float64(period_budgets[t])
                (!isnan(b) && b >= 0.0) ||
                    throw(ArgumentError("period_budgets[$t] must be nonnegative (and not NaN), got $(period_budgets[t])"))
                out[t] = b
            end
            out
        end

        delta = Float64(discount_factor)
        (isfinite(delta) && 0.0 < delta <= 1.0) ||
            throw(ArgumentError("discount_factor must lie in (0, 1], got $discount_factor"))

        lag = Int(prerequisite_lag)
        lag >= 0 || throw(ArgumentError("prerequisite_lag must be >= 0, got $prerequisite_lag"))

        prereqs = Pair{Int, Int}[]
        seen = Set{Tuple{Int, Int}}()
        for pair in prerequisites
            pre = Int(first(pair))
            dep = Int(last(pair))
            (1 <= pre <= N && 1 <= dep <= N) ||
                throw(ArgumentError("prerequisite ($pre => $dep) out of bounds for $N planning units"))
            pre == dep &&
                throw(PlanSpecificationError("unit $pre cannot be a prerequisite of itself"))
            if !((pre, dep) in seen)
                push!(seen, (pre, dep))
                push!(prereqs, pre => dep)
            end
        end

        lp = zeros(Float64, N, T)
        if loss_probabilities !== nothing
            if loss_probabilities isa AbstractVector
                length(loss_probabilities) == N ||
                    throw(PlanSpecificationError("loss_probabilities vector has length $(length(loss_probabilities)), expected $N"))
                for i in 1:N
                    p = Float64(loss_probabilities[i])
                    (isfinite(p) && 0.0 <= p <= 1.0) ||
                        throw(ArgumentError("loss_probabilities[$i] must lie in [0, 1], got $(loss_probabilities[i])"))
                    for t in 1:T
                        lp[i, t] = p
                    end
                end
            else
                size(loss_probabilities) == (N, T) ||
                    throw(PlanSpecificationError("loss_probabilities matrix has size $(size(loss_probabilities)), expected ($N, $T)"))
                for t in 1:T, i in 1:N
                    p = Float64(loss_probabilities[i, t])
                    (isfinite(p) && 0.0 <= p <= 1.0) ||
                        throw(ArgumentError("loss_probabilities[$i, $t] must lie in [0, 1], got $(loss_probabilities[i, t])"))
                    lp[i, t] = p
                end
            end
        end

        surv = ones(Float64, N, T)
        for t in 2:T, i in 1:N
            surv[i, t] = surv[i, t - 1] * (1.0 - lp[i, t - 1])
        end

        pnames = period_names === nothing ? [Symbol(:t_, t) for t in 1:T] :
            Symbol[Symbol(nm) for nm in period_names]
        length(pnames) == T ||
            throw(PlanSpecificationError("period_names has length $(length(pnames)), expected $T"))
        allunique(pnames) ||
            throw(PlanSpecificationError("period_names must be distinct"))

        return new(base_problem, T, budgets, delta, prereqs, lag, lp, surv, irreversible, pnames)
    end
end

"""
    n_periods(dprob::DynamicConservationProblem) -> Int

Return the number of planning periods `T` in `dprob`.
"""
n_periods(dprob::DynamicConservationProblem) = dprob.n_periods
n_units(dprob::DynamicConservationProblem) = n_units(dprob.base_problem)
n_features(dprob::DynamicConservationProblem) = n_features(dprob.base_problem)

"""
    DynamicConservationProgram

A solver-agnostic `JuMP.Model` compiled from a [`DynamicConservationProblem`](@ref) and an
[`AbstractConservationObjective`](@ref) by [`build_dynamic_program`](@ref).

Fields:
- `objective::AbstractConservationObjective`: the objective descriptor.
- `model::JuMP.Model`: solver-free `JuMP.Model`.
- `variables::NamedTuple`: named handles to decision variables (`x`, `y`, and objective
  auxiliaries).
- `constraints::NamedTuple`: named handles to model constraints (`period_budgets`,
  `state_link`, `prerequisites`, etc.).
- `boundary_formulation::Symbol`: `:simple` or `:knapsack`.
- `decision_type::Symbol`: `:binary` (MILP) or `:proportion` (LP relaxation).
- `evaluation_mode::Symbol`: `:cumulative` (discounted across all periods) or `:terminal`
  (evaluated at final period `T`).
- `problem::DynamicConservationProblem`: source dynamic problem.
"""
struct DynamicConservationProgram{
        O <: AbstractConservationObjective, V <: NamedTuple, C <: NamedTuple,
    }
    objective::O
    model::JuMP.Model
    variables::V
    constraints::C
    boundary_formulation::Symbol
    decision_type::Symbol
    evaluation_mode::Symbol
    problem::DynamicConservationProblem
end

"""
    DynamicConservationSolution

Immutable result returned by [`solve_dynamic_plan`](@ref).

Fields:
- `schedule::Matrix{Float64}`: `N × T` activation matrix `x[i, t] ∈ [0, 1]` (`1.0` when
  unit `i` is activated in period `t`).
- `cumulative_selected::Matrix{Float64}`: `N × T` active status matrix `y[i, t]`
  (`∑_{τ ≤ t} x[i, τ]` if irreversible, else `x[i, t]`).
- `effective_selected::Matrix{Float64}`: `N × T` survival-weighted effective presence
  `e[i, t]` accounting for `loss_probabilities`.
- `period_costs::Vector{Float64}`: length-`T` undiscounted expenditure in each period.
- `total_cost::Float64`: total undiscounted expenditure `∑_t period_costs[t]`.
- `discounted_cost::Float64`: discounted expenditure `∑_t δ^(t - 1) period_costs[t]`.
- `period_representation::Matrix{Float64}`: `M × T` expected feature representation (or
  exact persistence probability under [`ProbabilisticCoverageTarget`](@ref)) in each period.
- `period_boundary_length::Vector{Float64}`: length-`T` reserve perimeter `B(y[:, t])`.
- `period_connectivity_penalty::Vector{Float64}`: length-`T` asymmetric connectivity penalty
  `C(y[:, t])`.
- `final_targets_met::Vector{Bool}`: whether each feature meets its target at period `T`
  (empty when `base_problem.targets === nothing`).
- `objective_value::Float64`: optimal objective value achieved by the solver.
- `mip_gap::Float64`: relative MIP optimality gap.
- `status::Symbol`: solver termination status (`:optimal`, `:time_limit`, etc.).
- `solve_time::Float64`: wall-clock solve time in seconds.
- `method::Symbol`: `:milp` or `:lp`.
- `problem::DynamicConservationProblem`: reference to the source dynamic problem.
- `objective::AbstractConservationObjective`: objective solved.
"""
struct DynamicConservationSolution
    schedule::Matrix{Float64}
    cumulative_selected::Matrix{Float64}
    effective_selected::Matrix{Float64}
    period_costs::Vector{Float64}
    total_cost::Float64
    discounted_cost::Float64
    period_representation::Matrix{Float64}
    period_boundary_length::Vector{Float64}
    period_connectivity_penalty::Vector{Float64}
    final_targets_met::Vector{Bool}
    objective_value::Float64
    mip_gap::Float64
    status::Symbol
    solve_time::Float64
    method::Symbol
    problem::DynamicConservationProblem
    objective::AbstractConservationObjective
end

# ------------------------------------------------------------------------------
# Internal dynamic-programme helpers
# ------------------------------------------------------------------------------

function _dynamic_target_levels(prob::ConservationProblem)
    prob.targets === nothing && return zeros(Float64, n_features(prob))
    T_raw = resolve_targets(prob)
    if !(prob.targets isa ProbabilisticCoverageTarget)
        return T_raw
    end
    M = length(T_raw)
    L = zeros(Float64, M)
    for j in 1:M
        tj = T_raw[j]
        if tj <= 0.0
            L[j] = 0.0
        elseif tj >= 1.0 - 1.0e-15
            L[j] = 1.0
        else
            L[j] = -log1p(-tj)
        end
    end
    return L
end

function _dynamic_feature_expr(
        prob::ConservationProblem,
        R_mat::AbstractMatrix{Float64},
        surv::Matrix{Float64},
        irreversible::Bool,
        x::Matrix{JuMP.VariableRef},
        j::Int,
        t::Int,
        L::Vector{Float64}
    )
    N = size(R_mat, 1)
    expr = JuMP.AffExpr(0.0)
    tau_start = irreversible ? 1 : t
    if prob.targets isa ProbabilisticCoverageTarget
        T_raw = resolve_targets(prob)
        tj = T_raw[j]
        lj = L[j]
        for tau in tau_start:t, i in 1:N
            p_eff = clamp(surv[i, tau] * R_mat[i, j], 0.0, 1.0)
            p_eff <= 0.0 && continue
            coeff = if tj <= 0.0
                0.0
            elseif tj >= 1.0 - 1.0e-15
                p_eff >= 1.0 - 1.0e-15 ? 1.0 : 0.0
            else
                p_eff >= 1.0 - 1.0e-15 ? lj : -log1p(-p_eff)
            end
            coeff == 0.0 && continue
            JuMP.add_to_expression!(expr, coeff, x[i, tau])
        end
    else
        for tau in tau_start:t, i in 1:N
            v = surv[i, tau] * R_mat[i, j]
            v == 0.0 && continue
            JuMP.add_to_expression!(expr, v, x[i, tau])
        end
    end
    return expr
end

function _dynamic_period_representation(
        dprob::DynamicConservationProblem,
        X_sched::Matrix{Float64},
        E_eff::Matrix{Float64}
    )
    prob = dprob.base_problem
    N = n_units(prob)
    M = n_features(prob)
    T = dprob.n_periods
    rep = zeros(Float64, M, T)
    if prob.targets isa ProbabilisticCoverageTarget
        R = Matrix{Float64}(prob.representation)
        surv = dprob.survival_factors
        for t in 1:T
            tau_start = dprob.irreversible ? 1 : t
            for j in 1:M
                log_fail = 0.0
                certain = false
                for tau in tau_start:t, i in 1:N
                    xit = X_sched[i, tau]
                    xit <= 0.0 && continue
                    p_eff = clamp(surv[i, tau] * R[i, j], 0.0, 1.0)
                    if p_eff >= 1.0 - 1.0e-15 && xit >= 1.0 - 1.0e-12
                        certain = true
                        break
                    elseif p_eff > 0.0
                        log_fail += xit * log1p(-min(p_eff, 1.0 - 1.0e-15))
                    end
                end
                rep[j, t] = certain ? 1.0 : clamp(1.0 - exp(log_fail), 0.0, 1.0)
            end
        end
    else
        R = prob.representation
        for t in 1:T
            rep[:, t] .= transpose(R) * view(E_eff, :, t)
        end
    end
    return rep
end

# ------------------------------------------------------------------------------
# Main dynamic MILP builder: build_dynamic_program
# ------------------------------------------------------------------------------

"""
    build_dynamic_program(dprob::DynamicConservationProblem,
                          objective::AbstractConservationObjective;
                          boundary_formulation::Symbol = :simple,
                          decision_type::Symbol = :binary,
                          evaluation_mode::Symbol = :auto) -> DynamicConservationProgram

Compile a [`DynamicConservationProblem`](@ref) and an
[`AbstractConservationObjective`](@ref) into a solver-agnostic
[`DynamicConservationProgram`](@ref) wrapping a `JuMP.Model`.

Keywords:
- `boundary_formulation`: `:simple` (default) or `:knapsack` linearization for boundary
  penalties.
- `decision_type`: `:binary` (default; MILP `x[i, t] ∈ {0, 1}`) or `:proportion` (LP
  relaxation `x[i, t] ∈ [0, 1]`).
- `evaluation_mode`:
  - `:auto` (default): uses `:terminal` for [`MinSetObjective`](@ref) (targets enforced at
    period `T`, discounted expenditure minimised) and `:cumulative` for all
    budget-constrained objectives (discounted representation / coverage / shortfall summed
    over periods `t = 1, …, T`).
  - `:cumulative`: evaluates period benefits/shortfalls and spatial penalties across all
    periods `t = 1, …, T` with discount weights `δ^(t - 1)`.
  - `:terminal`: evaluates objective benefits/shortfalls and spatial penalties at period `T`
    only (still respecting all per-period budgets, prerequisites, and habitat loss).
"""
function build_dynamic_program(
        dprob::DynamicConservationProblem,
        objective::AbstractConservationObjective;
        boundary_formulation::Symbol = :simple,
        decision_type::Symbol = :binary,
        evaluation_mode::Symbol = :auto
    )
    boundary_formulation in (:simple, :knapsack) ||
        throw(ArgumentError("boundary_formulation must be :simple or :knapsack, got :$boundary_formulation"))
    decision_type in (:binary, :proportion) ||
        throw(ArgumentError("decision_type must be :binary or :proportion, got :$decision_type"))
    evaluation_mode in (:auto, :cumulative, :terminal) ||
        throw(ArgumentError("evaluation_mode must be :auto, :cumulative, or :terminal, got :$evaluation_mode"))

    mode = if evaluation_mode === :auto
        objective isa MinSetObjective ? :terminal : :cumulative
    else
        evaluation_mode
    end

    prob = dprob.base_problem
    N = n_units(prob)
    M = n_features(prob)
    T = dprob.n_periods
    delta = dprob.discount_factor
    surv = dprob.survival_factors
    irrev = dprob.irreversible
    eval_periods = mode === :terminal ? Int[T] : collect(1:T)
    K = length(eval_periods)

    model = JuMP.Model()
    var_dict = Dict{Symbol, Any}()
    con_dict = Dict{Symbol, Any}()

    x = JuMP.@variable(
        model, [1:N, 1:T], lower_bound = 0.0, upper_bound = 1.0, base_name = "x"
    )
    if decision_type === :binary
        for t in 1:T, i in 1:N
            JuMP.set_binary(x[i, t])
        end
    end
    y = JuMP.@variable(
        model, [1:N, 1:T], lower_bound = 0.0, upper_bound = 1.0, base_name = "y"
    )

    # Link activation decisions x[i, t] to active status y[i, t] and apply unit locks.
    state_link = Matrix{JuMP.ConstraintRef}(undef, N, T)
    for i in 1:N
        if irrev
            state_link[i, 1] = JuMP.@constraint(model, y[i, 1] == x[i, 1])
            for t in 2:T
                state_link[i, t] = JuMP.@constraint(model, y[i, t] == y[i, t - 1] + x[i, t])
            end
        else
            for t in 1:T
                state_link[i, t] = JuMP.@constraint(model, y[i, t] == x[i, t])
            end
        end
        st = prob.status[i]
        if st === :locked_out
            for t in 1:T
                JuMP.fix(x[i, t], 0.0; force = true)
            end
        elseif st === :locked_in
            if irrev
                JuMP.fix(x[i, 1], 1.0; force = true)
                for t in 2:T
                    JuMP.fix(x[i, t], 0.0; force = true)
                end
            else
                for t in 1:T
                    JuMP.fix(x[i, t], 1.0; force = true)
                end
            end
        end
    end
    var_dict[:x] = x
    var_dict[:y] = y
    con_dict[:state_link] = state_link

    # Per-period cost expressions and budget caps.
    period_cost_exprs = Vector{JuMP.AffExpr}(undef, T)
    budget_cons = JuMP.ConstraintRef[]
    total_cost_expr = JuMP.AffExpr(0.0)
    disc_cost_expr = JuMP.AffExpr(0.0)
    for t in 1:T
        ce = JuMP.AffExpr(0.0)
        dt = delta^(t - 1)
        for i in 1:N
            ci = prob.costs[i]
            ci == 0.0 && continue
            JuMP.add_to_expression!(ce, ci, x[i, t])
            JuMP.add_to_expression!(total_cost_expr, ci, x[i, t])
            JuMP.add_to_expression!(disc_cost_expr, dt * ci, x[i, t])
        end
        period_cost_exprs[t] = ce
        if isfinite(dprob.period_budgets[t])
            push!(budget_cons, JuMP.@constraint(model, ce <= dprob.period_budgets[t]))
        end
    end
    isempty(budget_cons) || (con_dict[:period_budgets] = budget_cons)

    # Directed prerequisite constraints: y[dep, t] <= y[pre, t - lag].
    if !isempty(dprob.prerequisites)
        lag = dprob.prerequisite_lag
        pcons = JuMP.ConstraintRef[]
        for (pre, dep) in dprob.prerequisites
            for t in 1:T
                if t <= lag
                    push!(pcons, JuMP.@constraint(model, y[dep, t] <= 0.0))
                else
                    push!(pcons, JuMP.@constraint(model, y[dep, t] <= y[pre, t - lag]))
                end
            end
        end
        con_dict[:prerequisites] = pcons
    end

    # Discounted spatial penalties across evaluated periods.
    b_divisor = _boundary_scale_divisor(prob, objective)
    penalty_expr = JuMP.AffExpr(0.0)
    has_bpen = prob.boundary_penalty > 0.0 && prob.boundary_matrix !== nothing
    has_cpen = prob.connectivity_penalty > 0.0 &&
        (prob.connectivity_matrix !== nothing || prob.signed_connectivity !== nothing)
    if has_bpen
        u_list = Any[]
        for t in eval_periods
            b_expr_t, u_t, _ = _add_boundary_terms!(
                model, prob, view(y, :, t), boundary_formulation
            )
            u_t === nothing || push!(u_list, u_t)
            JuMP.add_to_expression!(
                penalty_expr, (delta^(t - 1)) * prob.boundary_penalty / b_divisor, b_expr_t
            )
        end
        isempty(u_list) || (var_dict[:u] = u_list)
    end
    if has_cpen
        v_list = Any[]
        for t in eval_periods
            c_expr_t, v_t, _ = _add_connectivity_terms!(model, prob, view(y, :, t))
            v_t === nothing || push!(v_list, v_t)
            JuMP.add_to_expression!(
                penalty_expr, (delta^(t - 1)) * prob.connectivity_penalty, c_expr_t
            )
        end
        isempty(v_list) || (var_dict[:v] = v_list)
    end

    R_dense = Matrix{Float64}(prob.representation)
    L_vec = _dynamic_target_levels(prob)

    # Objective-specific constraints and objective expression.
    if objective isa MinSetObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("MinSetObjective requires targets on base_problem; attach them with `with_targets`"))
        tcons = Vector{JuMP.ConstraintRef}(undef, M)
        for j in 1:M
            fexpr = _dynamic_feature_expr(prob, R_dense, surv, irrev, x, j, T, L_vec)
            tcons[j] = JuMP.@constraint(model, fexpr >= L_vec[j])
        end
        con_dict[:targets] = tcons
        JuMP.@objective(model, Min, disc_cost_expr + penalty_expr)

    elseif objective isa MaxUtilityObjective
        con_dict[:total_budget] = JuMP.@constraint(model, total_cost_expr <= objective.budget)
        util_expr = JuMP.AffExpr(0.0)
        for t in eval_periods
            dt = delta^(t - 1)
            for j in 1:M
                fexpr = _dynamic_feature_expr(prob, R_dense, surv, irrev, x, j, t, L_vec)
                JuMP.add_to_expression!(util_expr, dt * prob.feature_weights[j], fexpr)
            end
        end
        JuMP.@objective(model, Max, util_expr - penalty_expr)

    elseif objective isa MaxCoverageObjective
        con_dict[:total_budget] = JuMP.@constraint(model, total_cost_expr <= objective.budget)
        cov_mode = prob.targets === nothing ? :uncapped : objective.mode
        if cov_mode === :uncapped
            if objective.mode === :features && prob.targets === nothing
                throw(PlanSpecificationError("MaxCoverageObjective(mode=:features) requires targets on base_problem"))
            end
            util_expr = JuMP.AffExpr(0.0)
            for t in eval_periods
                dt = delta^(t - 1)
                for j in 1:M
                    fexpr = _dynamic_feature_expr(prob, R_dense, surv, irrev, x, j, t, L_vec)
                    JuMP.add_to_expression!(util_expr, dt * prob.feature_weights[j], fexpr)
                end
            end
            JuMP.@objective(model, Max, util_expr - penalty_expr)
        elseif cov_mode === :features
            y_feat = JuMP.@variable(
                model, [1:M, 1:K], lower_bound = 0.0, upper_bound = 1.0, base_name = "y_cov"
            )
            if decision_type === :binary
                for k in 1:K, j in 1:M
                    JuMP.set_binary(y_feat[j, k])
                end
            end
            cov = Matrix{JuMP.ConstraintRef}(undef, M, K)
            cov_obj = JuMP.AffExpr(0.0)
            for k in 1:K
                t = eval_periods[k]
                dt = delta^(t - 1)
                for j in 1:M
                    fexpr = _dynamic_feature_expr(prob, R_dense, surv, irrev, x, j, t, L_vec)
                    cov[j, k] = JuMP.@constraint(model, fexpr >= L_vec[j] * y_feat[j, k])
                    JuMP.add_to_expression!(
                        cov_obj, dt * prob.feature_weights[j], y_feat[j, k]
                    )
                end
            end
            var_dict[:y_cov] = y_feat
            con_dict[:coverage] = cov
            JuMP.@objective(model, Max, cov_obj - penalty_expr)
        else
            y_cap = JuMP.@variable(model, [1:M, 1:K], lower_bound = 0.0, base_name = "y_cov")
            cov = Matrix{JuMP.ConstraintRef}(undef, M, K)
            cap_obj = JuMP.AffExpr(0.0)
            for k in 1:K
                t = eval_periods[k]
                dt = delta^(t - 1)
                for j in 1:M
                    JuMP.set_upper_bound(y_cap[j, k], L_vec[j])
                    fexpr = _dynamic_feature_expr(prob, R_dense, surv, irrev, x, j, t, L_vec)
                    cov[j, k] = JuMP.@constraint(model, y_cap[j, k] <= fexpr)
                    JuMP.add_to_expression!(
                        cap_obj, dt * prob.feature_weights[j], y_cap[j, k]
                    )
                end
            end
            var_dict[:y_cov] = y_cap
            con_dict[:coverage] = cov
            JuMP.@objective(model, Max, cap_obj - penalty_expr)
        end

    elseif objective isa MinShortfallObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("MinShortfallObjective requires targets on base_problem"))
        con_dict[:total_budget] = JuMP.@constraint(model, total_cost_expr <= objective.budget)
        s_sf = JuMP.@variable(model, [1:M, 1:K], lower_bound = 0.0, base_name = "s")
        scons = Matrix{JuMP.ConstraintRef}(undef, M, K)
        sf_expr = JuMP.AffExpr(0.0)
        for k in 1:K
            t = eval_periods[k]
            dt = delta^(t - 1)
            for j in 1:M
                fexpr = _dynamic_feature_expr(prob, R_dense, surv, irrev, x, j, t, L_vec)
                scons[j, k] = JuMP.@constraint(model, fexpr + s_sf[j, k] >= L_vec[j])
                wj = _shortfall_weight(prob.feature_weights[j], L_vec[j], objective.relative)
                wj == 0.0 || JuMP.add_to_expression!(sf_expr, dt * wj, s_sf[j, k])
            end
        end
        var_dict[:s] = s_sf
        con_dict[:shortfall] = scons
        JuMP.@objective(model, Min, sf_expr + penalty_expr)

    elseif objective isa MinLargestShortfallObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("MinLargestShortfallObjective requires targets on base_problem"))
        con_dict[:total_budget] = JuMP.@constraint(model, total_cost_expr <= objective.budget)
        s_lsf = JuMP.@variable(model, [1:M, 1:K], lower_bound = 0.0, base_name = "s")
        t_lsf = JuMP.@variable(model, [1:K], lower_bound = 0.0, base_name = "t_sf")
        scons = Matrix{JuMP.ConstraintRef}(undef, M, K)
        mcons = Matrix{JuMP.ConstraintRef}(undef, M, K)
        obj_expr = JuMP.AffExpr(0.0)
        for k in 1:K
            t = eval_periods[k]
            dt = delta^(t - 1)
            for j in 1:M
                fexpr = _dynamic_feature_expr(prob, R_dense, surv, irrev, x, j, t, L_vec)
                scons[j, k] = JuMP.@constraint(model, fexpr + s_lsf[j, k] >= L_vec[j])
                wj = _shortfall_weight(prob.feature_weights[j], L_vec[j], objective.relative)
                mcons[j, k] = JuMP.@constraint(model, wj * s_lsf[j, k] <= t_lsf[k])
            end
            JuMP.add_to_expression!(obj_expr, dt, t_lsf[k])
        end
        var_dict[:s] = s_lsf
        var_dict[:t] = t_lsf
        con_dict[:shortfall] = scons
        con_dict[:minimax] = mcons
        JuMP.@objective(model, Min, obj_expr + penalty_expr)

    elseif objective isa CVaRPortfolioObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("CVaRPortfolioObjective requires targets on base_problem"))
        prob.scenarios === nothing &&
            throw(PlanSpecificationError("CVaRPortfolioObjective requires scenarios on base_problem; attach them with `with_scenarios`"))
        con_dict[:total_budget] = JuMP.@constraint(model, total_cost_expr <= objective.budget)
        S = n_scenarios(prob)
        s_cv = JuMP.@variable(model, [1:M, 1:K, 1:S], lower_bound = 0.0, base_name = "s")
        eta = JuMP.@variable(model, base_name = "eta")
        z_cv = JuMP.@variable(model, [1:S], lower_bound = 0.0, base_name = "z")
        scons = Array{JuMP.ConstraintRef, 3}(undef, M, K, S)
        cvar_cons = Vector{JuMP.ConstraintRef}(undef, S)
        exp_loss = JuMP.AffExpr(0.0)
        p_w = prob.scenario_weights
        for sc in 1:S
            R_sc = prob.scenarios[sc]
            L_expr = JuMP.AffExpr(0.0)
            for k in 1:K
                t = eval_periods[k]
                dt = delta^(t - 1)
                for j in 1:M
                    fexpr = _dynamic_feature_expr(prob, R_sc, surv, irrev, x, j, t, L_vec)
                    scons[j, k, sc] = JuMP.@constraint(
                        model, fexpr + s_cv[j, k, sc] >= L_vec[j]
                    )
                    wj = _shortfall_weight(
                        prob.feature_weights[j], L_vec[j], objective.relative
                    )
                    wj == 0.0 || JuMP.add_to_expression!(L_expr, dt * wj, s_cv[j, k, sc])
                end
            end
            cvar_cons[sc] = JuMP.@constraint(model, z_cv[sc] >= L_expr - eta)
            JuMP.add_to_expression!(exp_loss, p_w[sc], L_expr)
        end
        cvar_expr = JuMP.AffExpr(0.0, eta => 1.0)
        inv_alpha = 1.0 / objective.alpha
        for sc in 1:S
            JuMP.add_to_expression!(cvar_expr, inv_alpha * p_w[sc], z_cv[sc])
        end
        var_dict[:s] = s_cv
        var_dict[:eta] = eta
        var_dict[:z] = z_cv
        con_dict[:shortfall] = scons
        con_dict[:cvar] = cvar_cons
        lam = objective.lambda
        JuMP.@objective(model, Min, (1.0 - lam) * exp_loss + lam * cvar_expr + penalty_expr)

    elseif objective isa RobustMinShortfallObjective
        prob.targets === nothing &&
            throw(PlanSpecificationError("RobustMinShortfallObjective requires targets on base_problem"))
        prob.scenarios === nothing &&
            throw(PlanSpecificationError("RobustMinShortfallObjective requires scenarios on base_problem; attach them with `with_scenarios`"))
        con_dict[:total_budget] = JuMP.@constraint(model, total_cost_expr <= objective.budget)
        S = n_scenarios(prob)
        s_rb = JuMP.@variable(model, [1:M, 1:K, 1:S], lower_bound = 0.0, base_name = "s")
        t_rb = JuMP.@variable(model, lower_bound = 0.0, base_name = "t_rob")
        scons = Array{JuMP.ConstraintRef, 3}(undef, M, K, S)
        rob_cons = Vector{JuMP.ConstraintRef}(undef, S)
        for sc in 1:S
            R_sc = prob.scenarios[sc]
            L_expr = JuMP.AffExpr(0.0)
            for k in 1:K
                t = eval_periods[k]
                dt = delta^(t - 1)
                for j in 1:M
                    fexpr = _dynamic_feature_expr(prob, R_sc, surv, irrev, x, j, t, L_vec)
                    scons[j, k, sc] = JuMP.@constraint(
                        model, fexpr + s_rb[j, k, sc] >= L_vec[j]
                    )
                    wj = _shortfall_weight(
                        prob.feature_weights[j], L_vec[j], objective.relative
                    )
                    wj == 0.0 || JuMP.add_to_expression!(L_expr, dt * wj, s_rb[j, k, sc])
                end
            end
            rob_cons[sc] = JuMP.@constraint(model, L_expr <= t_rb)
        end
        var_dict[:s] = s_rb
        var_dict[:t] = t_rb
        con_dict[:shortfall] = scons
        con_dict[:robust] = rob_cons
        JuMP.@objective(model, Min, t_rb + penalty_expr)
    else
        throw(PlanSpecificationError("unsupported objective type $(typeof(objective))"))
    end

    vars = (; (k => var_dict[k] for k in sort!(collect(keys(var_dict))))...)
    cons = (; (k => con_dict[k] for k in sort!(collect(keys(con_dict))))...)
    return DynamicConservationProgram(
        objective, model, vars, cons, boundary_formulation, decision_type, mode, dprob
    )
end

# ------------------------------------------------------------------------------
# Solver dispatch: solve_dynamic_plan
# ------------------------------------------------------------------------------

"""
    solve_dynamic_plan(dprob::DynamicConservationProblem,
                       objective::AbstractConservationObjective,
                       optimizer;
                       time_limit = nothing,
                       mip_gap = nothing,
                       boundary_formulation::Symbol = :simple,
                       decision_type::Symbol = :binary,
                       evaluation_mode::Symbol = :auto,
                       silent::Bool = true) -> DynamicConservationSolution
    solve_dynamic_plan(dprog::DynamicConservationProgram, optimizer; kwargs...) -> DynamicConservationSolution
    solve_dynamic_plan(dprob::DynamicConservationProblem,
                       objective::AbstractConservationObjective;
                       optimizer, kwargs...) -> DynamicConservationSolution
    solve_dynamic_plan(dprog::DynamicConservationProgram;
                       optimizer, kwargs...) -> DynamicConservationSolution

Solve a multi-period [`DynamicConservationProgram`](@ref) (or build and solve one from
`dprob` and `objective`) using any JuMP-compatible `optimizer` (for example
`HiGHS.Optimizer`).

Throws [`InfeasiblePlanError`](@ref) if the dynamic programme has no feasible primal
solution.
"""
function solve_dynamic_plan(
        dprog::DynamicConservationProgram,
        optimizer;
        time_limit::Union{Nothing, Real} = nothing,
        mip_gap::Union{Nothing, Real} = nothing,
        silent::Bool = true
    )
    optimizer === nothing &&
        throw(ArgumentError("solve_dynamic_plan requires a JuMP optimizer (for example HiGHS.Optimizer)"))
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

    model = dprog.model
    JuMP.set_optimizer(model, optimizer)
    if silent && _MOI.supports(JuMP.backend(model), _MOI.Silent())
        JuMP.set_silent(model)
    end
    if time_limit !== nothing
        JuMP.set_time_limit_sec(model, Float64(time_limit))
    end
    if mip_gap !== nothing && dprog.decision_type === :binary
        try
            JuMP.set_optimizer_attribute(
                model, _MOI.RelativeGapTolerance(), Float64(mip_gap)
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
                "dynamic programme $(typeof(dprog.objective)) returned termination " *
                    "status :$st with primal status $primal"
            )
        )
    end
    if st === :time_limit
        @warn "solve_dynamic_plan reached time_limit before proving optimality" objective = typeof(dprog.objective)
    end

    dprob = dprog.problem
    prob = dprob.base_problem
    N = n_units(prob)
    T = dprob.n_periods
    x_raw = Float64.(JuMP.value.(dprog.variables.x))
    X_sched = Matrix{Float64}(undef, N, T)
    if dprog.decision_type === :binary
        for t in 1:T, i in 1:N
            X_sched[i, t] = x_raw[i, t] >= 0.5 ? 1.0 : 0.0
        end
    else
        for t in 1:T, i in 1:N
            X_sched[i, t] = clamp(x_raw[i, t], 0.0, 1.0)
        end
    end

    Y_cum = Matrix{Float64}(undef, N, T)
    E_eff = Matrix{Float64}(undef, N, T)
    surv = dprob.survival_factors
    if dprob.irreversible
        for i in 1:N
            acc_y = 0.0
            acc_e = 0.0
            for t in 1:T
                acc_y += X_sched[i, t]
                acc_e += surv[i, t] * X_sched[i, t]
                Y_cum[i, t] = min(1.0, acc_y)
                E_eff[i, t] = acc_e
            end
        end
    else
        for t in 1:T, i in 1:N
            Y_cum[i, t] = X_sched[i, t]
            E_eff[i, t] = surv[i, t] * X_sched[i, t]
        end
    end

    period_costs = Vector{Float64}(undef, T)
    total_cost = 0.0
    disc_cost = 0.0
    delta = dprob.discount_factor
    for t in 1:T
        ct = dot(prob.costs, view(X_sched, :, t))
        period_costs[t] = ct
        total_cost += ct
        disc_cost += (delta^(t - 1)) * ct
    end

    rep = _dynamic_period_representation(dprob, X_sched, E_eff)
    blens = Float64[boundary_length(prob, view(Y_cum, :, t)) for t in 1:T]
    cpens = Float64[connectivity_penalty_value(prob, view(Y_cum, :, t)) for t in 1:T]
    final_met = _targets_met(prob, view(rep, :, T))

    raw_obj = JuMP.objective_value(model)
    obj_val = if raw_obj isa Real
        Float64(raw_obj)
    else
        throw(PlanSpecificationError("expected scalar objective value from JuMP model, got $(typeof(raw_obj))"))
    end
    gap = _safe_mip_gap(model, dprog.decision_type, st)
    method = dprog.decision_type === :binary ? :milp : :lp

    return DynamicConservationSolution(
        X_sched, Y_cum, E_eff, period_costs, total_cost, disc_cost, rep,
        blens, cpens, final_met, obj_val, gap, st, elapsed, method, dprob,
        dprog.objective
    )
end

function solve_dynamic_plan(
        dprog::DynamicConservationProgram;
        optimizer,
        time_limit::Union{Nothing, Real} = nothing,
        mip_gap::Union{Nothing, Real} = nothing,
        silent::Bool = true
    )
    return solve_dynamic_plan(dprog, optimizer; time_limit, mip_gap, silent)
end

function solve_dynamic_plan(
        dprob::DynamicConservationProblem,
        objective::AbstractConservationObjective,
        optimizer;
        time_limit::Union{Nothing, Real} = nothing,
        mip_gap::Union{Nothing, Real} = nothing,
        boundary_formulation::Symbol = :simple,
        decision_type::Symbol = :binary,
        evaluation_mode::Symbol = :auto,
        silent::Bool = true
    )
    dprog = build_dynamic_program(
        dprob, objective; boundary_formulation, decision_type, evaluation_mode
    )
    return solve_dynamic_plan(dprog, optimizer; time_limit, mip_gap, silent)
end

function solve_dynamic_plan(
        dprob::DynamicConservationProblem,
        objective::AbstractConservationObjective;
        optimizer,
        time_limit::Union{Nothing, Real} = nothing,
        mip_gap::Union{Nothing, Real} = nothing,
        boundary_formulation::Symbol = :simple,
        decision_type::Symbol = :binary,
        evaluation_mode::Symbol = :auto,
        silent::Bool = true
    )
    return solve_dynamic_plan(
        dprob, objective, optimizer;
        time_limit, mip_gap, boundary_formulation, decision_type, evaluation_mode, silent
    )
end
