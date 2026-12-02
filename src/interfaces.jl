# EcologicalInterfaces integration: makes ConservationProblem and ConservationSolution
# plug straight into DecisionAnalysis.outcomes without depending on DecisionAnalysis.

"""
    ReservePlanAction(name::Symbol, selected::AbstractVector{<:Real};
                      zone_allocation = nothing)
    ReservePlanAction(name::Symbol, sol::ConservationSolution)
    ReservePlanAction(sol::ConservationSolution)

An `EcologicalInterfaces.AbstractEcologicalAction` wrapping a candidate spatial reserve
plan so it can be applied to a [`ConservationProblem`](@ref) via `apply_action` and
evaluated across uncertainty draws via `simulate` and `outcome` (for example inside
`DecisionAnalysis.outcomes`).
"""
struct ReservePlanAction <: AbstractEcologicalAction
    name::Symbol
    selected::Vector{Float64}
    zone_allocation::Union{Nothing, Matrix{Float64}}

    function ReservePlanAction(
            name::Union{Symbol, AbstractString},
            selected::AbstractVector{<:Real};
            zone_allocation::Union{Nothing, AbstractMatrix{<:Real}} = nothing
        )
        sel = Float64[clamp(Float64(v), 0.0, 1.0) for v in selected]
        isempty(sel) &&
            throw(ArgumentError("ReservePlanAction requires at least one planning unit"))
        za = zone_allocation === nothing ? nothing : Matrix{Float64}(zone_allocation)
        if za !== nothing && size(za, 1) != length(sel)
            throw(ArgumentError("zone_allocation has $(size(za, 1)) rows for $(length(sel)) units"))
        end
        return new(Symbol(name), sel, za)
    end
end

function ReservePlanAction(name::Union{Symbol, AbstractString}, sol::ConservationSolution)
    return ReservePlanAction(name, sol.selected; zone_allocation = sol.zone_allocation)
end

function ReservePlanAction(sol::ConservationSolution)
    return ReservePlanAction(sol.method, sol)
end

"""
    PlannedConservationProblem(problem::ConservationProblem, action::ReservePlanAction)

Immutable pairing of a [`ConservationProblem`](@ref) (potentially parameterised for a
climate or SDM scenario via `with_parameters`) with a candidate [`ReservePlanAction`](@ref)
returned by `apply_action`. Calling `simulate` evaluates the plan deterministically under
`problem` and returns a [`ConservationSolution`](@ref).
"""
struct PlannedConservationProblem
    problem::ConservationProblem
    action::ReservePlanAction

    function PlannedConservationProblem(
            problem::ConservationProblem,
            action::ReservePlanAction
        )
        length(action.selected) == n_units(problem) ||
            throw(
            PlanSpecificationError(
                "ReservePlanAction has $(length(action.selected)) " *
                    "units for problem with $(n_units(problem)) units"
            )
        )
        if action.zone_allocation !== nothing &&
                size(action.zone_allocation, 2) != n_zones(problem)
            throw(
                PlanSpecificationError(
                    "ReservePlanAction has $(size(action.zone_allocation, 2)) " *
                        "zones for problem with $(n_zones(problem)) zones"
                )
            )
        end
        return new(problem, action)
    end
end

# with_parameters: update problem under a scenario index, scenario name, or NamedTuple draw.
function with_parameters(prob::ConservationProblem, scenario_idx::Integer)
    prob.scenarios === nothing &&
        throw(PlanSpecificationError("problem has no scenarios attached for with_parameters"))
    S = n_scenarios(prob)
    (1 <= scenario_idx <= S) ||
        throw(ArgumentError("scenario index $scenario_idx out of range 1:$S"))
    return _rebuild_problem(prob; representation = prob.scenarios[Int(scenario_idx)])
end

function with_parameters(prob::ConservationProblem, scenario_name::Symbol)
    prob.scenarios === nothing &&
        throw(PlanSpecificationError("problem has no scenarios attached for with_parameters"))
    idx = findfirst(==(scenario_name), prob.scenario_names)
    idx === nothing &&
        throw(ArgumentError("unknown scenario :$scenario_name; available $(prob.scenario_names)"))
    return _rebuild_problem(prob; representation = prob.scenarios[idx])
end

function with_parameters(prob::ConservationProblem, θ::NamedTuple)
    p = prob
    if haskey(θ, :scenario)
        sc = θ.scenario
        if sc isa Integer
            p = with_parameters(p, sc)
        else
            p = with_parameters(p, Symbol(sc))
        end
    end
    if haskey(θ, :representation)
        p = _rebuild_problem(p; representation = θ.representation)
    end
    if haskey(θ, :representation_multiplier)
        mult = Float64(θ.representation_multiplier)
        (isfinite(mult) && mult >= 0.0) ||
            throw(ArgumentError("representation_multiplier must be finite and nonnegative"))
        p = _rebuild_problem(p; representation = mult .* Matrix{Float64}(p.representation))
    end
    if haskey(θ, :costs)
        p = _rebuild_problem(p; costs = θ.costs)
    end
    if haskey(θ, :cost_multiplier)
        cm = Float64(θ.cost_multiplier)
        (isfinite(cm) && cm >= 0.0) ||
            throw(ArgumentError("cost_multiplier must be finite and nonnegative"))
        p = _rebuild_problem(p; costs = cm .* p.costs)
    end
    return p
end

# apply_action: attach a candidate plan or baseline no-intervention to a problem.
function apply_action(prob::ConservationProblem, action::ReservePlanAction)
    return PlannedConservationProblem(prob, action)
end

function apply_action(prob::ConservationProblem, sol::ConservationSolution)
    return PlannedConservationProblem(prob, ReservePlanAction(sol))
end

function apply_action(prob::ConservationProblem, ::NoIntervention)
    x0 = Float64[st === :locked_in ? 1.0 : 0.0 for st in prob.status]
    za = prob.zones === nothing ? nothing : zeros(Float64, n_units(prob), n_zones(prob))
    return PlannedConservationProblem(
        prob,
        ReservePlanAction(
            :no_intervention, x0;
            zone_allocation = za
        )
    )
end

# simulate: evaluate a planned conservation problem deterministically (ignores rng).
function simulate(pp::PlannedConservationProblem; rng::AbstractRNG = Random.default_rng())
    _ = rng
    prob = pp.problem
    act = pp.action
    x = act.selected
    X = act.zone_allocation
    cost = X === nothing ? _plan_cost(prob, x) : _plan_cost(prob, X)
    blen = X === nothing ? boundary_length(prob, x) : boundary_length(prob, X)
    cpen = X === nothing ? connectivity_penalty_value(prob, x) :
        connectivity_penalty_value(prob, X)
    obj = cost + prob.boundary_penalty * blen + prob.connectivity_penalty * cpen
    return _build_solution_from_selection(
        prob, copy(x), X === nothing ? nothing : copy(X),
        obj, 0.0, :evaluated, 0.0, :evaluated, nothing
    )
end

function simulate(prob::ConservationProblem; rng::AbstractRNG = Random.default_rng())
    return simulate(apply_action(prob, no_intervention); rng)
end

# outcome: extract finite real ecological outcomes as a NamedTuple.
function outcome(sol::ConservationSolution)
    prob = sol.problem
    M = n_features(prob)
    has_t = prob.targets !== nothing
    n_met = has_t ? Float64(count(sol.targets_met)) : Float64(M)
    frac_met = n_met / M
    weighted_rep = dot(prob.feature_weights, sol.feature_representation)
    weighted_sf = 0.0
    mean_sf = 0.0
    max_sf = 0.0
    if has_t
        T = resolve_targets(prob)
        for j in 1:M
            tj = T[j]
            sf_rel = tj > 0.0 ? max(0.0, tj - sol.feature_representation[j]) / tj : 0.0
            weighted_sf += prob.feature_weights[j] * sf_rel
            mean_sf += sf_rel
            sf_rel > max_sf && (max_sf = sf_rel)
        end
        mean_sf /= M
    end
    return (;
        cost = sol.cost, boundary_length = sol.boundary_length,
        connectivity_penalty = sol.connectivity_penalty,
        n_selected = sum(sol.selected), targets_met = n_met,
        fraction_targets_met = frac_met, weighted_representation = weighted_rep,
        weighted_shortfall = weighted_sf, mean_shortfall = mean_sf, max_shortfall = max_sf,
    )
end

# parameter_draws & draw_weights: expose scenario ensembles to DecisionAnalysis.SampleBelief.
function parameter_draws(prob::ConservationProblem)
    if prob.scenarios === nothing
        return (; scenario = Symbol[:nominal])
    end
    return (; scenario = copy(prob.scenario_names))
end

function draw_weights(prob::ConservationProblem)
    if prob.scenarios === nothing
        return Float64[1.0]
    end
    return copy(prob.scenario_weights)
end
