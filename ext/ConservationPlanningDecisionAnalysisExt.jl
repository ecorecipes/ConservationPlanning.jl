module ConservationPlanningDecisionAnalysisExt

using ConservationPlanning: ConservationPlanning, AbsoluteTarget, ConservationProblem,
                            ConservationSolution, PlanSpecificationError,
                            ProbabilisticCoverageTarget, RelativeTarget, ReservePlanAction,
                            apply_action, feature_representation, n_features, n_scenarios,
                            n_units, resolve_targets, simulate, with_parameters,
                            with_targets
using DecisionAnalysis: DecisionAnalysis
using LinearAlgebra: dot

function _normalise_plan_pairs(plans)
    if plans isa NamedTuple
        return Pair{Symbol,ConservationSolution}[Symbol(k) => v for (k, v) in pairs(plans)]
    elseif plans isa AbstractVector{ConservationSolution}
        return Pair{Symbol,ConservationSolution}[Symbol(:plan_, i) => s
                                                 for (i, s) in enumerate(plans)]
    else
        out = Pair{Symbol,ConservationSolution}[]
        for item in plans
            item isa Pair ||
                throw(ArgumentError("plans must be a vector of `name => ConservationSolution` pairs, a NamedTuple, or a Vector{ConservationSolution}"))
            push!(out, Symbol(first(item)) => last(item))
        end
        return out
    end
end

function _scenario_shortfall_loss(prob::ConservationProblem, sc_mat::Matrix{Float64},
                                  x::Vector{Float64}, relative::Bool)
    A_sc, L_sc = ConservationPlanning._effective_linear_system(prob, sc_mat)
    rep = Vector{Float64}(transpose(A_sc) * x)
    M = n_features(prob)
    loss = 0.0
    for j in 1:M
        lj = L_sc[j]
        lj <= 0.0 && continue
        sf = max(0.0, lj - rep[j])
        w = relative ? prob.feature_weights[j] / lj : prob.feature_weights[j]
        loss += w * sf
    end
    return loss
end

function ConservationPlanning.portfolio_decision_problem(prob::ConservationProblem, plans;
                                                         utility::Union{Symbol,Function}=:neg_shortfall,
                                                         relative::Bool=true,
                                                         belief=nothing,
                                                         baseline::Union{Nothing,Symbol,
                                                                         AbstractString}=nothing)
    prob.scenarios !== nothing ||
        throw(PlanSpecificationError("portfolio_decision_problem requires prob.scenarios; attach them with `with_scenarios`"))
    prob.zones === nothing ||
        throw(PlanSpecificationError("portfolio_decision_problem supports single-zone problems only"))
    plan_pairs = _normalise_plan_pairs(plans)
    isempty(plan_pairs) &&
        throw(PlanSpecificationError("portfolio_decision_problem requires at least one candidate plan"))

    action_names = Symbol[first(p) for p in plan_pairs]
    allunique(action_names) ||
        throw(PlanSpecificationError("candidate plan names must be distinct: $action_names"))

    S = n_scenarios(prob)
    A = length(plan_pairs)
    Q = Matrix{Float64}(undef, A, S)

    # Fix baseline targets once so RelativeTarget does not shrink under climate loss.
    fixed_targets = if prob.targets isa RelativeTarget
        AbsoluteTarget(resolve_targets(prob))
    else
        prob.targets
    end

    for s in 1:S
        p_s = with_parameters(prob, s)
        if fixed_targets !== nothing
            p_s = with_targets(p_s, fixed_targets)
        end
        sc_mat = prob.scenarios[s]
        for a in 1:A
            sol_a = last(plan_pairs[a])
            if utility === :neg_shortfall
                prob.targets === nothing &&
                    throw(PlanSpecificationError("utility = :neg_shortfall requires targets on prob"))
                Q[a, s] = -_scenario_shortfall_loss(prob, sc_mat, sol_a.selected, relative)
            elseif utility === :weighted_representation
                rep = feature_representation(p_s, sol_a.selected)
                Q[a, s] = dot(prob.feature_weights, rep)
            elseif utility === :targets_met
                prob.targets === nothing &&
                    throw(PlanSpecificationError("utility = :targets_met requires targets on prob"))
                sim_sol = simulate(apply_action(p_s,
                                                ReservePlanAction(action_names[a], sol_a)))
                Q[a, s] = Float64(count(sim_sol.targets_met))
            elseif utility isa Function
                sim_sol = simulate(apply_action(p_s,
                                                ReservePlanAction(action_names[a], sol_a)))
                Q[a, s] = Float64(utility(sim_sol))
            else
                throw(ArgumentError("utility must be :neg_shortfall, :weighted_representation, " *
                                    ":targets_met, or a callable f(sol) -> Real, got :$utility"))
            end
        end
    end

    pt = DecisionAnalysis.PayoffTable(action_names, prob.scenario_names, Q)
    bel = belief === nothing ?
          DecisionAnalysis.FiniteBelief(prob.scenario_names, prob.scenario_weights) : belief
    base_sym = baseline === nothing ? nothing : Symbol(baseline)
    return DecisionAnalysis.DecisionProblem(pt, bel; baseline=base_sym)
end

function _broadcast_unit_vec(val, N::Int, name::AbstractString)
    if val isa Real
        return fill(Float64(val), N)
    end
    length(val) == N ||
        throw(ArgumentError("$name has length $(length(val)), expected $N"))
    return Float64.(val)
end

function ConservationPlanning.parcel_survey_voi(prob::ConservationProblem;
                                                feature::Integer=1,
                                                survey_costs,
                                                detection_probs,
                                                false_positive_probs=0.0,
                                                budget::Union{Nothing,Real}=nothing,
                                                option::Symbol=:chosen,
                                                method::Symbol=:exact,
                                                feature_values=nothing)
    prob.zones === nothing ||
        throw(PlanSpecificationError("parcel_survey_voi supports single-zone problems only"))
    M = n_features(prob)
    (1 <= feature <= M) ||
        throw(ArgumentError("feature index $feature out of range 1:$M"))
    N = n_units(prob)
    sc_vec = _broadcast_unit_vec(survey_costs, N, "survey_costs")
    dp_vec = _broadcast_unit_vec(detection_probs, N, "detection_probs")
    fp_vec = _broadcast_unit_vec(false_positive_probs, N, "false_positive_probs")
    fv_vec = feature_values === nothing ? ones(Float64, N) :
             _broadcast_unit_vec(feature_values, N, "feature_values")

    avail = Int[i for i in 1:N if prob.status[i] === :available]
    isempty(avail) &&
        throw(PlanSpecificationError("parcel_survey_voi requires at least one :available planning unit"))

    R = Matrix{Float64}(prob.representation)
    results = Vector{Any}(undef, length(avail))
    choices = Vector{Symbol}(undef, length(avail))

    for (idx, i) in enumerate(avail)
        p_i = R[i, Int(feature)]
        (isfinite(p_i) && 0.0 <= p_i <= 1.0) ||
            throw(PlanSpecificationError("occurrence probability representation[$i, $feature] = $p_i must lie in [0, 1]"))
        c_i = prob.costs[i]
        c_i > 0.0 ||
            throw(PlanSpecificationError("available unit $(prob.unit_names[i]) must have positive cost for survey_or_act, got $c_i"))
        d_i = dp_vec[i]
        fp_i = fp_vec[i]
        (0.0 <= d_i <= 1.0 && 0.0 <= fp_i <= 1.0) ||
            throw(ArgumentError("detection_probs and false_positive_probs must lie in [0, 1]"))
        pt = DecisionAnalysis.PayoffTable([:none, :protect], [:absent, :present],
                                          [0.0 0.0; 0.0 fv_vec[i]])
        dp = DecisionAnalysis.DecisionProblem(pt, [1.0 - p_i, p_i]; baseline=:none)
        exp = DecisionAnalysis.Experiment([1.0 - fp_i 1.0 - d_i; fp_i d_i];
                                          signals=[:not_found, :found])
        u = DecisionAnalysis.survey_or_act(dp, exp; action_costs=[0.0, c_i],
                                           survey_cost=sc_vec[i])
        results[idx] = u
        choices[idx] = u.choice
    end

    avail_names = Symbol[prob.unit_names[i] for i in avail]
    survey_first = Symbol[avail_names[k]
                          for k in eachindex(avail) if choices[k] === :survey]
    act_now = Symbol[avail_names[k] for k in eachindex(avail) if choices[k] === :act_now]

    selection = nothing
    never_survey = nothing
    always_survey = nothing
    if budget !== nothing
        selection = DecisionAnalysis.select_under_budget(results, Float64(budget);
                                                         option, method)
        never_survey = DecisionAnalysis.select_under_budget(results, Float64(budget);
                                                            option=:act_now, method)
        always_survey = DecisionAnalysis.select_under_budget(results, Float64(budget);
                                                             option=:survey, method)
    end

    return (; unit_names=avail_names, available_units=avail, unit_results=results,
            choices, survey_first_units=survey_first, act_now_units=act_now,
            selection, never_survey, always_survey)
end

end # module ConservationPlanningDecisionAnalysisExt
