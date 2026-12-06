# Human-readable `Base.show` methods for ConservationPlanning.jl types.

function Base.show(io::IO, z::ZoneSpec)
    N, M, Z = size(z.contributions)
    return print(
        io, "ZoneSpec(", Z, " zones [", join(z.zone_names, ", "), "], ", N,
        " units × ", M, " features)"
    )
end

function Base.show(io::IO, prob::ConservationProblem)
    print(
        io, "ConservationProblem(", n_units(prob), " units × ", n_features(prob),
        " features"
    )
    prob.zones === nothing || print(io, ", ", n_zones(prob), " zones")
    prob.scenarios === nothing || print(io, ", ", n_scenarios(prob), " scenarios")
    prob.targets === nothing || print(io, ", ", nameof(typeof(prob.targets)))
    prob.objective === nothing || print(io, ", ", nameof(typeof(prob.objective)))
    prob.boundary_penalty > 0.0 && print(io, ", BLM=", prob.boundary_penalty)
    prob.connectivity_penalty > 0.0 && print(io, ", conn=", prob.connectivity_penalty)
    return print(io, ")")
end

function Base.show(io::IO, prog::ConservationProgram)
    return print(
        io, "ConservationProgram(", nameof(typeof(prog.objective)), ", ",
        prog.decision_type, ", boundary=:", prog.boundary_formulation, ", ",
        JuMP.num_variables(prog.model), " vars)"
    )
end

function Base.show(io::IO, sol::ConservationSolution)
    s = plan_summary(sol)
    print(
        io, "ConservationSolution(:", s.method, ", status=:", s.status, ", selected=",
        s.n_selected, "/", s.n_units, ", cost=", round(s.cost; digits = 3),
        ", boundary=", round(s.boundary_length; digits = 3),
        ", obj=", round(s.objective_value; digits = 4)
    )
    if !isempty(sol.targets_met)
        print(io, ", targets=", s.targets_met, "/", s.n_features)
    end
    return print(io, ")")
end

function Base.show(io::IO, r::SimulatedAnnealingResult)
    return print(
        io, "SimulatedAnnealingResult(restarts=", r.restarts, ", iterations=",
        r.iterations, ", best_obj=", round(r.best.objective_value; digits = 4),
        ", targets_met=", count(r.best.targets_met), "/",
        length(r.best.targets_met), ")"
    )
end

function Base.show(io::IO, z::ZonationResult)
    return print(
        io, "ZonationResult(rule=:", z.rule, ", ", length(z.unit_names),
        " units × ", length(z.feature_names), " features)"
    )
end

function Base.show(io::IO, r::FerrierResult)
    n_ess = count(>=(1.0 - 1.0e-12), r.scores)
    return print(
        io, "FerrierResult(", length(r.unit_names), " units, ", n_ess,
        " essential, max=", round(maximum(r.scores); digits = 3), ")"
    )
end

function Base.show(io::IO, r::ReplacementCostResult)
    n_ess = count(r.essential)
    finite_rc = filter(isfinite, r.replacement_cost)
    max_fin = isempty(finite_rc) ? 0.0 : maximum(finite_rc)
    return print(
        io, "ReplacementCostResult(", length(r.unit_names), " units, ", n_ess,
        " essential, max_finite_rc=", round(max_fin; digits = 3), ")"
    )
end

function Base.show(io::IO, f::BudgetFrontier)
    return print(
        io, "BudgetFrontier(", length(f.costs), " points, sense=:",
        f.objective_sense, ")"
    )
end

function Base.show(io::IO, f::BLMFrontier)
    return print(
        io, "BLMFrontier(", length(f.blm_values), " BLM levels, ",
        count(f.is_pareto), " Pareto-efficient)"
    )
end

function Base.show(io::IO, r::OpenConservationRegion)
    pnames = sort!(collect(keys(r.ports)))
    return print(
        io, "OpenConservationRegion(:", r.name, ", ", n_units(r.problem),
        " units, ports=[", join(pnames, ", "), "])"
    )
end

function Base.show(io::IO, t::FeatureSummaryTable)
    return print(
        io, "FeatureSummaryTable(", length(t.feature), " features, ",
        count(t.met), "/", length(t.met), " targets met)"
    )
end

function Base.show(io::IO, dprob::DynamicConservationProblem)
    return print(
        io, "DynamicConservationProblem(", n_units(dprob), " units × ",
        n_features(dprob), " features, ", dprob.n_periods, " periods, δ=",
        dprob.discount_factor, ", ", length(dprob.prerequisites), " prerequisites, ",
        dprob.irreversible ? "irreversible" : "reversible", ")"
    )
end

function Base.show(io::IO, dprog::DynamicConservationProgram)
    return print(
        io, "DynamicConservationProgram(", nameof(typeof(dprog.objective)), ", ",
        dprog.problem.n_periods, " periods, ", dprog.decision_type, ", eval=:",
        dprog.evaluation_mode, ", ", JuMP.num_variables(dprog.model), " vars)"
    )
end

function Base.show(io::IO, sol::DynamicConservationSolution)
    T = sol.problem.n_periods
    final_sel = count(>=(0.5), view(sol.cumulative_selected, :, T))
    print(
        io, "DynamicConservationSolution(:", sol.method, ", status=:", sol.status,
        ", ", T, " periods, final_active=", final_sel, "/", n_units(sol.problem),
        ", total_cost=", round(sol.total_cost; digits = 3),
        ", obj=", round(sol.objective_value; digits = 4)
    )
    if !isempty(sol.final_targets_met)
        print(
            io, ", final_targets=", count(sol.final_targets_met), "/",
            length(sol.final_targets_met)
        )
    end
    return print(io, ")")
end

function Base.show(io::IO, audit::ConceptionReserveAudit)
    K = length(audit.conception_names)
    N = length(audit.unit_names)
    mean_j = if K > 1
        acc = 0.0
        for i in 1:K, j in (i + 1):K
            acc += audit.pairwise_jaccard[i, j]
        end
        acc / Float64(K * (K - 1) ÷ 2)
    else
        1.0
    end
    max_sf = isempty(audit.cross_conception_shortfall) ? 0.0 :
        maximum(audit.cross_conception_shortfall)
    return print(
        io, "ConceptionReserveAudit(", K, " conceptions [",
        join(audit.conception_names, ", "), "], ", N, " units: ",
        length(audit.consensus_units), " consensus, ",
        length(audit.contested_units), " contested, ",
        length(audit.never_selected_units), " excluded; mean_jaccard=",
        round(mean_j; digits = 3), ", max_shortfall=",
        round(max_sf; digits = 3), ")"
    )
end
