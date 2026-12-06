# Tables.jl row interfaces for solutions, summaries, rankings, irreplaceability, and
# Pareto frontiers.

Tables.istable(::Type{ConservationSolution}) = true
Tables.rowaccess(::Type{ConservationSolution}) = true
function Tables.rows(sol::ConservationSolution)
    prob = sol.problem
    N = n_units(prob)
    if sol.zone_allocation === nothing
        return [
            (;
                unit = prob.unit_names[i], cost = prob.costs[i], status = prob.status[i],
                selected = sol.selected[i],
            ) for i in 1:N
        ]
    end
    znames = prob.zones.zone_names
    Z = length(znames)
    X = sol.zone_allocation
    return map(1:N) do i
        best_z = argmax(@view X[i, :])
        z_sym = X[i, best_z] > 0.5 ? znames[best_z] : :unassigned
        c_i = sum(prob.zones.costs[i, z] * X[i, z] for z in 1:Z)
        return (;
            unit = prob.unit_names[i], cost = c_i, status = prob.status[i],
            selected = sol.selected[i], zone = z_sym,
        )
    end
end

Tables.istable(::Type{FeatureSummaryTable}) = true
Tables.rowaccess(::Type{FeatureSummaryTable}) = true
function Tables.rows(t::FeatureSummaryTable)
    return [
        (;
            feature = t.feature[j], target = t.target[j], represented = t.represented[j],
            total_available = t.total_available[j], fraction_total = t.fraction_total[j],
            shortfall = t.shortfall[j], met = t.met[j], weight = t.weight[j],
        )
            for j in eachindex(t.feature)
    ]
end

Tables.istable(::Type{ZonationResult}) = true
Tables.rowaccess(::Type{ZonationResult}) = true
function Tables.rows(z::ZonationResult)
    return [
        (; unit = z.unit_names[i], rank = z.rank[i], priority = z.priority[i])
            for i in eachindex(z.unit_names)
    ]
end

Tables.istable(::Type{FerrierResult}) = true
Tables.rowaccess(::Type{FerrierResult}) = true
function Tables.rows(r::FerrierResult)
    return [
        (; unit = r.unit_names[i], irreplaceability = r.scores[i])
            for i in eachindex(r.unit_names)
    ]
end

Tables.istable(::Type{ReplacementCostResult}) = true
Tables.rowaccess(::Type{ReplacementCostResult}) = true
function Tables.rows(r::ReplacementCostResult)
    return [
        (;
            unit = r.unit_names[i], replacement_cost = r.replacement_cost[i],
            relative_increase = r.relative_increase[i], essential = r.essential[i],
        )
            for i in eachindex(r.unit_names)
    ]
end

Tables.istable(::Type{BudgetFrontier}) = true
Tables.rowaccess(::Type{BudgetFrontier}) = true
function Tables.rows(f::BudgetFrontier)
    return [
        (;
            budget = f.budgets[i], cost = f.costs[i], value = f.values[i],
            mean_representation = f.mean_representation[i],
        )
            for i in eachindex(f.costs)
    ]
end

Tables.istable(::Type{BLMFrontier}) = true
Tables.rowaccess(::Type{BLMFrontier}) = true
function Tables.rows(f::BLMFrontier)
    return [
        (;
            blm = f.blm_values[i], cost = f.costs[i],
            boundary_length = f.boundary_lengths[i], is_pareto = f.is_pareto[i],
        )
            for i in eachindex(f.blm_values)
    ]
end

Tables.istable(::Type{ConceptionReserveAudit}) = true
Tables.rowaccess(::Type{ConceptionReserveAudit}) = true
function Tables.rows(audit::ConceptionReserveAudit)
    return conception_unit_table(audit)
end
