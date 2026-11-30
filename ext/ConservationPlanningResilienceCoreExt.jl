module ConservationPlanningResilienceCoreExt

using ConservationPlanning: ConservationPlanning, ConservationSolution,
                            OpenConservationRegion, n_features, n_scenarios, n_units,
                            n_zones, plan_summary
using ResilienceCore: ResilienceCore, CoarseningBound, DerivationEvent, ModelLedger

function ResilienceCore.derivation_events(sol::ConservationSolution;
                                          name::Symbol=:conservation_plan,
                                          note::AbstractString="")
    s = plan_summary(sol)
    prob = sol.problem
    obj_sym = sol.objective === nothing ? :unspecified : nameof(typeof(sol.objective))
    tier = (sol.method === :milp || sol.method === :lp) &&
           (sol.status === :optimal || sol.status === :locally_solved) ?
           :checked_runtime : :heuristic
    eb = if isfinite(sol.mip_gap) && sol.mip_gap >= 0.0
        sol.mip_gap * max(1.0, abs(sol.objective_value))
    else
        nothing
    end
    witness = Dict{Symbol,Any}(:method => sol.method,
                               :status => sol.status,
                               :objective => obj_sym,
                               :n_units => n_units(prob),
                               :n_features => n_features(prob),
                               :n_zones => n_zones(prob),
                               :n_scenarios => n_scenarios(prob),
                               :n_selected => s.n_selected,
                               :cost => sol.cost,
                               :boundary_length => sol.boundary_length,
                               :connectivity_penalty => sol.connectivity_penalty,
                               :objective_value => sol.objective_value,
                               :all_targets_met => s.all_targets_met,
                               :mip_gap => isfinite(sol.mip_gap) ? sol.mip_gap : nothing)
    summary_note = isempty(note) ?
                   "conservation plan via :$(sol.method) ($obj_sym, status=:$(sol.status), " *
                   "selected=$(s.n_selected)/$(s.n_units), cost=$(round(sol.cost; digits=4)))" :
                   String(note)
    ev = DerivationEvent(:derive, name;
                         inputs=Symbol[obj_sym],
                         witness=witness,
                         verification=tier,
                         error_bound=eb,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(sol::ConservationSolution;
                                          name::Symbol=:conservation_plan,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(sol; name, note)
    prob = sol.problem
    meta = Dict{Symbol,Any}(:source => :conservation_solution,
                            :method => sol.method,
                            :n_units => n_units(prob),
                            :n_features => n_features(prob),
                            :n_zones => n_zones(prob),
                            :boundary_penalty => prob.boundary_penalty,
                            :connectivity_penalty => prob.connectivity_penalty)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(reg::OpenConservationRegion;
                                          note::AbstractString="")
    prob = reg.problem
    pnames = sort!(collect(keys(reg.ports)))
    witness = Dict{Symbol,Any}(:n_units => n_units(prob),
                               :n_features => n_features(prob),
                               :ports => pnames,
                               :port_sizes => Dict{Symbol,Int}(p => length(reg.ports[p])
                                                               for p in pnames),
                               :has_boundary => prob.boundary_matrix !== nothing)
    summary_note = isempty(note) ?
                   "open conservation region :$(reg.name) ($(n_units(prob)) units, " *
                   "ports=$(pnames))" : String(note)
    ev = DerivationEvent(:derive, reg.name;
                         inputs=Symbol[],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=0.0,
                         note=summary_note)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(reg::OpenConservationRegion;
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(reg; note)
    meta = Dict{Symbol,Any}(:source => :open_conservation_region,
                            :n_units => n_units(reg.problem),
                            :n_features => n_features(reg.problem))
    return ModelLedger(reg.name, evs, meta)
end

function ResilienceCore.coarsening_bound(sol::ConservationSolution;
                                         fine_model::Symbol=:exact_milp,
                                         coarse_model::Symbol=:mip_solution,
                                         metric::Symbol=:l1,
                                         note::AbstractString="")
    gap = isfinite(sol.mip_gap) ? max(0.0, sol.mip_gap) :
          throw(ArgumentError("solution has non-finite mip_gap ($(sol.mip_gap)); pass a reference exact solution to bound a heuristic"))
    abs_gap = gap * max(1.0, abs(sol.objective_value))
    witness = Dict{Symbol,Any}(:method => sol.method,
                               :status => sol.status,
                               :objective_value => sol.objective_value,
                               :relative_mip_gap => gap,
                               :absolute_mip_gap => abs_gap)
    summary_note = isempty(note) ?
                   "MIP optimality gap certificate (relative_gap=$(round(gap; sigdigits=4)), " *
                   "absolute_gap=$(round(abs_gap; sigdigits=4)))" : String(note)
    return CoarseningBound(fine_model, coarse_model, abs_gap, metric, :mip_gap, witness,
                           summary_note)
end

function ResilienceCore.coarsening_bound(exact_sol::ConservationSolution,
                                         approx_sol::ConservationSolution;
                                         fine_model::Symbol=:exact_milp,
                                         coarse_model::Symbol=:heuristic_plan,
                                         metric::Symbol=:l1,
                                         note::AbstractString="")
    diff = abs(approx_sol.objective_value - exact_sol.objective_value)
    rel_gap = abs(exact_sol.objective_value) > 0.0 ?
              diff / abs(exact_sol.objective_value) : diff
    exact_mip = isfinite(exact_sol.mip_gap) ?
                max(0.0, exact_sol.mip_gap) * max(1.0, abs(exact_sol.objective_value)) : 0.0
    bound = diff + exact_mip
    witness = Dict{Symbol,Any}(:exact_method => exact_sol.method,
                               :approx_method => approx_sol.method,
                               :exact_objective => exact_sol.objective_value,
                               :approx_objective => approx_sol.objective_value,
                               :objective_gap => diff,
                               :relative_gap => rel_gap,
                               :exact_cost => exact_sol.cost,
                               :approx_cost => approx_sol.cost,
                               :exact_boundary => exact_sol.boundary_length,
                               :approx_boundary => approx_sol.boundary_length,
                               :approx_all_targets_met => all(approx_sol.targets_met))
    summary_note = isempty(note) ?
                   "exact-vs-approximate conservation plan gap ($(exact_sol.method) -> " *
                   "$(approx_sol.method), abs_gap=$(round(bound; digits=4)), " *
                   "rel_gap=$(round(100 * rel_gap; digits=2))%)" : String(note)
    return CoarseningBound(fine_model, coarse_model, bound, metric, :suboptimality,
                           witness, summary_note)
end

function ConservationPlanning.optimality_coarsening_bound(sol::ConservationSolution;
                                                          kwargs...)
    return ResilienceCore.coarsening_bound(sol; kwargs...)
end

function ConservationPlanning.optimality_coarsening_bound(exact_sol::ConservationSolution,
                                                          approx_sol::ConservationSolution;
                                                          kwargs...)
    return ResilienceCore.coarsening_bound(exact_sol, approx_sol; kwargs...)
end

end # module ConservationPlanningResilienceCoreExt
