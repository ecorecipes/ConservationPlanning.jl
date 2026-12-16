"""
    ConservationPlanning

Systematic conservation planning and spatial reserve design in Julia: exact solver-agnostic
JuMP mixed-integer linear programming (Beyer et al. 2016; Hanson et al. 2025 `prioritizr`),
pure-Julia heuristics (Marxan-style simulated annealing, Moilanen 2007 Core-Area Zonation,
and Margules–Nicholls–Pressey 1988 greedy complementarity), exact log-linearized
probabilistic persistence targets (Haight, ReVelle & Snyder 2000; Polasky et al. 2000; Camm et al. 2002), multi-zone
allocation (Watts et al. 2009), asymmetric directed river-network connectivity (Hermoso et
al. 2011), CVaR and minimax scenario-ensemble portfolios, irreplaceability analysis
(Ferrier et al. 2000; Cabeza & Moilanen 2006), conception-pluralistic systematic reserve
auditing (Newman & Peres-Neto 2026), and open-region spatial composition.

`JuMP` is used to build solver-agnostic [`ConservationProgram`](@ref) models, while no
solver is a hard dependency: pass any JuMP-compatible optimiser (such as `HiGHS.Optimizer`)
to [`solve_plan`](@ref), or run [`solve_simulated_annealing`](@ref),
[`zonation_ranking`](@ref), [`solve_greedy`](@ref), and [`ferrier_irreplaceability`](@ref)
with zero external solver.

Optional weak-dependency extensions provide graph-theoretic connectivity (`Graphs`),
scenario-uncertainty decision analysis and pre-acquisition survey value of information
(`DecisionAnalysis`), provenance ledgers with optimality-gap coarsening bounds
(`ResilienceCore`), and contested-biodiversity conception planning suites
(`BiodiversityMetrics`).
"""
module ConservationPlanning

import EcologicalInterfaces: with_parameters, apply_action, simulate, outcome,
    parameter_draws, draw_weights, AbstractEcologicalAction,
    NoIntervention, no_intervention
using JuMP: JuMP
using LinearAlgebra: I, Symmetric, cholesky, dot, mul!
using Logging: @warn
using Random: Random, AbstractRNG, Xoshiro, randexp, randn, randn!
using SparseArrays: SparseMatrixCSC, blockdiag, dropzeros!, findnz, nonzeros, nzrange,
    rowvals, sparse, spzeros
using Statistics: mean
using Tables: Tables

# Exceptions
export ConservationPlanningError, InfeasiblePlanError, PlanSpecificationError,
    MissingConservationExtensionError

# Problem specification, targets, zones, and spatial matrix helpers
export AbstractTarget, RelativeTarget, AbsoluteTarget, ProbabilisticCoverageTarget,
    ZoneSpec, SignedConnectivityPenalty, ConservationProblem, n_units, n_features, n_zones,
    n_scenarios, feature_totals, resolve_targets, grid_boundary_matrix,
    river_connectivity_matrix, lock_in, lock_out, with_targets, with_boundary_penalty,
    with_connectivity_penalty, with_scenarios, with_zones, boundary_length,
    connectivity_penalty_value, signed_connectivity_components, feature_representation,
    persistence_probability

# Objectives, solver-agnostic JuMP programmes, and solutions
export AbstractConservationObjective, MinSetObjective, MaxCoverageObjective,
    MinShortfallObjective, MinLargestShortfallObjective, MaxUtilityObjective,
    CVaRPortfolioObjective, RobustMinShortfallObjective,
    ConservationProgram, ConservationSolution, build_program, solve_plan,
    calibrate_blm

# Correlated systemic-tail-shock scenario generators
export gaussian_copula_scenarios, student_t_copula_scenarios,
    clayton_tail_scenarios, precedent_shock_scenarios

# Multi-period dynamic reserve and staged-intervention scheduling
export DynamicConservationProblem, DynamicConservationProgram,
    DynamicConservationSolution, n_periods,
    build_dynamic_program, solve_dynamic_plan

# Solver-free pure-Julia heuristics
export SimulatedAnnealingResult, solve_simulated_annealing,
    ZonationResult, zonation_ranking, zonation_plan, solve_greedy

# Evaluation, irreplaceability, frontiers, and open-region composition
export FerrierResult, ferrier_irreplaceability,
    ReplacementCostResult, replacement_cost_irreplaceability,
    BudgetFrontier, pareto_frontier_budget, BLMFrontier, pareto_frontier_blm,
    OpenConservationRegion, glue_regions, convolve_pareto_frontiers,
    JurisdictionalGameResult, jurisdictional_region_game,
    FeatureSummaryTable, feature_summary, plan_summary

# Conception-pluralistic systematic reserve auditing (Newman & Peres-Neto 2026)
export ConceptionReserveAudit, conception_reserve_audit, conception_unit_table

# EcologicalInterfaces adapter types & re-exported verbs
export ReservePlanAction, PlannedConservationProblem,
    with_parameters, apply_action, simulate, outcome, parameter_draws, draw_weights,
    AbstractEcologicalAction, NoIntervention, no_intervention

# Weak-dependency extension entry points
export boundary_matrix_from_graph, upstream_connectivity_matrix,
    connected_reserve_components, shortest_corridor_weights,
    portfolio_decision_problem, parcel_survey_voi, optimality_coarsening_bound,
    biodiversity_planning_suite

include("errors.jl")
include("objectives.jl")
include("problem.jl")
include("programs.jl")
include("scenarios.jl")
include("dynamic_planning.jl")
include("heuristics.jl")
include("evaluation.jl")
include("conception_planning.jl")
include("interfaces.jl")
include("extensions.jl")
include("tables.jl")
include("show.jl")

end # module ConservationPlanning
