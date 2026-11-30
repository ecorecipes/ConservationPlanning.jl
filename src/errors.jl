# Typed exceptions of ConservationPlanning.jl (ADR 0013).
# Library code never calls bare `error(...)`: domain errors raise a concrete subtype of
# `ConservationPlanningError`, and invalid keyword/scalar arguments raise `ArgumentError`.

"""
    ConservationPlanningError <: Exception

Abstract supertype of every exception defined by `ConservationPlanning`:
[`InfeasiblePlanError`](@ref), [`PlanSpecificationError`](@ref), and
[`MissingConservationExtensionError`](@ref). Invalid arguments and keyword values raise
`ArgumentError`.
"""
abstract type ConservationPlanningError <: Exception end

"""
    InfeasiblePlanError(status::Symbol, msg::String)

Thrown when a conservation optimisation programme cannot be solved to a feasible solution
(for example, when representation targets cannot be met given locked-out planning units
or a budget constraint). `status` records the solver termination status symbol (such as
`:infeasible` or `:infeasible_or_unbounded`) and `msg` describes the failure.
"""
struct InfeasiblePlanError <: ConservationPlanningError
    status::Symbol
    msg::String
end

function Base.showerror(io::IO, e::InfeasiblePlanError)
    return print(io, "InfeasiblePlanError (:", e.status, "): ", e.msg)
end

"""
    PlanSpecificationError(msg::String)

Thrown when a [`ConservationProblem`](@ref), [`ZoneSpec`](@ref), target, objective, or
[`OpenConservationRegion`](@ref) is structurally invalid or incompatible with the requested
operation (for example, solving a [`MinSetObjective`](@ref) without targets, solving a
[`CVaRPortfolioObjective`](@ref) without scenarios, or gluing regions with mismatched
features).
"""
struct PlanSpecificationError <: ConservationPlanningError
    msg::String
end

function Base.showerror(io::IO, e::PlanSpecificationError)
    return print(io, "PlanSpecificationError: ", e.msg)
end

"""
    MissingConservationExtensionError(method::Symbol, package::Symbol)

Thrown when an extension method is called before the weak-dependency package that provides
it has been loaded (for example, [`upstream_connectivity_matrix`](@ref) before
`using Graphs`, [`portfolio_decision_problem`](@ref) before `using DecisionAnalysis`, or
[`optimality_coarsening_bound`](@ref) before `using ResilienceCore`).
"""
struct MissingConservationExtensionError <: ConservationPlanningError
    method::Symbol
    package::Symbol
end

function Base.showerror(io::IO, e::MissingConservationExtensionError)
    return print(io, "MissingConservationExtensionError: ", e.method, " requires package ",
                 e.package, "; load it with `using ", e.package, "` first")
end
