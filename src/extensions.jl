# Stubs for weak-dependency extensions (`ext/ConservationPlanningGraphsExt.jl`,
# `ext/ConservationPlanningDecisionAnalysisExt.jl`,
# `ext/ConservationPlanningResilienceCoreExt.jl`, and
# `ext/ConservationPlanningBiodiversityMetricsExt.jl`). Each throws
# `MissingConservationExtensionError` until its trigger package is loaded.

"""
    boundary_matrix_from_graph(g; edge_weights = nothing,
                               external_boundary = nothing) -> SparseMatrixCSC{Float64,Int}

Construct a symmetric `N × N` boundary matrix from a `Graphs.AbstractGraph` `g`.

Requires `Graphs` (`using Graphs`). Off-diagonal entries equal the edge weights (`1.0`
by default) and diagonal entries hold optional external perimeters (`0.0` by default, or
a scalar or length-`N` vector).
"""
function boundary_matrix_from_graph(args...; kwargs...)
    return throw(MissingConservationExtensionError(:boundary_matrix_from_graph, :Graphs))
end

"""
    upstream_connectivity_matrix(dag; edge_weights = nothing,
                                 transitive::Bool = true,
                                 decay::Real = 1.0) -> SparseMatrixCSC{Float64,Int}

Construct an asymmetric `N × N` upstream-to-downstream connectivity matrix `W` from a
directed acyclic river-network graph `dag` (`Graphs.AbstractGraph`), where `W[u, d] > 0`
whenever reach `u` flows upstream into reach `d` (Hermoso et al. 2011).

Requires `Graphs` (`using Graphs`). When `transitive = true` (default), includes all
upstream ancestors with hop-attenuated weights `decay^(hops - 1)`.
"""
function upstream_connectivity_matrix(args...; kwargs...)
    return throw(MissingConservationExtensionError(:upstream_connectivity_matrix, :Graphs))
end

"""
    connected_reserve_components(g, plan) -> NamedTuple

Compute connected-component diagnostics for the subgraph of `g` (`Graphs.AbstractGraph`)
induced by the selected planning units in `plan` (a [`ConservationSolution`](@ref) or
boolean/numeric selection mask).

Requires `Graphs` (`using Graphs`). Returns `(; n_components, components,
component_sizes, largest_component_fraction, isolated_units)`.
"""
function connected_reserve_components(args...; kwargs...)
    return throw(MissingConservationExtensionError(:connected_reserve_components, :Graphs))
end

"""
    shortest_corridor_weights(g; edge_weights = nothing,
                              decay::Real = 0.5,
                              max_distance = nothing) -> SparseMatrixCSC{Float64,Int}

Compute all-pairs shortest-path corridor / dispersal connectivity weights
`W[i, k] = exp(-decay * d(i, k))` for distinct vertices with shortest-path distance
`0 < d(i, k) ≤ max_distance` on graph `g` (`Graphs.AbstractGraph`).

Requires `Graphs` (`using Graphs`).
"""
function shortest_corridor_weights(args...; kwargs...)
    return throw(MissingConservationExtensionError(:shortest_corridor_weights, :Graphs))
end

"""
    portfolio_decision_problem(prob::ConservationProblem, plans;
                               utility = :neg_shortfall,
                               belief = nothing,
                               baseline = nothing)

Evaluate a collection of candidate reserve plans (`Vector{Pair{Symbol,ConservationSolution}}`
or `Vector{ConservationSolution}`) across the climate / SDM scenario ensemble in `prob`
and return a `DecisionAnalysis.DecisionProblem` ready for `CVaR`, `CredalSet`,
`GammaMaximin`, `SmoothAmbiguity`, `StochasticDominance`, `evpi`, and `robust_evpi`.

Requires `DecisionAnalysis` (`using DecisionAnalysis`). Built-in `utility` symbols are
`:neg_shortfall` (default, negative weighted relative shortfall),
`:weighted_representation`, `:targets_met`, or any callable `f(sol) -> Real`.
"""
function portfolio_decision_problem(args...; kwargs...)
    return throw(
        MissingConservationExtensionError(
            :portfolio_decision_problem,
            :DecisionAnalysis
        )
    )
end

"""
    parcel_survey_voi(prob::ConservationProblem;
                      feature::Integer = 1,
                      survey_costs,
                      detection_probs,
                      false_positive_probs = 0.0,
                      budget = nothing,
                      option::Symbol = :chosen,
                      method::Symbol = :exact,
                      feature_values = nothing) -> NamedTuple

Value-of-information analysis for pre-acquisition biodiversity surveys across candidate
planning units in `prob` (Raymond et al. 2020), linking directly to
`DecisionAnalysis.survey_or_act` and `DecisionAnalysis.select_under_budget`.

Requires `DecisionAnalysis` (`using DecisionAnalysis`). Interprets
`prob.representation[:, feature]` as parcel species-occurrence probabilities
`p_i ∈ [0, 1]` and `prob.costs[i]` as parcel acquisition costs `c_i > 0`.
"""
function parcel_survey_voi(args...; kwargs...)
    return throw(MissingConservationExtensionError(:parcel_survey_voi, :DecisionAnalysis))
end

"""
    optimality_coarsening_bound(sol::ConservationSolution; kwargs...)
    optimality_coarsening_bound(exact_sol::ConservationSolution,
                                approx_sol::ConservationSolution; kwargs...)

Construct a `ResilienceCore.CoarseningBound` certifying either the MIP optimality gap of
`sol` or the exact objective suboptimality gap between an exact MILP solution `exact_sol`
and a heuristic or spatially coarsened solution `approx_sol`.

Requires `ResilienceCore` (`using ResilienceCore`). Equivalent to calling
`ResilienceCore.coarsening_bound` directly on [`ConservationSolution`](@ref).
"""
function optimality_coarsening_bound(args...; kwargs...)
    return throw(
        MissingConservationExtensionError(
            :optimality_coarsening_bound,
            :ResilienceCore
        )
    )
end

"""
    biodiversity_planning_suite(comm::AbstractMatrix{<:Real},
                                costs::AbstractVector{<:Real};
                                budget::Real,
                                traits = nothing,
                                tree = nothing,
                                dark_method::Symbol = :beals,
                                include_dark::Bool = true,
                                q_orders = [0.0, 1.0, 2.0],
                                unit_names = nothing,
                                species_names = nothing) -> Vector{Pair{Symbol,ConservationProblem}}

Construct a ready-to-solve suite of budget-constrained [`ConservationProblem`](@ref)s over
the same `N` planning units, `costs`, and `budget` spanning contested biodiversity
conceptions (Newman & Peres-Neto 2026, *Ecological Monographs*).

Requires `BiodiversityMetrics` (`using BiodiversityMetrics`). Each returned problem has its
budget-constrained [`MaxCoverageObjective`](@ref) attached, so the returned vector feeds
directly into [`conception_reserve_audit`](@ref)`(suite; optimizer = HiGHS.Optimizer)`.

# Conceptions generated
- Taxonomic / species-weighting conceptions over `q_orders`:
  - `:richness_q0` (`q = 0.0`): presence/absence species features with
    [`AbsoluteTarget`](@ref)`(1.0)` and capped coverage, maximising exact regional species
    richness protected by the reserve network.
  - `:shannon_q1` (`q = 1.0`): per-site Shannon contribution weights ``c(p) = -p \\ln p``
    via `BiodiversityMetrics.species_contributions`.
  - `:simpson_q2` (`q = 2.0`): per-site dominance-weighted features ``c(p) = p^2`` via
    `BiodiversityMetrics.species_contributions`.
  - Any additional Hill order `q` in `q_orders`: per-site Hill-kernel species contributions
    (`:hill_q...`).
- `:dark_inclusive` (when `include_dark = true`): augments observed occupancy with
  locally absent site-pool probabilities from
  `BiodiversityMetrics.dark_diversity(comm; method = dark_method).dark_prob` under capped
  `AbsoluteTarget(1.0)` complementarity coverage, capturing restoration / species-pool
  potential.
- `:functional_fdis` (when `traits !== nothing`): per-site Functional Dispersion
  (`BiodiversityMetrics.functional_diversity(comm, traits).fdis`) weighted across species
  by relative abundance.
- `:phylogenetic_pd` (when `tree !== nothing`): exact branch-length representation features
  derived from `BiodiversityMetrics.PhyloTree` with `feature_weights` equal to branch
  lengths and capped `AbsoluteTarget(1.0)` coverage, maximising exact reserve-network
  Faith's Phylogenetic Diversity (`BiodiversityMetrics.faith_pd`).
"""
function biodiversity_planning_suite(args...; kwargs...)
    return throw(
        MissingConservationExtensionError(
            :biodiversity_planning_suite,
            :BiodiversityMetrics
        )
    )
end
