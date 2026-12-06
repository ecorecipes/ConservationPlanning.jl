# ConservationPlanning.jl

Systematic conservation planning and spatial reserve design in Julia 1.13: exact
solver-agnostic `JuMP` mixed-integer linear programming, pure-Julia heuristics,
probabilistic species-persistence coverage, multi-zone allocation, asymmetric river-network
connectivity, scenario-uncertainty portfolios, irreplaceability, conception-pluralistic
systematic reserve auditing (Newman & Peres-Neto 2026), and open-region composition.

## Architecture and Design

- **Solver-agnostic `JuMP` core**: [`build_program`](@ref) compiles every conservation
  objective into an ordinary `JuMP.Model` wrapped in [`ConservationProgram`](@ref). No
  solver is a hard dependency: pass any JuMP-compatible optimiser (such as
  `HiGHS.Optimizer`) to [`solve_plan`](@ref), or run pure-Julia heuristics
  ([`solve_simulated_annealing`](@ref), [`zonation_ranking`](@ref), [`solve_greedy`](@ref),
  [`ferrier_irreplaceability`](@ref)) with zero external solver.
- **Conception-pluralistic reserve auditing**: [`conception_reserve_audit`](@ref) solves
  systematic reserve designs across rival biodiversity conceptions over shared planning
  units, returning a [`ConceptionReserveAudit`](@ref) (with [`conception_unit_table`](@ref))
  that partitions planning units into consensus, contested, and excluded sites, computes
  pairwise Jaccard overlap, and exposes asymmetric cross-conception achievement and
  shortfall matrices.
- **Regional composition and trade-off frontiers**: [`OpenConservationRegion`](@ref) and
  [`glue_regions`](@ref) combine neighbouring jurisdictions with exact boundary-length
  additivity, and [`convolve_pareto_frontiers`](@ref) computes exact pruned Minkowski-sum
  combinations of regional budget–utility frontiers.
- **Ecosystem weak-dependency extensions**:
  - `BiodiversityMetrics`: [`biodiversity_planning_suite`](@ref) builds ready-to-solve
    budget-constrained planning problems spanning taxonomic Hill-order weightings
    (`:richness_q0`, `:shannon_q1`, `:simpson_q2`), dark-diversity-inclusive species-pool
    potential (`:dark_inclusive`), functional dispersion (`:functional_fdis`), and exact
    branch-length Faith's Phylogenetic Diversity (`:phylogenetic_pd`).
  - `Graphs`: [`boundary_matrix_from_graph`](@ref), [`upstream_connectivity_matrix`](@ref),
    [`connected_reserve_components`](@ref), [`shortest_corridor_weights`](@ref).
  - `DecisionAnalysis`: [`portfolio_decision_problem`](@ref) (CVaR, credal sets,
    `GammaMaximin`, `SmoothAmbiguity`, `StochasticDominance`, EVPI) and
    [`parcel_survey_voi`](@ref) (`survey_or_act` and `select_under_budget`).
  - `ResilienceCore`: `derivation_events`, `derivation_ledger`, and
    [`optimality_coarsening_bound`](@ref) (`CoarseningBound` certificates for MIP gaps and
    heuristic suboptimality).

## Quick Start (Zero External Solver)

```jldoctest
julia> using ConservationPlanning

julia> B = grid_boundary_matrix(2, 2);

julia> prob = ConservationProblem([10.0, 12.0, 9.0, 11.0],
                                  [1.0 0.2; 0.3 0.9; 0.8 0.3; 0.2 0.8];
                                  feature_names=[:owl, :frog],
                                  targets=RelativeTarget(0.5),
                                  boundary_matrix=B,
                                  boundary_penalty=1.0);

julia> prog = build_program(prob, MinSetObjective());

julia> prog isa ConservationProgram
true

julia> g = solve_greedy(prob);

julia> all(g.targets_met)
true

julia> z = zonation_ranking(prob; rule=:caz);

julia> length(z.removal_order)
4

julia> fer = ferrier_irreplaceability(prob);

julia> all(0.0 .<= fer.scores .<= 1.0)
true
```

To solve `prog` to global MILP optimality, install any JuMP MIP solver (for example `HiGHS`)
and call `solve_plan(prob, MinSetObjective(); optimizer=HiGHS.Optimizer)`.
