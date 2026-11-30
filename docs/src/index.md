# ConservationPlanning.jl

Systematic conservation planning and spatial reserve design in Julia 1.13: exact
solver-agnostic `JuMP` mixed-integer linear programming, pure-Julia heuristics,
probabilistic species-persistence coverage, multi-zone allocation, asymmetric river-network
connectivity, scenario-uncertainty portfolios, irreplaceability, and Catlab-free open-region
composition.

## Architecture and Design

- **Solver-agnostic `JuMP` core**: [`build_program`](@ref) compiles every conservation
  objective into an ordinary `JuMP.Model` wrapped in [`ConservationProgram`](@ref). No
  solver is a hard dependency: pass any JuMP-compatible optimiser (such as
  `HiGHS.Optimizer`) to [`solve_plan`](@ref), or run pure-Julia heuristics
  ([`solve_simulated_annealing`](@ref), [`zonation_ranking`](@ref), [`solve_greedy`](@ref),
  [`ferrier_irreplaceability`](@ref)) with zero external solver.
- **Strictly Catlab-free (ADR 0009)**: zero dependency on `Catlab`, `GATlab`, or `ACSets`,
  and zero export or definition of reserved categorical or regret identifiers. Open-region
  gluing ([`OpenConservationRegion`](@ref), [`glue_regions`](@ref)) and tropical frontier
  convolution ([`convolve_pareto_frontiers`](@ref)) live cleanly in the core; see the
  [Categorical Blueprint](categorical.md) for the companion
  `CategoricalConservationPlanning.jl` design.
- **Ecosystem weak-dependency extensions**:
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
