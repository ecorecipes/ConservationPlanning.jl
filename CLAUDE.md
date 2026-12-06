# ConservationPlanning.jl

Systematic conservation planning and spatial reserve design in Julia 1.13: exact
solver-agnostic `JuMP` mixed-integer linear programmes, pure-Julia heuristics (Marxan-style
simulated annealing, Core-Area Zonation, greedy complementarity), exact log-linearized
probabilistic persistence targets, multi-zone allocation, asymmetric river-network
connectivity, scenario-ensemble CVaR and robust portfolios, irreplaceability, and
Catlab-free open-region compositional algebra.

## Place in the ecosystem

`ConservationPlanning.jl` is the Catlab-free spatial-conservation-planning core of the
`ecorecipes` ecosystem.

- Hard dependencies: `EcologicalInterfaces` (via `[sources]` GitHub URL), `JuMP` (to state
  programmes; never a solver), `Tables`, and Julia standard libraries (`LinearAlgebra`,
  `Logging`, `Random`, `SparseArrays`, `Statistics`).
- No solver is a hard dependency: `HiGHS` lives only in `[extras]` and
  `vignettes/Project.toml`. Users may pass any JuMP-compatible optimiser to `solve_plan`, or
  run `solve_simulated_annealing`, `zonation_ranking`, `solve_greedy`, and
  `ferrier_irreplaceability` with zero external solver.
- Weak-dependency extensions (`ext/`):
  - `BiodiversityMetrics` → `ConservationPlanningBiodiversityMetricsExt`
    (`biodiversity_planning_suite`).
  - `Graphs` → `ConservationPlanningGraphsExt` (`boundary_matrix_from_graph`,
    `upstream_connectivity_matrix`, `connected_reserve_components`,
    `shortest_corridor_weights`).
  - `DecisionAnalysis` → `ConservationPlanningDecisionAnalysisExt`
    (`portfolio_decision_problem`, `parcel_survey_voi`).
  - `ResilienceCore` → `ConservationPlanningResilienceCoreExt` (`derivation_events`,
    `derivation_ledger`, `coarsening_bound`, `optimality_coarsening_bound`).
- A planned `CategoricalConservationPlanning.jl` companion lifts `OpenConservationRegion`,
  `glue_regions`, and `convolve_pareto_frontiers` into structured cospans and
  `CategoricalDecisionAnalysis.ParetoFrontValue` (`docs/src/categorical.md`).

## Invariants that must not be broken

- **Strictly Catlab-free (ADR 0009)**: zero `Catlab`, `GATlab`, or `ACSets` in `[deps]`,
  `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`. Never define or export `:compose`,
  `:otimes`, `:id`, `:mcopy`, `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, or
  `:regrets` (enforced by `test/test_docstrings.jl` and `test/test_algebraic_laws.jl`).
- **Keep every `[sources]` entry a GitHub URL** (except `{path = ".."}` in `docs/` and
  `vignettes/` for the package itself).
- **Immutability**: `ConservationProblem`, `ZoneSpec`, `ConservationSolution`, and
  `OpenConservationRegion` are immutable and copy caller arrays on construction.
- **Boundary-matrix convention (Marxan / `prioritizr`)**: `B` is symmetric `N × N`;
  diagonal `B[i, i]` is the external perimeter of planning unit `i` and off-diagonal
  `B[i, k]` (`i ≠ k`) is the shared border length. Total perimeter of unit `i` is
  `p_i = ∑_k B[i, k]`, and `B(x) = ∑_i p_i x_i - 2 ∑_{i < k} B[i, k] x_i x_k`.
- **Boundary-gluing additivity and associativity**: `glue_regions` subtracts internalised
  border lengths from diagonals so total perimeters remain invariant and
  `B_glued(x₁ ∪ x₂) = B₁(x₁) + B₂(x₂) - 2 ∑ b_{ik} x_{1,i} x_{2,k}` holds identically.
- **Exact Beyer et al. (2016) linearisation equivalence**: `:simple` (pairwise) and
  `:knapsack` (vertex-aggregated) formulations must yield identical optimal values on
  binary MILPs (single-zone and multi-zone).
- **Exact log-linearized probabilistic coverage**: `ProbabilisticCoverageTarget` must
  enforce `1 - ∏_i (1 - p_{ij})^{x_i} ≥ T_j` exactly on binary `x`, including `p_{ij} = 1`.
- **No `Core.Box` closures**: no method in `ConservationPlanning` may box a captured
  variable (enforced by `test/test_docstrings.jl`).
- **Deterministic randomness**: all stochastic heuristics use seeded `Random.Xoshiro`.
- **Typed exceptions (ADR 0013)**: domain errors raise concrete subtypes of
  `ConservationPlanningError`; invalid arguments raise `ArgumentError`; never call bare
  `error(...)`.

## Cross-language validation

- `validation/prioritizr_reference.R` (R `prioritizr` 9.0.1 + `highs` 1.15.1.2, `gap = 0`)
  and `validation/scipy_milp_reference.py` (Python `scipy.optimize.milp` 1.13.1) generate
  provenance-stamped fixtures under `test/fixtures/validation/`.
- `test/test_validation.jl` reads only those JSON fixtures, so `Pkg.test()` requires
  neither R nor Python. Never copy GPL R source code into the package; compare numerical
  outputs only (see `validation/README.md`).

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl [--check]
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

`Runic.jl` (`julia --project=@runic -m Runic --inplace .`); `snake_case` functions, `CamelCase` types, leading
underscore for internals; British spelling in prose and American in identifiers; no emojis.
Every exported name owned by `ConservationPlanning` has a docstring (`test/test_docstrings.jl`)
and appears in `docs/src/api/*.md` (strict Documenter build).
