# ConservationPlanning.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://ecorecipes.github.io/ConservationPlanning.jl/dev/)
[![Build Status](https://github.com/ecorecipes/ConservationPlanning.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/ConservationPlanning.jl/actions/workflows/CI.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Systematic conservation planning and spatial reserve design in Julia 1.13: solver-agnostic
[JuMP](https://jump.dev) mixed-integer linear programming, pure-Julia heuristics,
probabilistic species-persistence coverage, multi-zone allocation, asymmetric river-network
connectivity, climate-uncertainty CVaR and robust portfolios, irreplaceability,
conception-pluralistic reserve auditing (Newman & Peres-Neto 2026), and Catlab-free
open-region composition.

`ConservationPlanning.jl` depends on `JuMP` (to state programmes; **no solver is a hard
dependency**), `EcologicalInterfaces`, `Tables`, and Julia standard libraries. It is
strictly Catlab-free (ADR 0009) and integrates optionally with `BiodiversityMetrics`,
`Graphs`, `DecisionAnalysis`, and `ResilienceCore` via weak-dependency extensions.

## Features

- **Problem & spatial data model**: immutable `ConservationProblem` with planning-unit
  costs, lock-in/lock-out status, sparse feature representation, `RelativeTarget`,
  `AbsoluteTarget`, `ProbabilisticCoverageTarget`, symmetric Marxan/`prioritizr` boundary
  matrices (`grid_boundary_matrix`), asymmetric directed connectivity matrices
  (`river_connectivity_matrix`), multi-zone `ZoneSpec`, and scenario ensembles.
- **Exact solver-agnostic JuMP MILP / LP formulations** (`build_program`, `solve_plan`):
  - `MinSetObjective` with both `:simple` pairwise and `:knapsack` compact Beyer et al.
    (2016) exact boundary linearisations (single-zone and multi-zone).
  - `MaxCoverageObjective` (`:capped`, `:features`, `:uncapped`), `MinShortfallObjective`,
    `MinLargestShortfallObjective` (Rawlsian minimax equity), and `MaxUtilityObjective`.
  - Exact log-linearized probabilistic persistence coverage (Haight, ReVelle & Snyder 2000; probabilistic coverage context: Polasky et al. 2000; Camm et
    al. 2002): `1 - ∏_i (1 - p_{ij})^{x_i} ≥ T_j`.
  - Asymmetric upstream-to-downstream river connectivity (Hermoso et al. 2011).
  - Rockafellar–Uryasev linear `CVaRPortfolioObjective` and `RobustMinShortfallObjective`
    across climate/SDM scenario ensembles.
- **Pure-Julia solver-free heuristics**:
  - Marxan-style Simulated Annealing (`solve_simulated_annealing`) with `O(deg(i))` delta
    updates, geometric cooling, iterative improvement, and multi-restart summed selection
    frequency.
  - Moilanen (2007) Core-Area Zonation (`zonation_ranking`, `zonation_plan`) with `:caz`
    and `:abf` rules, cost weighting, boundary-edge weighting, and top-`k%` performance
    curves.
  - Margules, Nicholls & Pressey (1988) greedy complementarity (`solve_greedy`).
- **Irreplaceability, trade-offs & open-region composition**:
  - Analytical Ferrier et al. (2000) irreplaceability (`ferrier_irreplaceability`) and
    exact Cabeza & Moilanen (2006) MILP replacement cost
    (`replacement_cost_irreplaceability`).
  - Budget (`pareto_frontier_budget`) and BLM (`pareto_frontier_blm`) Pareto frontiers.
  - Catlab-free `OpenConservationRegion`, associative `glue_regions` with exact
    boundary-length additivity, and tropical `convolve_pareto_frontiers`.
- **Conception-pluralistic systematic reserve design** (Newman & Peres-Neto 2026):
  - `conception_reserve_audit`, `ConceptionReserveAudit`, and `conception_unit_table`
    solve and audit rival biodiversity conceptions over shared planning units, partitioning
    sites into consensus, contested, and excluded sets alongside pairwise Jaccard overlap
    and asymmetric cross-conception achievement and shortfall matrices.
- **Ecosystem integration**:
  - Implements `EcologicalInterfaces` (`with_parameters`, `apply_action`, `simulate`,
    `outcome`, `parameter_draws`, `draw_weights`) for `DecisionAnalysis.outcomes`.
  - `BiodiversityMetrics` extension: `biodiversity_planning_suite` constructs ready-to-solve
    budget-constrained `ConservationProblem`s across `:richness_q0`, `:shannon_q1`,
    `:simpson_q2`, `:dark_inclusive` (Beals/hypergeometric dark diversity),
    `:functional_fdis`, and exact branch-length `:phylogenetic_pd` (Faith's PD).
  - `Graphs` extension: `boundary_matrix_from_graph`, `upstream_connectivity_matrix`,
    `connected_reserve_components`, `shortest_corridor_weights`.
  - `DecisionAnalysis` extension: `portfolio_decision_problem` (CVaR, credal sets,
    `GammaMaximin`, `SmoothAmbiguity`, `StochasticDominance`, EVPI) and
    `parcel_survey_voi` (`survey_or_act` and `select_under_budget`).
  - `ResilienceCore` extension: `derivation_events`, `derivation_ledger`, and
    `coarsening_bound` / `optimality_coarsening_bound`.

## Vignettes

Three executed Quarto vignettes in [`vignettes/`](vignettes/), rendered to Markdown, HTML,
and PDF and synced to `docs/src/tutorials/`:

1. [Exact MILP versus Marxan-style Simulated Annealing (Beyer et al. 2016)](vignettes/01_ecology_beyer2016_milp_vs_marxan/01_ecology_beyer2016_milp_vs_marxan.md)
2. [Wetland Complementarity, Probabilistic SDM Coverage, and Core-Area Zonation](vignettes/02_ecology_wetlands_probabilistic_zonation/02_ecology_wetlands_probabilistic_zonation.md)
3. [Multi-Zone Spatial Planning, Directed River Connectivity, Climate-Uncertainty Portfolios, and Survey Value of Information](vignettes/03_multizone_connectivity_uncertainty/03_multizone_connectivity_uncertainty.md)

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/ecorecipes/ConservationPlanning.jl")
```

## Licence

MIT.
