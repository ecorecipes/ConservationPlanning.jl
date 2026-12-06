# Cross-language validation against R `prioritizr` and Python `scipy`

Independent numerical cross-validation of `ConservationPlanning.jl` against:

1. **R `prioritizr` 9.0.1** (backed by `highs` 1.15.1.2, `gap = 0`), covering every major
   single-zone objective, boundary penalties, lock-in/lock-out constraints, continuous
   proportion decisions, multi-zone allocation with zone-boundary matrices, asymmetric
   connectivity penalties, replacement-cost importance, and Ferrier irreplaceability.
2. **Python `scipy.optimize.milp` 1.13.1** (HiGHS backend), with completely independent
   formulations written directly from the published mathematical equations (Beyer et al.
   2016; Polasky et al. 2000; Camm et al. 2002; Rockafellar & Uryasev 2000; Hermoso et al.
   2011; Cabeza & Moilanen 2006).

The scripts in this directory write provenance-stamped JSON fixtures into
`test/fixtures/validation/`; `test/test_validation.jl` reads only those JSON fixtures so
`Pkg.test()` stays 100% pure Julia with zero R or Python runtime dependency.

**Licence boundary:** `prioritizr` is licensed under the GPL-3 and `ConservationPlanning.jl`
is licensed under the MIT licence. Nothing is copied or translated from `prioritizr`'s R
source code; only public API numerical outputs are compared through the fixture JSON.

## What is compared

| Quantity | Reference | Script | Fixture |
|:--|:--|:--|:--|
| Min-set (BLM sweep, locks, proportion LP), max-targets-met, max-cover, min-shortfall, min-largest-shortfall, max-utility (with/without BLM), 3-zone multi-zone + zone boundary, asymmetric connectivity, local replacement cost, Ferrier irreplaceability | R `prioritizr` 9.0.1 (`highs` 1.15.1.2, `gap = 0`) | `validation/prioritizr_reference.R` | `test/fixtures/validation/prioritizr_reference.json` |
| Beyer (2016) pairwise & compact BLM min-set, Polasky/Camm log-linearised probabilistic coverage (incl. $p_{ij}=1$), Rockafellar–Uryasev `CVaRPortfolioObjective` & `RobustMinShortfallObjective`, transitive decayed river connectivity, global & local replacement cost | Python `scipy.optimize.milp` 1.13.1 (`numpy` 2.0.2, `mip_rel_gap = 0`) | `validation/scipy_milp_reference.py` | `test/fixtures/validation/scipy_milp_reference.json` |
| Conception-pluralistic systematic reserve design (`ConceptionReserveAudit`, `biodiversity_planning_suite`: 6-conception richness/Shannon/Simpson/Beals dark diversity/FDis/Faith's PD suite + 3-conception `MinSetObjective` audit) | Python `scipy.optimize.milp` 1.18.1 (`numpy` 2.5.5, `mip_rel_gap = 0`) | `validation/parity_conception_planning.py` | `test/fixtures/validation/conception_planning_parity.json` |

## Versions used

- **R**: `R version 4.6.0 (2026-04-24)`, `prioritizr` 9.0.1, `highs` 1.15.1.2, `jsonlite` 2.0.0.
- **Python**: Python 3.9.6, `numpy` 2.0.2, `scipy` 1.13.1 (`validation/requirements.txt`).
- **Julia**: Julia 1.13.4, `ConservationPlanning.jl` 0.1.0, `JuMP` 1.32.1, `HiGHS` 1.27.0.

## How to reproduce

From the package root:

```sh
Rscript validation/prioritizr_reference.R
python3 validation/scipy_milp_reference.py
julia +1.13 --project -e 'using Pkg; Pkg.test()'
```

## Results

### 1. R `prioritizr` 9.0.1 versus `ConservationPlanning.jl`

Shared deterministic $5 \times 5$ ($N = 25$) single-zone grid (seed `20260424`), $4 \times 4$
($N = 16$, $Z = 3$) multi-zone grid, and 12-reach directed river DAG, all solved to
`gap = 0`:

| Benchmark | `ConservationPlanning.jl` | R `prioritizr` 9.0.1 | Abs. difference | Notes |
|:--|--:|--:|--:|:--|
| Min-set, `BLM = 0.0` | 55.760000 | 55.760000 | 0.0 | `:simple` & `:knapsack` identical |
| Min-set, `BLM = 0.5` | 69.410000 | 69.410000 | 4.3e-14 | `edge_factor = 1.0`, `:simple` & `:knapsack` |
| Min-set, `BLM = 2.0` | 102.750000 | 102.750000 | 7.1e-14 | `edge_factor = 1.0`, `:simple` & `:knapsack` |
| Min-set, `BLM = 5.0` | 154.150000 | 154.150000 | 6.3e-13 | `edge_factor = 1.0`, `:simple` & `:knapsack` |
| Min-set locked (`in=[1,13]`, `out=[5,25]`, `BLM = 1.5`) | 101.080000 | 101.080000 | 0.0 | exact lock-in / lock-out match |
| Min-set proportion LP (`BLM = 1.5`) | 84.778821 | 84.778821 | 1.3e-13 | exact Lovász continuous boundary relaxation |
| Max targets met (`budget = 50`, weighted) | 4.700000 | 4.700000 | 0.0 | `add_max_n_targets_met_objective` |
| Max cover (`budget = 18`, binary presence, weighted) | 5.700000 | 5.700000 | 0.0 | `add_max_cover_objective` |
| Min shortfall (`budget = 40`, weighted) | 0.651984 | 0.651984 | < 1e-12 | `add_min_shortfall_objective` |
| Min largest shortfall (`budget = 40`, unweighted) | 0.262522 | 0.262522 | < 1e-12 | `add_min_largest_shortfall_objective` |
| Max utility (`budget = 40`, weighted) | 104.075000 | 104.075000 | 0.0 | `add_max_wtd_sum_objective` |
| Max utility + BLM (`budget = 65`, `BLM = 0.5`, weighted) | 133.015000 | 133.015000 | 2.8e-14 | `add_max_wtd_sum_objective` + boundary |
| Local replacement cost (`target = 0.55`, 11 selected units) | `[7.14, ..., Inf, ..., 3.57]` | `[7.14, ..., Inf, ..., 3.57]` | 8.9e-15 | `mode = :local` vs `eval_replacement_importance(rescale=FALSE)` |
| Multi-zone $4 \times 4$ (3 zones, `BLM = 1.0`, $Z_{z_1 z_2}$) | 78.170000 | 78.170000 | 4.0e-12 | `:simple` & `:knapsack` identical; boundary = `15.6` |
| Asymmetric river connectivity (12 reaches, $\lambda_c = 5$) | 32.630000 | 32.630000 | 0.0 | with $W_{\text{prioritizr}} = W_{\text{CP}}^\top$ |
| Ferrier irreplaceability (unit 7 essential) | `1.0` (Pearson $r = 0.850$) | `1.0` on `f4` (`total = 1.096`) | — | exact essentiality agreement; see Convention 5 |

### 2. Python `scipy.optimize.milp` 1.13.1 versus `ConservationPlanning.jl`

Seeded independent problems (`seed = 20261129`), all solved to `mip_rel_gap = 0.0`:

| Benchmark | `ConservationPlanning.jl` | Python `scipy.optimize.milp` | Abs. difference |
|:--|--:|--:|--:|
| Beyer (2016) min-set, `BLM = 0.0` | 77.540000 | 77.540000 | 1.9e-12 |
| Beyer (2016) min-set, `BLM = 0.5` | 90.540000 | 90.540000 | 3.0e-13 |
| Beyer (2016) min-set, `BLM = 2.0` | 125.410000 | 125.410000 | 5.3e-13 |
| Beyer (2016) min-set, `BLM = 5.0` | 174.070000 | 174.070000 | 2.3e-13 |
| Polasky/Camm probabilistic coverage (incl. $p_{3,4}=1.0$) | 33.360000 | 33.360000 | 0.0 (pers. diff 0.0) |
| `CVaRPortfolioObjective` ($\alpha=0.2, \lambda=0.0$) | 0.537506301181 | 0.537506301181 | 0.0 |
| `CVaRPortfolioObjective` ($\alpha=0.2, \lambda=0.5$) | 0.753342530061 | 0.753342530061 | 1.4e-15 |
| `CVaRPortfolioObjective` ($\alpha=0.2, \lambda=1.0$) | 0.896148057611 | 0.896148057611 | 7.8e-16 |
| `CVaRPortfolioObjective` ($\alpha=0.05, \lambda=1.0$) | 0.896148057611 | 0.896148057611 | 1.4e-15 |
| `RobustMinShortfallObjective` (worst-case scenario) | 0.896148057611 | 0.896148057611 | 3.2e-15 |
| Transitive decayed river connectivity ($\lambda_c = 0.0$) | 29.030000 | 29.030000 | 0.0 |
| Transitive decayed river connectivity ($\lambda_c = 2.0$) | 39.227760 | 39.227760 | 7.1e-15 |
| Transitive decayed river connectivity ($\lambda_c = 6.0$) | 52.070000 | 52.070000 | 0.0 |
| Replacement cost (`mode = :global`, 12 units, 1 essential) | exact + `Inf` | exact + `Inf` | 0.0 |
| Replacement cost (`mode = :local`, 12 units, 1 essential) | exact + `Inf` | exact + `Inf` | 0.0 |

## Convention differences and findings

1. **Boundary matrix diagonal and `edge_factor`**: `prioritizr`'s `boundary_matrix` stores
   each unit's **total perimeter** $p_i$ on the diagonal (inferring external edges as
   $B^{\text{prioritizr}}_{ii} - \sum_{k \ne i} B_{ik}$) and defaults `edge_factor = 0.5`
   (halving external perimeter). `ConservationPlanning.jl` follows Marxan's `bound.dat`
   self-edge format where diagonal $B_{ii}$ is **external perimeter** (so $p_i = \sum_k B_{ik}$
   and `glue_regions` obeys exact boundary additivity with `edge_factor = 1.0`). Passing
   $B_{\text{prioritizr}} = B_{\text{CP}} + \mathrm{Diag}(\sum_{k \ne i} B_{\text{CP}}[i,k])$
   and `edge_factor = 1.0` makes both formulations agree to `1e-12` (binary, continuous LP
   relaxation, and multi-zone).
2. **Replacement-cost irreplaceability (`mode = :global` vs `mode = :local`) — API
   enhancement added**: Cross-validation revealed that `prioritizr::eval_replacement_importance(..., rescale = FALSE)`
   computes **local marginal replacement cost** (locking out unit $i$ *and* locking in all
   other selected units $S \setminus \{i\}$), whereas Cabeza & Moilanen (2006) allow the
   full reserve network to reconfigure (**global replacement cost**). `ConservationPlanning.jl`
   now supports both via `replacement_cost_irreplaceability(...; mode = :global)` (default)
   and `mode = :local`, matching Python `scipy` on both modes to `0.0` and R `prioritizr`
   on `:local` to `8.9e-15`.
3. **Asymmetric connectivity matrix orientation**: `prioritizr::add_asym_connectivity_penalties`
   penalises $\sum W_{ik} x_i (1 - x_k)$ (row selected without column), whereas
   `ConservationPlanning.jl` stores standard graph adjacency $W_{ud}$ (upstream $u \to$
   downstream $d$) and penalises $\sum W_{ud} x_d (1 - x_u)$ (downstream selected without
   upstream). Transposing $W$ maps one to the other identically (`diff = 0.0`).
4. **Feature weights in `add_min_largest_shortfall_objective`**: R `prioritizr` 9.0.1
   ignores feature weights in `add_min_largest_shortfall_objective` (unweighted minimax
   relative shortfall), whereas `ConservationPlanning.jl`'s `MinLargestShortfallObjective`
   supports arbitrary positive `feature_weights` and matches `prioritizr` to `1e-15` when
   weights are uniform (`ones(M)`).
5. **Ferrier irreplaceability**: `prioritizr::eval_ferrier_importance(prob, sol)`
   conditions on the fixed portfolio size $k = \sum x_i$ of a supplied solution over all
   $N$ planning units and sums per-feature scores (`total = ∑_j I_{ij}`, which can exceed
   `1.0`). `ConservationPlanning.ferrier_irreplaceability(prob)` is solution-free (using
   $k_j = \mathrm{clamp}(T_j / \mu_j, 1, n_j)$ over positive-occurrence units) and
   combines features by Ferrier et al. (2000)'s probability union $1 - \prod_j (1 - I_{ij})
   \in [0, 1]$. Both flag essential units identically (`1.0`) and exhibit strong positive
   correlation ($r = 0.850$) across selected sites.
6. **Solver optimality gap**: `prioritizr::add_highs_solver()` defaults to `gap = 0.1`
   (10%); the validation script explicitly sets `gap = 0` for exact comparison.
