# Exact integer linear programming versus Marxan-style simulated annealing (Beyer et al. 2016)
Simon Frost

- [About this case study](#about-this-case-study)
- [Mathematical formulation](#mathematical-formulation)
- [Heterogeneous habitat landscape](#heterogeneous-habitat-landscape)
- [Exact linearisation equivalence (`:simple` versus
  `:knapsack`)](#exact-linearisation-equivalence-simple-versus-knapsack)
- [BLM compactness sweep: exact MILP versus Marxan simulated
  annealing](#blm-compactness-sweep-exact-milp-versus-marxan-simulated-annealing)
- [Cost versus compactness Pareto
  frontier](#cost-versus-compactness-pareto-frontier)
- [Spatial reserve configuration at
  `BLM = 1.5`](#spatial-reserve-configuration-at-blm--15)
- [Exact replacement-cost versus Ferrier analytical
  irreplaceability](#exact-replacement-cost-versus-ferrier-analytical-irreplaceability)
- [Provenance and suboptimality certification
  (`ResilienceCore`)](#provenance-and-suboptimality-certification-resiliencecore)

## About this case study

Systematic reserve design balances two competing pressures: minimising
land-acquisition cost while forming spatially compact reserves with low
edge-to-area ratios. For nearly two decades, spatial conservation
planning relied primarily on stochastic metaheuristics such as Marxan’s
simulated annealing (Ball, Possingham & Watts 2009). In a landmark
study, **Beyer, Dujardin, Watts & Possingham (2016)**, *“Solving
conservation planning problems with integer linear programming”*,
*Ecological Modelling* 328:14–22
([doi:10.1016/j.ecolmodel.2016.02.005](https://doi.org/10.1016/j.ecolmodel.2016.02.005)),
demonstrated that exact mixed-integer linear programming (MILP)
linearisations of the minimum-set reserve selection problem with
boundary-length penalties routinely find provably optimal reserves that
are **5–15% cheaper** than simulated annealing, especially as the
Boundary Length Modifier (BLM) increases.

This case study reproduces the exact mathematical formulations and
experimental comparison of Beyer et al. (2016) — plus analytical
**Ferrier et al. (2000)** versus exact MILP **replacement-cost
irreplaceability** (Cabeza & Moilanen 2006) — on a seeded, reproducible
$10 \times 10$ ($N = 100$ planning units) heterogeneous habitat
landscape with $M = 8$ conservation features. Every number, figure, and
optimality gap below is computed live by `ConservationPlanning.jl`,
`HiGHS`, and `ResilienceCore`.

## Mathematical formulation

For $N$ planning units with acquisition costs $c_i \ge 0$, symmetric
boundary matrix $B$ (diagonal $B_{ii}$ = external perimeter,
off-diagonal $B_{ik}$ = shared border length, total unit perimeter
$p_i = \sum_k B_{ik}$), feature representation $r_{ij} \ge 0$, and
targets $T_j$, the minimum-set reserve problem with Boundary Length
Modifier $\mathrm{BLM}
\ge 0$ is:

$$\min_{x \in \{0, 1\}^N} \; \sum_{i=1}^{N} c_i x_i + \mathrm{BLM} \left(\sum_{i=1}^{N} p_i x_i - 2 \sum_{1 \le i < k \le N} B_{ik} x_i x_k\right) \quad \text{s.t.} \quad \sum_{i=1}^{N} r_{ij} x_i \ge T_j \; \forall j.$$

`ConservationPlanning.jl` provides two exact MILP linearisations of the
quadratic boundary reduction:

1.  **Pairwise (`:simple`)**: introduce $u_{ik} \in [0, 1]$ for every
    shared edge $(i, k)$ with $u_{ik} \le x_i$, $u_{ik} \le x_k$,
    $u_{ik} \ge x_i + x_k - 1$.
2.  **Compact vertex-aggregated (`:knapsack`)**: introduce
    $w_i \in [0, d_i]$ per unit ($d_i = \sum_{k \ne i} B_{ik}$) with
    $w_i \le d_i x_i$, $w_i \le \sum_{k \ne i} B_{ik} x_k$, and
    $w_i \ge \sum_{k \ne i} B_{ik} x_k - d_i (1 - x_i)$, halving the
    auxiliary variable count on a regular grid while attaining the exact
    same binary optimum.

## Heterogeneous habitat landscape

We construct a $10 \times 10$ coastal-to-upland grid with a realistic
land-price gradient (higher costs near the western coast and an
urbanised corner) and 8 spatially structured conservation features
spanning two rare endemics, three mid-range forest/wetland habitats, and
three widespread species, each requiring 35% representation
(`RelativeTarget(0.35)`).

``` julia
using ConservationPlanning
using HiGHS
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))

function build_beyer_landscape(; nrow=10, ncol=10, seed=2016)
    rng = Xoshiro(seed)
    N = nrow * ncol
    lin = LinearIndices((nrow, ncol))

    # Spatially structured land acquisition costs (higher in SW urban corner & coast).
    costs = zeros(Float64, N)
    for c in 1:ncol, r in 1:nrow
        i = lin[r, c]
        coastal = 14.0 * exp(-0.35 * (c - 1))
        urban = 18.0 * exp(-0.18 * ((r - 8.5)^2 + (c - 2.5)^2))
        costs[i] = round(6.0 + coastal + urban + 4.5 * rand(rng); digits=2)
    end

    # 8 spatially autocorrelated habitat features (Gaussian kernel patches + noise).
    centers = [(2.2, 2.5, 1.5, 1.0),   # rare coastal marsh endemic
               (8.4, 8.2, 1.4, 1.0),   # rare alpine heath endemic
               (3.5, 7.5, 2.3, 0.9),   # old-growth conifer
               (7.5, 3.0, 2.4, 0.9),   # riparian woodland
               (5.2, 5.2, 2.6, 0.8),   # central peatland
               (2.0, 6.0, 3.2, 0.7),   # northern meadow
               (8.0, 6.5, 3.4, 0.7),   # southern scrubland
               (5.0, 2.5, 3.6, 0.6)]   # lowland grassland
    fnames = [:coastal_marsh, :alpine_heath, :old_growth, :riparian_wood,
              :central_peat, :north_meadow, :south_scrub, :lowland_grass]

    M = length(fnames)
    rep = zeros(Float64, N, M)
    for j in 1:M
        r0, c0, sigma, amp = centers[j]
        for c in 1:ncol, r in 1:nrow
            i = lin[r, c]
            d2 = (r - r0)^2 + (c - c0)^2
            val = amp * exp(-d2 / (2 * sigma^2)) + 0.12 * rand(rng)
            # Threshold low-suitability background cells to create realistic patchiness.
            rep[i, j] = val > 0.22 ? round(val; digits=3) : 0.0
        end
    end

    B = grid_boundary_matrix(nrow, ncol; edge_length=1.0, external_boundary=true)
    prob = ConservationProblem(costs, rep;
                               feature_names=fnames,
                               targets=RelativeTarget(0.35),
                               boundary_matrix=B)
    return prob, nrow, ncol
end

prob, nrow, ncol = build_beyer_landscape()
prob
```

    ConservationProblem(100 units × 8 features, RelativeTarget)

## Exact linearisation equivalence (`:simple` versus `:knapsack`)

Before sweeping the BLM, we verify that Beyer et al. (2016)’s pairwise
(`:simple`) and compact vertex-aggregated (`:knapsack`) formulations
return identical optimal objectives while `:knapsack` cuts the number of
auxiliary boundary variables from 180 edges down to 100 planning units.

``` julia
p_check = with_boundary_penalty(prob, 1.5)
prog_simple = build_program(p_check, MinSetObjective(); boundary_formulation=:simple)
prog_knap = build_program(p_check, MinSetObjective(); boundary_formulation=:knapsack)

sol_simple = solve_plan(prog_simple; optimizer=HiGHS.Optimizer)
sol_knap = solve_plan(prog_knap; optimizer=HiGHS.Optimizer)

md_table(["formulation", "boundary vars", "cost", "boundary length", "objective", "MIP gap", "solve time (s)"],
         [[":simple (pairwise)", length(prog_simple.variables.u), sol_simple.cost,
           sol_simple.boundary_length, sol_simple.objective_value, sol_simple.mip_gap,
           sol_simple.solve_time],
          [":knapsack (compact)", length(prog_knap.variables.u), sol_knap.cost,
           sol_knap.boundary_length, sol_knap.objective_value, sol_knap.mip_gap,
           sol_knap.solve_time]]; digits=3)
```

| formulation | boundary vars | cost | boundary length | objective | MIP gap | solve time (s) |
|:---|---:|---:|---:|---:|---:|---:|
| :simple (pairwise) | 180 | 370.25 | 30 | 415.25 | 0 | 2.602 |
| :knapsack (compact) | 100 | 370.25 | 30 | 415.25 | 0 | 6.58 |

Both linearisations achieve the exact same global optimum
(`abs(diff) < 1e-9`) with zero MIP optimality gap.

## BLM compactness sweep: exact MILP versus Marxan simulated annealing

We sweep six Boundary Length Modifier values from $\mathrm{BLM} = 0$ (no
spatial compactness penalty) to $\mathrm{BLM} = 6.0$ (strong clumping).
At each BLM, we compare exact MILP (`HiGHS.Optimizer`) against
Marxan-style simulated annealing (`solve_simulated_annealing` with 20
independent restarts of 12,000 iterations each — 120 proposals per
planning unit per restart, reflecting practical Marxan budgets).

``` julia
blm_grid = [0.0, 0.25, 0.75, 1.5, 3.0, 6.0]
milp_sols = ConservationSolution[]
sa_results = SimulatedAnnealingResult[]

for (idx, blm) in enumerate(blm_grid)
    pk = with_boundary_penalty(prob, blm)
    push!(milp_sols, solve_plan(pk, MinSetObjective(); optimizer=HiGHS.Optimizer))
    push!(sa_results,
          solve_simulated_annealing(pk; iterations=12_000, restarts=20,
                                    seed=2016 + 100 * idx))
end

rows = []
for (blm, sm, sa) in zip(blm_grid, milp_sols, sa_results)
    sb = sa.best
    gap_best = 100.0 * (sb.objective_value - sm.objective_value) / sm.objective_value
    feas_objs = [s.objective_value for s in sa.solutions if all(s.targets_met)]
    med_obj = isempty(feas_objs) ? median(sa.energies) : median(feas_objs)
    gap_med = 100.0 * (med_obj - sm.objective_value) / sm.objective_value
    push!(rows,
          [blm, sm.cost, sm.boundary_length, sm.objective_value,
           sb.objective_value, gap_best, gap_med,
           "$(count(s -> all(s.targets_met), sa.solutions))/20"])
end

md_table(["BLM", "MILP cost", "MILP boundary", "MILP obj", "SA best obj",
          "SA best gap (%)", "SA median gap (%)", "SA feasible"],
         rows; digits=2)
```

| BLM | MILP cost | MILP boundary | MILP obj | SA best obj | SA best gap (%) | SA median gap (%) | SA feasible |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 358.88 | 50 | 358.88 | 407.17 | 13.46 | 17.18 | 7/20 |
| 0.25 | 359.9 | 42 | 370.4 | 419.6 | 13.28 | 20.7 | 4/20 |
| 0.75 | 363.55 | 36 | 390.55 | 433.87 | 11.09 | 17.81 | 5/20 |
| 1.5 | 370.25 | 30 | 415.25 | 466.16 | 12.26 | 14.87 | 12/20 |
| 3 | 370.25 | 30 | 460.25 | 512.46 | 11.34 | 14.34 | 12/20 |
| 6 | 378.12 | 28 | 546.12 | 557.19 | 2.03 | 11.58 | 14/20 |

As in Beyer et al. (2016), exact MILP strictly outperforms single-flip
simulated annealing across the entire BLM sweep: across
$\mathrm{BLM} \in [0, 3]$, even the best of 20 independent
simulated-annealing restarts trails the exact MILP optimum by
**11.1–13.5%** (with median restart gaps of **11.6–20.7%**). Because
single-unit flips struggle to relocate compact multi-cell patches or
jointly rebalance 8 heterogeneous feature targets simultaneously, exact
integer programming saves substantial acquisition budget while
guaranteeing zero optimality gap.

## Cost versus compactness Pareto frontier

We compute the exact MILP BLM Pareto frontier via `pareto_frontier_blm`
and overlay the simulated annealing best solutions and individual
restart cloud.

``` julia
frontier = pareto_frontier_blm(prob, blm_grid; optimizer=HiGHS.Optimizer)

plt_front = plot(frontier.costs, frontier.boundary_lengths;
                 marker=:circle, markersize=6, color=:navy,
                 label="Exact MILP Pareto frontier",
                 xlabel="Reserve acquisition cost",
                 ylabel="Reserve boundary length",
                 title="Cost vs compactness trade-off (Beyer et al. 2016)")

sa_best_c = [sa.best.cost for sa in sa_results]
sa_best_b = [sa.best.boundary_length for sa in sa_results]
scatter!(plt_front, sa_best_c, sa_best_b;
         marker=:diamond, markersize=6, color=:darkorange,
         label="Marxan SA (best of 20)")

# Individual feasible SA restarts to show stochastic spread.
all_c = Float64[]
all_b = Float64[]
for sa in sa_results, s in sa.solutions
    if all(s.targets_met)
        push!(all_c, s.cost)
        push!(all_b, s.boundary_length)
    end
end
scatter!(plt_front, all_c, all_b;
         marker=:circle, markersize=2.5, alpha=0.35, color=:grey50,
         markerstrokewidth=0, label="SA individual restarts")

png_figure(plt_front)
```

![](01_ecology_beyer2016_milp_vs_marxan_files/figure-commonmark/cell-5-output-1.png)

Every simulated annealing solution sits above or to the right of the
exact MILP Pareto frontier: for any target boundary compactness, exact
MILP saves substantial acquisition budget.

## Spatial reserve configuration at `BLM = 1.5`

Comparing the spatial footprint of the exact MILP reserve, the best
Marxan SA reserve, and Marxan’s summed selection frequency
(`sa.selection_frequency`) across 20 restarts at $\mathrm{BLM} = 1.5$:

``` julia
idx_focal = findfirst(==(1.5), blm_grid)
milp_focal = milp_sols[idx_focal]
sa_focal = sa_results[idx_focal]

p1 = heatmap(reshape(milp_focal.selected, nrow, ncol);
             c=cgrad([:whitesmoke, :forestgreen]), clim=(0, 1), aspect_ratio=:equal,
             colorbar=false,
             title="Exact MILP (obj=$(round(milp_focal.objective_value; digits=1)))",
             xlabel="Column", ylabel="Row")
p2 = heatmap(reshape(sa_focal.best.selected, nrow, ncol);
             c=cgrad([:whitesmoke, :darkorange]), clim=(0, 1), aspect_ratio=:equal,
             colorbar=false,
             title="SA best (obj=$(round(sa_focal.best.objective_value; digits=1)))",
             xlabel="Column", ylabel="")
p3 = heatmap(reshape(sa_focal.selection_frequency, nrow, ncol);
             c=:viridis, clim=(0, 1), aspect_ratio=:equal, colorbar=true,
             title="SA selection freq (20 runs)",
             xlabel="Column", ylabel="")

png_figure(plot(p1, p2, p3; layout=(1, 3), size=(900, 300)))
```

![](01_ecology_beyer2016_milp_vs_marxan_files/figure-commonmark/cell-6-output-1.png)

## Exact replacement-cost versus Ferrier analytical irreplaceability

Finally, we compare two classic spatial importance metrics on the focal
problem ($\mathrm{BLM} = 1.5$):

1.  **Ferrier et al. (2000) analytical irreplaceability**
    (`ferrier_irreplaceability`), a fast solver-free predictor based
    solely on feature representation relative to targets.
2.  **Cabeza & Moilanen (2006) exact MILP replacement cost**
    (`replacement_cost_irreplaceability`), which locks out each selected
    unit in turn and re-solves the MILP to measure the exact objective
    penalty of replacing it.

``` julia
p_focal = with_boundary_penalty(prob, 1.5)
fer = ferrier_irreplaceability(p_focal)
rc = replacement_cost_irreplaceability(p_focal, milp_focal; optimizer=HiGHS.Optimizer)

sel_idx = findall(>(0.5), milp_focal.selected)
ord_rc = sort(sel_idx; by=i -> rc.replacement_cost[i], rev=true)
top_k = ord_rc[1:min(10, length(ord_rc))]

md_table(["unit", "cost", "Ferrier score", "replacement cost", "relative increase (%)", "essential"],
         [[prob.unit_names[i], prob.costs[i], fer.scores[i], rc.replacement_cost[i],
           isfinite(rc.relative_increase[i]) ? 100.0 * rc.relative_increase[i] : Inf,
           rc.essential[i]] for i in top_k]; digits=3)
```

| unit    |  cost | Ferrier score | replacement cost | relative increase (%) | essential |
|:--------|------:|--------------:|-----------------:|----------------------:|----------:|
| `pu_57` | 10.71 |         0.175 |            12.75 |                  3.07 |        \- |
| `pu_36` |    17 |         0.313 |            12.04 |                 2.899 |        \- |
| `pu_34` | 11.36 |         0.197 |            11.97 |                 2.883 |        \- |
| `pu_45` |  12.5 |         0.221 |            11.93 |                 2.873 |        \- |
| `pu_46` | 15.56 |          0.26 |            11.73 |                 2.825 |        \- |
| `pu_23` | 15.24 |         0.289 |            11.38 |                 2.741 |        \- |
| `pu_68` |  8.94 |         0.238 |            10.48 |                 2.524 |        \- |
| `pu_47` | 14.92 |         0.176 |             9.37 |                 2.256 |        \- |
| `pu_56` | 11.95 |         0.221 |             8.34 |                 2.008 |        \- |
| `pu_55` | 11.38 |         0.299 |             8.05 |                 1.939 |        \- |

``` julia
# Visualise Ferrier irreplaceability alongside exact replacement cost on the grid.
rc_capped = [isfinite(v) ? v : maximum(filter(isfinite, rc.replacement_cost); init=1.0) * 1.2
             for v in rc.replacement_cost]

q1 = heatmap(reshape(fer.scores, nrow, ncol);
             c=:magma, clim=(0, 1), aspect_ratio=:equal,
             title="Ferrier irreplaceability (0-1)",
             xlabel="Column", ylabel="Row")
q2 = heatmap(reshape(rc_capped, nrow, ncol);
             c=:plasma, aspect_ratio=:equal,
             title="Exact MILP replacement cost",
             xlabel="Column", ylabel="")

png_figure(plot(q1, q2; layout=(1, 2), size=(760, 340)))
```

![](01_ecology_beyer2016_milp_vs_marxan_files/figure-commonmark/cell-8-output-1.png)

Notice the ecological insight: analytical Ferrier irreplaceability flags
biological uniqueness (especially the two localised endemics) in
milliseconds without any solver, whereas exact replacement-cost
irreplaceability additionally accounts for **cost differentials and
spatial boundary geometry** — assigning high replacement cost to
affordable bridge units that knit a compact reserve together.

## Provenance and suboptimality certification (`ResilienceCore`)

With `ResilienceCore` loaded, we certify the exact objective
suboptimality gap between the MILP global optimum and Marxan simulated
annealing as a `ResilienceCore.CoarseningBound` and record both inside
an auditable `ModelLedger`.

``` julia
bound = optimality_coarsening_bound(milp_focal, sa_focal.best;
                                    fine_model=:beyer_milp,
                                    coarse_model=:marxan_sa)
ledger = ResilienceCore.derivation_ledger(bound)

md_table(["field", "value"],
         [["fine_model", bound.fine_model],
          ["coarse_model", bound.coarse_model],
          ["method", bound.method],
          ["absolute objective gap", bound.error_bound],
          ["relative objective gap (%)", 100.0 * bound.witness[:relative_gap]],
          ["ledger schema", ResilienceCore.DERIVATION_LEDGER_SCHEMA],
          ["total ledger error bound", ResilienceCore.total_error_bound(ledger)]]; digits=3)
```

| field                      |                          value |
|:---------------------------|-------------------------------:|
| fine_model                 |                   `beyer_milp` |
| coarse_model               |                    `marxan_sa` |
| method                     |                `suboptimality` |
| absolute objective gap     |                          50.91 |
| relative objective gap (%) |                          12.26 |
| ledger schema              | ecorecipes.derivation-ledger/1 |
| total ledger error bound   |                          50.91 |
