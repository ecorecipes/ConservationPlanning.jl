# Multi-zone planning, directed river connectivity, climate-uncertainty portfolios, and survey value of information
Simon Frost

- [About this tutorial](#about-this-tutorial)
- [Part 1: Multi-zone spatial planning
  (`ZoneSpec`)](#part-1-multi-zone-spatial-planning-zonespec)
- [Part 2: Asymmetric directed river-network connectivity (`Graphs`
  extension)](#part-2-asymmetric-directed-river-network-connectivity-graphs-extension)
- [Part 3: Climate-uncertainty reserve portfolios and live
  `DecisionAnalysis`](#part-3-climate-uncertainty-reserve-portfolios-and-live-decisionanalysis)
- [Part 4: Open-region compositional gluing and Pareto-frontier
  convolution](#part-4-open-region-compositional-gluing-and-pareto-frontier-convolution)
- [Part 5: Pre-acquisition biodiversity survey value of information
  (Raymond et
  al. 2020)](#part-5-pre-acquisition-biodiversity-survey-value-of-information-raymond-et-al-2020)

## About this tutorial

Real-world spatial conservation planning rarely involves binary “protect
or ignore” decisions on a static, isolated grid. Agencies manage
**multiple land-use zones** (Watts et al. 2009 *Marxan with Zones*;
Hanson et al. 2025 `prioritizr`), face **asymmetric directional
connectivity** in river networks where upstream degradation threatens
downstream reserves (Hermoso et al. 2011), hedge against **climate and
SDM scenario uncertainty**, coordinate **multiple administrative
regions**, and decide whether to **survey uncertain parcels before
buying them** (Raymond et al. 2020).

This tutorial demonstrates all five capabilities on an illustrative
seeded coastal watershed using `ConservationPlanning.jl` together with
its weak-dependency extensions for `Graphs`, `DecisionAnalysis`, and
`ResilienceCore`.

``` julia
using ConservationPlanning
using DecisionAnalysis
using Graphs
using HiGHS
using LinearAlgebra
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))
nothing
```

## Part 1: Multi-zone spatial planning (`ZoneSpec`)

We consider an $8 \times 8$ ($N = 64$) watershed with $M = 5$
biodiversity features and $Z = 3$ mutually exclusive management zones:

- `:sanctuary` — strict no-take reserve (highest cost, 100% biodiversity
  contribution).
- `:sustainable_harvest` — low-impact managed forestry/fishery (32%
  cost, high contribution for disturbance-tolerant species, 15–20% for
  sensitive endemics).
- `:restoration` — active habitat rehabilitation on degraded sites (78%
  cost, elevated contribution for wetland/riparian recovery features).

The symmetric zone-boundary matrix $Z$ assigns full boundary sharing
within the same zone ($Z_{zz} = 1.0$) and partial buffering between
adjacent sanctuary and restoration/harvest zones ($Z_{1, 3} = 0.6$,
$Z_{1, 2} = 0.4$, $Z_{2, 3} = 0.5$).

``` julia
function build_multizone_watershed(; nrow=8, ncol=8, seed=2025)
    rng = Xoshiro(seed)
    N = nrow * ncol
    M = 5
    fnames = [:sensitive_owl, :salmon_spawning, :wetland_sedge,
              :canopy_beetle, :estuary_wader]

    base_cost = [8.0 + 10.0 * rand(rng) for _ in 1:N]
    C_z = hcat(base_cost,
               0.32 .* base_cost,
               0.78 .* base_cost)

    base_rep = max.(0.0, rand(rng, N, M) .- 0.25)
    R_z = zeros(Float64, N, M, 3)
    # Sanctuary: 100% natural contribution
    R_z[:, :, 1] .= base_rep
    # Sustainable harvest: poor for sensitive owl & spawning, strong for tolerant species
    harvest_eff = [0.15, 0.20, 0.55, 0.90, 0.85]
    for j in 1:M
        R_z[:, j, 2] .= harvest_eff[j] .* base_rep[:, j]
    end
    # Restoration: boosts wetland_sedge & salmon_spawning on degraded/low-base cells
    rest_eff = [0.35, 0.95, 1.20, 0.35, 0.45]
    for j in 1:M
        R_z[:, j, 3] .= rest_eff[j] .* (0.35 .+ 0.65 .* base_rep[:, j])
    end

    ZB = [1.0 0.4 0.6;
          0.4 1.0 0.5;
          0.6 0.5 1.0]
    zs = ZoneSpec([:sanctuary, :sustainable_harvest, :restoration], C_z, R_z;
                  zone_boundary=ZB)
    B = grid_boundary_matrix(nrow, ncol)

    # Compare single-zone sanctuary-only vs 3-zone planning at identical absolute targets.
    totals_sanc = vec(sum(R_z[:, :, 1]; dims=1))
    abs_t = AbsoluteTarget([0.35, 0.40, 0.40, 0.55, 0.55] .* totals_sanc)

    p_single = ConservationProblem(base_cost, R_z[:, :, 1];
                                   feature_names=fnames, targets=abs_t,
                                   boundary_matrix=B, boundary_penalty=0.5)
    p_multi = ConservationProblem(zs; feature_names=fnames, targets=abs_t,
                                  boundary_matrix=B, boundary_penalty=0.5)
    return p_single, p_multi, nrow, ncol
end

p_single, p_multi, m_nrow, m_ncol = build_multizone_watershed()
sol_single = solve_plan(p_single, MinSetObjective(); optimizer=HiGHS.Optimizer)
sol_multi = solve_plan(p_multi, MinSetObjective(); optimizer=HiGHS.Optimizer)
sol_multi_knap = solve_plan(p_multi, MinSetObjective(); optimizer=HiGHS.Optimizer,
                            boundary_formulation=:knapsack)

X_mz = sol_multi.zone_allocation
zone_counts = [count(>(0.5), X_mz[:, z]) for z in 1:3]
mz_saving = 100.0 * (sol_single.cost - sol_multi.cost) / sol_single.cost

md_table(["plan", "sanctuary", "harvest", "restoration", "cost", "boundary", "objective", "all met"],
         [["Single-zone (sanctuary only)", count(>(0.5), sol_single.selected), 0, 0,
           sol_single.cost, sol_single.boundary_length, sol_single.objective_value,
           all(sol_single.targets_met)],
          ["Multi-zone (:simple)", zone_counts[1], zone_counts[2], zone_counts[3],
           sol_multi.cost, sol_multi.boundary_length, sol_multi.objective_value,
           all(sol_multi.targets_met)],
          ["Multi-zone (:knapsack)", count(>(0.5), sol_multi_knap.zone_allocation[:, 1]),
           count(>(0.5), sol_multi_knap.zone_allocation[:, 2]),
           count(>(0.5), sol_multi_knap.zone_allocation[:, 3]),
           sol_multi_knap.cost, sol_multi_knap.boundary_length,
           sol_multi_knap.objective_value, all(sol_multi_knap.targets_met)]]; digits=2)
```

| plan | sanctuary | harvest | restoration | cost | boundary | objective | all met |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Single-zone (sanctuary only) | 23 | 0 | 0 | 275.93 | 60 | 305.93 | yes |
| Multi-zone (:simple) | 9 | 15 | 6 | 195.98 | 82 | 236.98 | yes |
| Multi-zone (:knapsack) | 9 | 15 | 6 | 195.98 | 82 | 236.98 | yes |

Multi-zone allocation satisfies every biodiversity target while reducing
acquisition cost by **29.0%**, allocating strict sanctuary strictly
where sensitive species require it and deploying sustainable harvest and
restoration elsewhere.

``` julia
zone_map = [argmax(vcat(0.1, X_mz[i, :])) - 1 for i in 1:n_units(p_multi)]
sanc_map = Int.(round.(sol_single.selected))

plt_mz1 = heatmap(reshape(sanc_map, m_nrow, m_ncol);
                  c=cgrad([:whitesmoke, :forestgreen], 2; categorical=true),
                  clim=(-0.5, 1.5), aspect_ratio=:equal, colorbar=false,
                  title="Single-zone (cost=$(round(sol_single.cost; digits=1)))",
                  xlabel="Column", ylabel="Row")
plt_mz2 = heatmap(reshape(zone_map, m_nrow, m_ncol);
                  c=cgrad([:whitesmoke, :forestgreen, :goldenrod, :steelblue], 4;
                          categorical=true),
                  clim=(-0.5, 3.5), aspect_ratio=:equal,
                  colorbar_ticks=(0:3, ["none", "sanctuary", "harvest", "restoration"]),
                  title="Multi-zone (cost=$(round(sol_multi.cost; digits=1)))",
                  xlabel="Column", ylabel="")

png_figure(plot(plt_mz1, plt_mz2; layout=(1, 2), size=(820, 340)))
```

![](03_multizone_connectivity_uncertainty_files/figure-commonmark/cell-4-output-1.png)

## Part 2: Asymmetric directed river-network connectivity (`Graphs` extension)

In freshwater conservation planning (Hermoso et al. 2011), protecting a
downstream river reach without protecting its upstream catchment leaves
it exposed to sediment, warming, and pollution, whereas protecting
headwaters does not depend on downstream reaches.

We construct a 20-reach dendritic river basin as a
`Graphs.SimpleDiGraph` (edges oriented `upstream -> downstream`) and
generate its transitive upstream connectivity matrix via
`upstream_connectivity_matrix(dag; transitive=true, decay=0.8)`.

``` julia
# 20-reach branching river basin flowing toward outlet reach 20.
dag = SimpleDiGraph(20)
river_edges = [1 => 5, 2 => 5, 3 => 6, 4 => 6,
               5 => 9, 6 => 9, 7 => 10, 8 => 10,
               9 => 13, 10 => 13,
               11 => 14, 12 => 14, 14 => 16, 15 => 16,
               13 => 17, 16 => 17, 17 => 18, 18 => 19, 19 => 20]
for (u, d) in river_edges
    add_edge!(dag, u, d)
end

W_up = upstream_connectivity_matrix(dag; transitive=true, decay=0.8)

rng_r = Xoshiro(2011)
# Downstream reaches host higher fish richness, tempting an unconnected planner to ignore headwaters.
riv_costs = round.(4.0 .+ 6.0 .* rand(rng_r, 20); digits=2)
riv_rep = zeros(Float64, 20, 3)
for i in 1:20
    # Feature 1: headwater stonefly (reaches 1..10); Features 2-3: mid/lower-basin migratory fish.
    riv_rep[i, 1] = i <= 10 ? 0.5 + 0.5 * rand(rng_r) : 0.05
    riv_rep[i, 2] = i >= 6  ? 0.4 + 0.6 * rand(rng_r) : 0.10
    riv_rep[i, 3] = i >= 11 ? 0.5 + 0.7 * rand(rng_r) : 0.05
end

riv_base = ConservationProblem(riv_costs, riv_rep;
                               unit_names=[Symbol(:R, i) for i in 1:20],
                               feature_names=[:stonefly, :trout, :sturgeon],
                               targets=RelativeTarget(0.35),
                               connectivity_matrix=W_up)

conn_penalties = [0.0, 1.0, 3.0, 8.0]
riv_rows = []
for cp in conn_penalties
    pr = with_connectivity_penalty(riv_base, cp)
    sr = solve_plan(pr, MinSetObjective(); optimizer=HiGHS.Optimizer)
    cc = connected_reserve_components(dag, sr)
    push!(riv_rows,
          [cp, count(>(0.5), sr.selected), sr.cost, sr.connectivity_penalty,
           cc.n_components, cc.largest_component_fraction])
end

md_table(["λ_c", "reaches selected", "cost", "unprotected upstream penalty C(x)",
          "connected components", "largest component frac"],
         riv_rows; digits=3)
```

| λ_c | reaches selected | cost | unprotected upstream penalty C(x) | connected components | largest component frac |
|:---|---:|---:|---:|---:|---:|
| 0 | 7 | 45.45 | 24.166 | 5 | 0.429 |
| 1 | 7 | 51.55 | 3.8 | 4 | 0.429 |
| 3 | 8 | 59.62 | 1 | 3 | 0.5 |
| 8 | 9 | 65.97 | 0 | 5 | 0.556 |

Increasing $\lambda_c$ eliminates unprotected upstream threats
(`C(x) = 0.0` at $\lambda_c = 8$) by protecting headwater source
catchments above every reserved downstream reach, raising the largest
connected component fraction from `42.9%` to `55.6%`.

## Part 3: Climate-uncertainty reserve portfolios and live `DecisionAnalysis`

Future species distributions under climate change are deeply uncertain.
We build a 5-scenario SDM ensemble over 30 planning units
(`[:cool_wet, :historical, :warm_moderate, :hot_dry, :extreme_drought]`
with nominal weights `[0.15, 0.30, 0.25, 0.20, 0.10]`), where warmer
scenarios shift habitat suitability northward (toward higher unit
indices) and contract cold-adapted species ranges.

Under a fixed budget $B = 95$, we optimise five candidate reserve
portfolios:

1.  `expected`: risk-neutral expected shortfall
    (`CVaRPortfolioObjective(B; lambda=0.0)`).
2.  `cvar_blend`: 50/50 expected + worst-20% $\mathrm{CVaR}_{0.2}$
    shortfall (`lambda=0.5`).
3.  `cvar_tail`: pure worst-20% $\mathrm{CVaR}_{0.2}$ shortfall
    (`lambda=1.0`).
4.  `robust_minimax`: worst-case scenario shortfall
    (`RobustMinShortfallObjective(B)`).
5.  `nominal_only`: deterministic plan ignoring climate scenarios
    (`MinLargestShortfallObjective(B)` on the historical baseline).

``` julia
function build_climate_ensemble(; N=30, M=4, seed=2050)
    rng = Xoshiro(seed)
    costs = round.(5.0 .+ 7.0 .* rand(rng, N); digits=2)
    lat = range(0.0, 1.0; length=N)   # south (0) to north (1)

    # Historical species peaks along latitude
    peaks = [0.22, 0.42, 0.62, 0.80]
    hist = zeros(Float64, N, M)
    for j in 1:M, i in 1:N
        hist[i, j] = round(max(0.0, exp(-((lat[i] - peaks[j]) / 0.18)^2) +
                               0.08 * rand(rng) - 0.12); digits=3)
    end

    # 5 climate shifts (latitude shift, amplitude multiplier)
    shifts = [(-0.06, 1.05),   # cool_wet
              ( 0.00, 1.00),   # historical
              ( 0.10, 0.90),   # warm_moderate
              ( 0.18, 0.78),   # hot_dry
              ( 0.26, 0.65)]   # extreme_drought
    snames = [:cool_wet, :historical, :warm_moderate, :hot_dry, :extreme_drought]
    sweights = [0.15, 0.30, 0.25, 0.20, 0.10]

    scens = Matrix{Float64}[]
    for (dlat, amp) in shifts
        S_mat = zeros(Float64, N, M)
        for j in 1:M, i in 1:N
            shifted_peak = peaks[j] + dlat
            val = amp * exp(-((lat[i] - shifted_peak) / 0.18)^2) - 0.10
            S_mat[i, j] = round(max(0.0, val); digits=3)
        end
        push!(scens, S_mat)
    end

    prob = ConservationProblem(costs, hist;
                               feature_names=[:alpine_pika, :brook_trout,
                                              :cloud_fern, :boreal_owl],
                               targets=AbsoluteTarget(0.35 .* vec(sum(hist; dims=1))),
                               scenarios=scens,
                               scenario_names=snames,
                               scenario_weights=sweights)
    return prob
end

clim_prob = build_climate_ensemble()
B_clim = 95.0

cand_plans = [
    :nominal_only   => solve_plan(clim_prob, MinLargestShortfallObjective(B_clim);
                                  optimizer=HiGHS.Optimizer),
    :expected       => solve_plan(clim_prob, CVaRPortfolioObjective(B_clim; alpha=0.2, lambda=0.0);
                                  optimizer=HiGHS.Optimizer),
    :cvar_blend     => solve_plan(clim_prob, CVaRPortfolioObjective(B_clim; alpha=0.2, lambda=0.5);
                                  optimizer=HiGHS.Optimizer),
    :cvar_tail      => solve_plan(clim_prob, CVaRPortfolioObjective(B_clim; alpha=0.2, lambda=1.0);
                                  optimizer=HiGHS.Optimizer),
    :robust_minimax => solve_plan(clim_prob, RobustMinShortfallObjective(B_clim);
                                  optimizer=HiGHS.Optimizer),
]

# Turn candidate portfolios into a DecisionAnalysis.DecisionProblem!
dp = portfolio_decision_problem(clim_prob, cand_plans; utility=:neg_shortfall,
                                baseline=:nominal_only)

# Payoff matrix Q[plan, scenario] = -weighted_relative_shortfall (0 = all targets met).
labelled_table("scenario shortfall (-Q)", dp.payoff.actions, dp.payoff.states, -dp.payoff.Q;
               digits=3)
```

| scenario shortfall (-Q) | `cool_wet` | `historical` | `warm_moderate` | `hot_dry` | `extreme_drought` |
|:---|---:|---:|---:|---:|---:|
| `nominal_only` | 0 | 0.016 | 0.44 | 1.348 | 2.208 |
| `expected` | 0.014 | 0 | 0 | 0.117 | 1.142 |
| `cvar_blend` | 0.113 | 0.007 | 0 | 0.114 | 0.996 |
| `cvar_tail` | 0.271 | 0.26 | 0.262 | 0.299 | 0.804 |
| `robust_minimax` | 0.743 | 0.547 | 0.235 | 0.139 | 0.762 |

Now evaluate all five portfolios across `DecisionAnalysis`’s
risk-neutral, tail-risk, imprecise-belief (`CredalSet`), and
value-of-information tools:

``` julia
credal = DecisionAnalysis.CredalSet(
    clim_prob.scenario_names,
    [[0.15, 0.30, 0.25, 0.20, 0.10],   # nominal IPCC mid-range
     [0.05, 0.15, 0.25, 0.30, 0.25],   # high-warming pessimistic prior
     [0.25, 0.35, 0.25, 0.10, 0.05]],  # low-warming optimistic prior
)
dp_cred = portfolio_decision_problem(clim_prob, cand_plans; belief=credal,
                                     baseline=:nominal_only)

r_eu   = DecisionAnalysis.decide(dp, DecisionAnalysis.MaxExpectedUtility())
r_cvar = DecisionAnalysis.decide(dp, DecisionAnalysis.DecisionRule(DecisionAnalysis.CVaR(0.2)))
r_mmr  = DecisionAnalysis.decide(dp, DecisionAnalysis.MinimaxRegret())
r_gm   = DecisionAnalysis.decide(dp_cred, DecisionAnalysis.GammaMaximin())
r_sa   = DecisionAnalysis.decide(dp_cred,
                                 DecisionAnalysis.DecisionRule(DecisionAnalysis.SmoothAmbiguity(2.0)))
r_sd   = DecisionAnalysis.decide(dp, DecisionAnalysis.StochasticDominance())
val_evpi = DecisionAnalysis.evpi(dp)
r_evpi = DecisionAnalysis.robust_evpi(dp_cred)

md_table(["DecisionAnalysis rule", "chosen portfolio(s)", "metric / note"],
         [["MaxExpectedUtility", r_eu.chosen, "expected shortfall = $(round(-maximum(r_eu.scores); digits=3))"],
          ["CVaR(0.20)", r_cvar.chosen, "worst-20% shortfall = $(round(-maximum(r_cvar.scores); digits=3))"],
          ["MinimaxRegret", r_mmr.chosen, "max regret = $(round(minimum(r_mmr.scores); digits=3))"],
          ["GammaMaximin (CredalSet)", r_gm.chosen, "worst-prior expected shortfall"],
          ["SmoothAmbiguity(2.0) (CredalSet)", r_sa.chosen, "KMM ambiguity-averse choice"],
          ["StochasticDominance (FSD/SSD)", r_sd.chosen, "non-dominated portfolios"],
          ["EVPI (nominal prior)", Symbol[], "EVPI = $(round(val_evpi; digits=4)) shortfall units"],
          ["Robust EVPI envelope (CredalSet)", Symbol[],
           "[$(round(r_evpi.lower; digits=4)), $(round(r_evpi.upper; digits=4))]"]];
         digits=4)
```

| DecisionAnalysis rule | chosen portfolio(s) | metric / note |
|:---|---:|---:|
| MaxExpectedUtility | `expected` | expected shortfall = 0.14 |
| CVaR(0.20) | `cvar_tail` | worst-20% shortfall = 0.552 |
| MinimaxRegret | `cvar_blend` | max regret = 0.234 |
| GammaMaximin (CredalSet) | `cvar_blend` | worst-prior expected shortfall |
| SmoothAmbiguity(2.0) (CredalSet) | `cvar_blend` | KMM ambiguity-averse choice |
| StochasticDominance (FSD/SSD) | `expected`, `cvar_blend`, `cvar_tail`, `robust_minimax` | non-dominated portfolios |
| EVPI (nominal prior) | none | EVPI = 0.0407 shortfall units |
| Robust EVPI envelope (CredalSet) | none | \[0.0228, 0.0653\] |

``` julia
plt_clim = plot(; xlabel="Climate scenario", ylabel="Weighted relative shortfall (lower is better)",
                xticks=(1:5, String.(clim_prob.scenario_names)), xrotation=12,
                title="Portfolio shortfall profiles across climate scenarios")
for (a, name) in enumerate(dp.payoff.actions)
    plot!(plt_clim, 1:5, vec(-dp.payoff.Q[a, :]);
          marker=:circle, label=String(name), linewidth=2.2)
end
png_figure(plt_clim)
```

![](03_multizone_connectivity_uncertainty_files/figure-commonmark/cell-8-output-1.png)

Ignoring climate uncertainty (`:nominal_only`) suffers severe shortfall
under `:hot_dry` (1.348) and `:extreme_drought` (2.208). By contrast,
`:expected` and `:cvar_blend` cut `:hot_dry` shortfall sharply (to 0.117
and 0.114) and roughly halve `:extreme_drought` shortfall (to 1.142 and
0.996) while keeping `:historical` shortfall near zero (0 and 0.007).
Pushing further toward worst-case protection with `:cvar_tail` and
`:robust_minimax` trims `:extreme_drought` shortfall to 0.804 and 0.762,
but only by incurring substantial shortfall under `:historical` (0.26
and 0.547) and `:cool_wet` (0.271 and 0.743) conditions — illustrating a
clear risk–performance trade-off across the climate ensemble.

## Part 4: Open-region compositional gluing and Pareto-frontier convolution

Suppose two neighbouring jurisdictions (`:west_basin` and `:east_basin`)
manage adjoining $2 \times 3$ sub-grids. We wrap each as an
`OpenConservationRegion` with explicit border ports, glue them via
`glue_regions`, verify exact boundary-length additivity, and check that
tropical convolution (`convolve_pareto_frontiers`) of their independent
regional budget–utility frontiers matches the exact global MILP frontier
identically!

``` julia
B_sub = grid_boundary_matrix(2, 3)
rng_g = Xoshiro(42)
p_west = ConservationProblem(Float64[2, 3, 4, 2, 5, 3],
                             round.(rand(rng_g, 6, 3); digits=2);
                             unit_names=[Symbol(:w, i) for i in 1:6],
                             feature_names=[:sp1, :sp2, :sp3],
                             boundary_matrix=B_sub)
p_east = ConservationProblem(Float64[3, 2, 5, 3, 4, 2],
                             round.(rand(rng_g, 6, 3); digits=2);
                             unit_names=[Symbol(:e, i) for i in 1:6],
                             feature_names=[:sp1, :sp2, :sp3],
                             boundary_matrix=B_sub)

# Column 3 of 2x3 grid = units [5, 6]; column 1 = units [1, 2].
reg_w = OpenConservationRegion(:west_basin, p_west, Dict(:shared => [5, 6]))
reg_e = OpenConservationRegion(:east_basin, p_east, Dict(:shared => [1, 2]))
reg_glued = glue_regions(reg_w, reg_e, :shared, :shared; edge_lengths=1.0)

# Verify exact boundary-length additivity on a random cross-border reserve.
x_w = Float64[1, 0, 1, 1, 1, 1]
x_e = Float64[1, 1, 0, 1, 0, 0]
b_lhs = boundary_length(reg_glued.problem, vcat(x_w, x_e))
b_rhs = boundary_length(p_west, x_w) + boundary_length(p_east, x_e) -
        2.0 * (x_w[5] * x_e[1] + x_w[6] * x_e[2])

# Regional frontiers vs exact global MILP frontier (MaxUtilityObjective, BLM = 0).
F_west = pareto_frontier_budget(p_west, 0.0:1.0:sum(p_west.costs);
                                optimizer=HiGHS.Optimizer,
                                objective_builder=MaxUtilityObjective)
F_east = pareto_frontier_budget(p_east, 0.0:1.0:sum(p_east.costs);
                                optimizer=HiGHS.Optimizer,
                                objective_builder=MaxUtilityObjective)
F_conv = convolve_pareto_frontiers(F_west, F_east)
F_glob = pareto_frontier_budget(reg_glued.problem,
                                0.0:1.0:(sum(p_west.costs) + sum(p_east.costs));
                                optimizer=HiGHS.Optimizer,
                                objective_builder=MaxUtilityObjective)

max_frontier_diff = maximum(abs.(F_conv.values .- F_glob.values))

md_table(["compositional check", "left-hand side", "right-hand side", "abs difference"],
         [["Boundary additivity \$B(x_w \\cup x_e)\$", b_lhs, b_rhs, abs(b_lhs - b_rhs)],
          ["Pareto frontier points", length(F_conv.costs), length(F_glob.costs),
           abs(length(F_conv.costs) - length(F_glob.costs))],
          ["Max utility discrepancy across all budgets", maximum(F_conv.values),
           maximum(F_glob.values), max_frontier_diff]]; digits=6)
```

| compositional check | left-hand side | right-hand side | abs difference |
|:---|---:|---:|---:|
| Boundary additivity $B(x_w \cup x_e)$ | 14 | 14 | 0 |
| Pareto frontier points | 35 | 35 | 0 |
| Max utility discrepancy across all budgets | 16.86 | 16.86 | 0 |

``` julia
plt_conv = plot(F_glob.costs, F_glob.values;
                color=:navy, linewidth=3, label="Global MILP Pareto frontier",
                xlabel="Total combined budget", ylabel="Total weighted feature utility",
                title="Exact tropical convolution of regional Pareto frontiers")
scatter!(plt_conv, F_conv.costs, F_conv.values;
         marker=:circle, markersize=4.5, color=:darkorange,
         label="convolve_pareto_frontiers(F_west, F_east)")
png_figure(plt_conv)
```

![](03_multizone_connectivity_uncertainty_files/figure-commonmark/cell-10-output-1.png)

Every single point of the convolved regional frontier lands identically
on the global MILP Pareto frontier (`max_diff < 1e-12`).

## Part 5: Pre-acquisition biodiversity survey value of information (Raymond et al. 2020)

Before purchasing land parcels whose species occupancy is uncertain (SDM
probabilities $p_i$), an agency can either buy a parcel immediately
(`:act_now`) or pay survey cost $M = 600$ to survey first with imperfect
detection $d = 0.75$ and buy only if the species is detected
(`:survey`). Using `parcel_survey_voi` — which links
`ConservationProblem` directly to `DecisionAnalysis.survey_or_act` and
`select_under_budget(; method=:exact)` — we evaluate 30 candidate
parcels across budgets from 15,000 to 90,000.

``` julia
rng_v = Xoshiro(2020)
N_parcels = 30
parcel_prices = round.(2500.0 .+ 15000.0 .* rand(rng_v, N_parcels); digits=0)
parcel_probs = round.(0.05 .+ 0.70 .* rand(rng_v, N_parcels); digits=3)

p_parcels = ConservationProblem(parcel_prices, reshape(parcel_probs, N_parcels, 1);
                                unit_names=[Symbol(:parcel_, i) for i in 1:N_parcels],
                                feature_names=[:cryptic_salamander])

voi_50k = parcel_survey_voi(p_parcels; feature=1, survey_costs=600.0,
                            detection_probs=0.75, budget=50_000.0, method=:exact)

md_table(["strategy (budget = 50,000)", "parcels funded", "expected occupied parcels protected",
          "expected cost", "largest possible cost"],
         [["Never survey (act now)", length(voi_50k.never_survey.selected),
           voi_50k.never_survey.value, voi_50k.never_survey.cost,
           voi_50k.never_survey.largest_cost],
          ["Always survey first", length(voi_50k.always_survey.selected),
           voi_50k.always_survey.value, voi_50k.always_survey.cost,
           voi_50k.always_survey.largest_cost],
          ["Optimal mixed (survey-or-act)", length(voi_50k.selection.selected),
           voi_50k.selection.value, voi_50k.selection.cost,
           voi_50k.selection.largest_cost]]; digits=2)
```

| strategy (budget = 50,000) | parcels funded | expected occupied parcels protected | expected cost | largest possible cost |
|:---|---:|---:|---:|---:|
| Never survey (act now) | 8 | 4.69 | 49543 | 49543 |
| Always survey first | 16 | 5.75 | 49821.11 | 121157 |
| Optimal mixed (survey-or-act) | 16 | 5.89 | 49934.88 | 120528 |

``` julia
v_budgets = collect(15_000.0:15_000.0:90_000.0)
val_never = Float64[]
val_always = Float64[]
val_mixed = Float64[]

for b in v_budgets
    v = parcel_survey_voi(p_parcels; feature=1, survey_costs=600.0,
                          detection_probs=0.75, budget=b, method=:exact)
    push!(val_never, v.never_survey.value)
    push!(val_always, v.always_survey.value)
    push!(val_mixed, v.selection.value)
end

plt_voi = plot(v_budgets ./ 1000, val_mixed;
               marker=:circle, color=:navy, linewidth=2.5,
               label="Optimal mixed (survey-or-act)",
               xlabel="Conservation budget (thousands)",
               ylabel="Expected occupied parcels protected",
               title="Pre-acquisition biodiversity survey VOI (Raymond et al. 2020)")
plot!(plt_voi, v_budgets ./ 1000, val_always;
      marker=:square, color=:steelblue, linestyle=:dash, label="Always survey first")
plot!(plt_voi, v_budgets ./ 1000, val_never;
      marker=:diamond, color=:darkorange, linestyle=:dot, label="Never survey (act now)")
png_figure(plt_voi)
```

![](03_multizone_connectivity_uncertainty_files/figure-commonmark/cell-12-output-1.png)

Targeted pre-acquisition surveying (`survey_or_act` + exact knapsack
budget selection) protects substantially more occupied habitat per
budget unit than either buying blindly (`:act_now`) or surveying
high-certainty parcels needlessly (`:always_survey`) — closing the loop
between spatial reserve optimisation in `ConservationPlanning.jl` and
value of information in `DecisionAnalysis.jl`.
