# Wetland complementarity, probabilistic SDM coverage, and Core-Area Zonation
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Wetland complementarity — greedy versus exact
  MILP](#part-1-wetland-complementarity--greedy-versus-exact-milp)
- [Part 2: Probabilistic SDM persistence coverage (Polasky et al. 2000;
  Camm et
  al. 2002)](#part-2-probabilistic-sdm-persistence-coverage-polasky-et-al-2000-camm-et-al-2002)
- [Part 3: Core-Area Zonation (`:caz`) versus Additive Benefit Function
  (`:abf`)](#part-3-core-area-zonation-caz-versus-additive-benefit-function-abf)

## About this case study

Systematic conservation planning rests on three methodological pillars
that address increasingly realistic ecological data:

1.  **Deterministic complementarity** (**Margules, Nicholls & Pressey
    1988**, *“Selecting networks of reserves to maximise biological
    diversity”*, *Biological Conservation* 43:63–76,
    [doi:10.1016/0006-3207(88)90078-X](https://doi.org/10.1016/0006-3207(88)90078-X)):
    selecting wetlands by richness or greedy step-by-step
    complementarity can trap a planner into buying overlapping sites,
    whereas exact integer programming exploits global complementarity.
2.  **Probabilistic species-occurrence coverage** (**Polasky, Camm,
    Solow, Csuti, White & Ding 2000**, *Biological Conservation*
    94:1–12; **Camm et al. 2002**, *Biological Conservation* 106:1–7):
    species distribution models (SDMs) output occurrence probabilities
    $p_{ij} \in [0, 1]$, not certainties. Requiring persistence
    probability $1 - \prod_i (1 - p_{ij})^{x_i} \ge T_j$ is nonlinear in
    $x$, yet becomes **exact linear** after a logarithmic
    transformation, whereas naive expected-sum constraints
    $\sum_i p_{ij} x_i \ge T_j$ systematically **overestimate
    persistence** and fail conservation targets.
3.  **Core-Area Zonation** (**Moilanen 2007**, *“Landscape Zonation,
    benefit functions and target-based planning”*, *Biological
    Conservation* 134:571–581,
    [doi:10.1016/j.biocon.2006.09.008](https://doi.org/10.1016/j.biocon.2006.09.008)):
    iterative removal produces a nested priority hierarchy across the
    entire landscape without requiring fixed targets or an external
    solver.

The examples below are seeded, reproducible synthetic landscapes
constructed to replicate these three published methodological
comparisons directly inside `ConservationPlanning.jl`.

## Part 1: Wetland complementarity — greedy versus exact MILP

We construct a 24-wetland floodplain with 10 aquatic bird and amphibian
species and heterogeneous acquisition costs. Several expensive large
marshes host high species richness (luring greedy complementarity on
early steps), whereas a complementary set of smaller, cheaper
specialised wetlands covers all 10 species at substantially lower cost.

``` julia
using ConservationPlanning
using HiGHS
using LinearAlgebra
using Plots
using Random
using Statistics
include(joinpath("..", "_common.jl"))

function build_wetland_complementarity()
    # 24 wetlands x 10 species (presence/absence).
    # Wetlands 1..4 are costly species-rich "decoy" hubs covering overlapping sets;
    # wetlands 5..24 include cheaper complementary sites covering all 10 species.
    species = [:bittern, :snipe, :curlew, :rail, :grebe,
               :newt, :toad, :reed_warbler, :otters, :marsh_harrier]
    N, M = 24, length(species)
    R = zeros(Float64, N, M)

    # Rich, moderately expensive decoy marshes (high initial score per unit cost).
    R[1, [1, 2, 3, 4, 5]] .= 1.0
    R[2, [4, 5, 6, 7, 8]] .= 1.0
    R[3, [1, 6, 7, 9]] .= 1.0
    R[4, [2, 3, 8, 10]] .= 1.0

    # Cheaper complementary wetlands that partition the 10 species cleanly.
    R[5,  [1, 2, 9]] .= 1.0
    R[6,  [3, 4, 10]] .= 1.0
    R[7,  [5, 6, 7]] .= 1.0
    R[8,  [7, 8, 9]] .= 1.0
    R[9,  [1, 5, 10]] .= 1.0
    R[10, [2, 6, 8]] .= 1.0
    R[11, [3, 4, 8]] .= 1.0
    R[12, [4, 6, 9]] .= 1.0

    rng = Xoshiro(1988)
    for i in 13:N
        k = rand(rng, 2:3)
        chosen = sort!(unique(rand(rng, 1:M, k)))
        R[i, chosen] .= 1.0
    end

    costs = Float64[18.0, 18.0, 17.0, 17.0,
                    11.5, 11.5, 11.5, 11.5,
                    13.0, 13.0, 14.0, 14.0,
                    (14.0 .+ 8.0 .* rand(rng, N - 12))...]
    unames = [Symbol(:W, i) for i in 1:N]

    # Require every species represented in at least 2 distinct wetlands (redundancy = 2).
    prob = ConservationProblem(costs, R;
                               unit_names=unames,
                               feature_names=species,
                               targets=AbsoluteTarget(2.0))
    return prob
end

wet_prob = build_wetland_complementarity()
wet_greedy = solve_greedy(wet_prob)
wet_milp = solve_plan(wet_prob, MinSetObjective(); optimizer=HiGHS.Optimizer)

saving_pct = 100.0 * (wet_greedy.cost - wet_milp.cost) / wet_greedy.cost

md_table(["method", "wetlands selected", "total cost", "all targets met", "cost excess over MILP (%)"],
         [["Greedy complementarity (Margules et al. 1988)",
           count(>(0.5), wet_greedy.selected), wet_greedy.cost,
           all(wet_greedy.targets_met),
           100.0 * (wet_greedy.cost - wet_milp.cost) / wet_milp.cost],
          ["Exact MILP (MinSetObjective)",
           count(>(0.5), wet_milp.selected), wet_milp.cost,
           all(wet_milp.targets_met), 0.0]]; digits=2)
```

| method | wetlands selected | total cost | all targets met | cost excess over MILP (%) |
|:---|---:|---:|---:|---:|
| Greedy complementarity (Margules et al. 1988) | 7 | 95 | yes | 13.1 |
| Exact MILP (MinSetObjective) | 6 | 84 | yes | 0 |

Greedy complementarity locks into the expensive species-rich hub
wetlands early and ends up spending **13.1%** more than the exact MILP
global optimum (11.6% savings from exact optimisation).

## Part 2: Probabilistic SDM persistence coverage (Polasky et al. 2000; Camm et al. 2002)

We now build an $8 \times 8$ ($N = 64$ planning units) continuous
species distribution model (SDM) landscape for $M = 6$ focal species.
Each entry $p_{ij} \in [0, 0.85]$ is the site-level probability of
persistence if planning unit $i$ is protected. Under conditional
independence across sites, protecting binary subset $x \in \{0, 1\}^N$
achieves species persistence probability

$$P_j(x) = 1 - \prod_{i=1}^{N} (1 - p_{ij})^{x_i}.$$

Requiring $P_j(x) \ge T_j = 0.90$ is equivalent via the monoid
isomorphism $\phi(p) = -\log(1 - p)$ to the exact linear inequality

$$\sum_{i=1}^{N} \bigl(-\log(1 - p_{ij})\bigr)\, x_i \;\ge\; -\log(1 - T_j) \approx 2.3026.$$

A common modelling error is to approximate this constraint linearly by
the expected number of occupied sites
$\sum_i p_{ij} x_i \ge T_j = 0.90$. Because
$1 - \prod_i (1 - p_{ij}) < \sum_i p_{ij}$ whenever two or more sites
have positive probability (strict subadditivity of independent union),
the naive expected-sum formulation severely **overestimates** true
persistence!

``` julia
function build_sdm_landscape(; nrow=8, ncol=8, seed=2002)
    rng = Xoshiro(seed)
    N = nrow * ncol
    lin = LinearIndices((nrow, ncol))

    costs = Float64[round(5.0 + 9.0 * rand(rng) + 0.8 * c; digits=2)
                    for c in 1:ncol for r in 1:nrow]

    fnames = [:spotted_owl, :red_legged_frog, :marsh_orchid,
              :bog_turtle, :fairy_shrimp, :meadow_vole]
    specs = [(2.0, 2.0, 1.8, 0.62),
             (6.8, 2.2, 1.9, 0.58),
             (2.2, 6.8, 1.7, 0.65),
             (6.5, 6.5, 1.8, 0.60),
             (4.5, 4.5, 2.2, 0.52),
             (4.5, 2.5, 2.8, 0.45)]
    M = length(fnames)
    P = zeros(Float64, N, M)
    for j in 1:M
        r0, c0, sig, peak = specs[j]
        for c in 1:ncol, r in 1:nrow
            i = lin[r, c]
            d2 = (r - r0)^2 + (c - c0)^2
            p = peak * exp(-d2 / (2 * sig^2)) + 0.06 * rand(rng)
            P[i, j] = p > 0.10 ? round(clamp(p, 0.0, 0.85); digits=3) : 0.0
        end
    end

    B = grid_boundary_matrix(nrow, ncol)
    prob = ConservationProblem(costs, P;
                               feature_names=fnames,
                               targets=ProbabilisticCoverageTarget(0.90),
                               boundary_matrix=B)
    return prob, nrow, ncol
end

sdm_prob, s_nrow, s_ncol = build_sdm_landscape()

# 1. Exact log-linearised MILP (Polasky et al. 2000; Camm et al. 2002)
sol_exact_p = solve_plan(sdm_prob, MinSetObjective(); optimizer=HiGHS.Optimizer)

# 2. Naive expected-sum MILP: ∑ p_{ij} x_i >= 0.90
naive_prob = with_targets(sdm_prob, AbsoluteTarget(0.90))
sol_naive = solve_plan(naive_prob, MinSetObjective(); optimizer=HiGHS.Optimizer)
naive_true_pers = persistence_probability(sdm_prob, sol_naive.selected)

# 3. Greedy probabilistic complementarity (solver-free)
sol_greedy_p = solve_greedy(sdm_prob)

# 4. Core-Area Zonation matched to exact MILP budget (solver-free)
z_caz = zonation_ranking(sdm_prob; rule=:caz, use_cost=true)
sol_zon_matched = zonation_plan(sdm_prob, z_caz; budget=sol_exact_p.cost)

md_table(["method", "units", "cost", "min persistence", "mean persistence", "targets ≥ 0.90 met"],
         [["Exact log-linearised MILP",
           count(>(0.5), sol_exact_p.selected), sol_exact_p.cost,
           minimum(sol_exact_p.feature_representation),
           mean(sol_exact_p.feature_representation),
           "$(count(sol_exact_p.targets_met))/6"],
          ["Naive expected-sum MILP (∑ p ≥ 0.90)",
           count(>(0.5), sol_naive.selected), sol_naive.cost,
           minimum(naive_true_pers), mean(naive_true_pers),
           "$(count(>=(0.90 - 1e-7), naive_true_pers))/6"],
          ["Greedy probabilistic complementarity",
           count(>(0.5), sol_greedy_p.selected), sol_greedy_p.cost,
           minimum(sol_greedy_p.feature_representation),
           mean(sol_greedy_p.feature_representation),
           "$(count(sol_greedy_p.targets_met))/6"],
          ["Zonation CAZ (at MILP budget)",
           count(>(0.5), sol_zon_matched.selected), sol_zon_matched.cost,
           minimum(sol_zon_matched.feature_representation),
           mean(sol_zon_matched.feature_representation),
           "$(count(sol_zon_matched.targets_met))/6"]]; digits=3)
```

| method | units | cost | min persistence | mean persistence | targets ≥ 0.90 met |
|:---|---:|---:|---:|---:|---:|
| Exact log-linearised MILP | 11 | 114.75 | 0.902 | 0.921 | 6/6 |
| Naive expected-sum MILP (∑ p ≥ 0.90) | 6 | 61.82 | 0.679 | 0.777 | 0/6 |
| Greedy probabilistic complementarity | 12 | 123.24 | 0.906 | 0.939 | 6/6 |
| Zonation CAZ (at MILP budget) | 11 | 113.27 | 0.833 | 0.898 | 3/6 |

Look closely at the per-species persistence probabilities under the
naive expected-sum solution versus the exact log-linearised MILP:

``` julia
pers_mat = hcat(sol_exact_p.feature_representation,
                naive_true_pers,
                sol_greedy_p.feature_representation,
                sol_zon_matched.feature_representation)

plt_bar = grouped_bars(sdm_prob.feature_names,
                       ["Exact log-MILP", "Naive ∑p≥0.90", "Greedy prob", "Zonation CAZ"],
                       pers_mat;
                       ylims=(0.0, 1.06), xrotation=15,
                       ylabel="True persistence probability P_j(x)",
                       title="True species persistence: exact log-MILP vs naive approximation")
hline!(plt_bar, [0.90]; color=:crimson, linestyle=:dash, linewidth=2,
       label="Target (0.90)")
png_figure(plt_bar)
```

![](02_ecology_wetlands_probabilistic_zonation_files/figure-commonmark/cell-4-output-1.png)

Every single species under the naive expected-sum plan falls **far
short** of the required $0.90$ persistence probability (achieving a
minimum persistence of only `0.679` and mean `0.777`, meeting `0/6`
targets), whereas exact log-linearisation meets every single persistence
target (`6/6`, minimum `0.902`) provably at minimum cost.

## Part 3: Core-Area Zonation (`:caz`) versus Additive Benefit Function (`:abf`)

Moilanen (2007) introduced two canonical Zonation removal rules:

- **Core-Area Zonation (`:caz`)**: removes the unit minimising the
  *maximum* weighted remaining-proportion loss across species,
  preserving the highest-suitability core for every rare or spatially
  segregated species.
- **Additive Benefit Function (`:abf`)**: removes the unit minimising
  the *sum* of weighted remaining-proportion losses, favouring
  species-rich overlapping cells at the expense of isolated endemics.

``` julia
z_abf = zonation_ranking(sdm_prob; rule=:abf, use_cost=true)
z_caz_edge = zonation_ranking(sdm_prob; rule=:caz, use_cost=true, edge_penalty=0.5)

h1 = heatmap(reshape(z_caz.priority, s_nrow, s_ncol);
             c=:viridis, clim=(0, 1), aspect_ratio=:equal,
             title="Zonation CAZ priority", xlabel="Column", ylabel="Row")
h2 = heatmap(reshape(z_abf.priority, s_nrow, s_ncol);
             c=:viridis, clim=(0, 1), aspect_ratio=:equal,
             title="Zonation ABF priority", xlabel="Column", ylabel="")
h3 = heatmap(reshape(z_caz_edge.priority, s_nrow, s_ncol);
             c=:viridis, clim=(0, 1), aspect_ratio=:equal,
             title="CAZ + edge penalty (0.5)", xlabel="Column", ylabel="")

png_figure(plot(h1, h2, h3; layout=(1, 3), size=(900, 300)))
```

![](02_ecology_wetlands_probabilistic_zonation_files/figure-commonmark/cell-5-output-1.png)

Plotting Zonation’s classic performance curves (minimum and mean species
persistence as a function of landscape budget spent) alongside exact
MILP minimax-shortfall benchmarks (`MinLargestShortfallObjective`)
illustrates how closely solver-free Core-Area Zonation tracks the exact
Rawlsian equity frontier:

``` julia
# Benchmark exact MILP minimax shortfall across 6 budget levels.
budgets_bench = [40.0, 70.0, 100.0, 130.0, 160.0, 200.0]
milp_min_p = Float64[]
milp_costs_b = Float64[]
for b in budgets_bench
    sb = solve_plan(sdm_prob, MinLargestShortfallObjective(b); optimizer=HiGHS.Optimizer)
    push!(milp_costs_b, sb.cost)
    push!(milp_min_p, minimum(sb.feature_representation))
end

plt_z = plot(z_caz.cumulative_cost, z_caz.min_representation;
             label="Zonation CAZ (min species persistence)", color=:navy, linewidth=2.5,
             xlabel="Cumulative acquisition cost",
             ylabel="Species persistence probability",
             title="Zonation performance curves vs exact MILP minimax benchmark",
             xlims=(0, 260), ylims=(0, 1.03))
plot!(plt_z, z_abf.cumulative_cost, z_abf.min_representation;
      label="Zonation ABF (min species persistence)", color=:darkorange,
      linestyle=:dash, linewidth=2.2)
plot!(plt_z, z_caz.cumulative_cost, z_caz.mean_representation;
      label="Zonation CAZ (mean persistence)", color=:steelblue, linestyle=:dot, linewidth=2)
scatter!(plt_z, milp_costs_b, milp_min_p;
         marker=:star5, markersize=8, color=:crimson,
         label="Exact MILP MinLargestShortfall")
hline!(plt_z, [0.90]; color=:grey40, linestyle=:dashdot, linewidth=1.2,
       label="Target (0.90)")

png_figure(plt_z)
```

![](02_ecology_wetlands_probabilistic_zonation_files/figure-commonmark/cell-6-output-1.png)

``` julia
# Compare Zonation CAZ vs ABF at 20%, 30%, and 40% of the landscape.
z_rows = []
for frac in (0.20, 0.30, 0.40)
    k = round(Int, frac * n_units(sdm_prob)) + 1
    push!(z_rows,
          ["$(Int(round(100 * frac)))% of units",
           z_caz.cumulative_cost[k], z_caz.min_representation[k], z_caz.mean_representation[k],
           z_abf.cumulative_cost[k], z_abf.min_representation[k], z_abf.mean_representation[k]])
end

md_table(["top fraction", "CAZ cost", "CAZ min P", "CAZ mean P",
          "ABF cost", "ABF min P", "ABF mean P"],
         z_rows; digits=3)
```

| top fraction | CAZ cost | CAZ min P | CAZ mean P | ABF cost | ABF min P | ABF mean P |
|:-------------|---------:|----------:|-----------:|---------:|----------:|-----------:|
| 20% of units |   136.84 |     0.867 |      0.928 |   134.05 |     0.891 |      0.945 |
| 30% of units |   200.49 |     0.969 |      0.981 |    203.9 |     0.932 |      0.978 |
| 40% of units |   289.42 |     0.992 |      0.996 |   292.08 |     0.986 |      0.994 |

Once enough of the landscape is protected to approach species-level
persistence targets (30–40% of planning units), Core-Area Zonation
maintains a higher **minimum** persistence probability across all
species than ABF (`0.969` vs `0.932` at 30% of units), closely tracking
the exact MILP Rawlsian equity objective while running in milliseconds
with zero external solver dependencies.
