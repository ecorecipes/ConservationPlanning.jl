@testset "solver-free heuristics: Simulated Annealing, Zonation, and Greedy" begin
    rng = Xoshiro(2026)
    B = grid_boundary_matrix(4, 4)
    costs = 5.0 .+ 10.0 .* rand(rng, 16)
    rep = max.(0.0, rand(rng, 16, 4) .- 0.25)
    prob = ConservationProblem(costs, rep;
                               feature_names=[:sp1, :sp2, :sp3, :sp4],
                               targets=RelativeTarget(0.35),
                               boundary_matrix=B,
                               boundary_penalty=1.5)

    # 1. Marxan-style Simulated Annealing: deterministic with seed, feasible, valid frequency.
    sa1 = solve_simulated_annealing(prob; iterations=6_000, restarts=6, seed=123)
    sa2 = solve_simulated_annealing(prob; iterations=6_000, restarts=6, seed=123)
    @test sa1 isa SimulatedAnnealingResult
    @test sa1.best.selected == sa2.best.selected
    @test sa1.selection_frequency == sa2.selection_frequency
    @test all(0.0 <= f <= 1.0 for f in sa1.selection_frequency)
    @test length(sa1.solutions) == 6
    @test all(sa1.best.targets_met)
    # Exact MILP is <= SA best objective (up to tolerance).
    sol_exact = solve_plan(prob, MinSetObjective(); optimizer=HiGHS.Optimizer)
    @test sol_exact.objective_value <= sa1.best.objective_value + 1e-6

    # SA also works on probabilistic targets and asymmetric connectivity.
    W = river_connectivity_matrix([i => i + 1 for i in 1:15], 16; transitive=false)
    p_occ = clamp.(0.1 .+ 0.5 .* rand(Xoshiro(7), 16, 2), 0.0, 0.9)
    prob_p = ConservationProblem(costs, p_occ;
                                 targets=ProbabilisticCoverageTarget(0.85),
                                 connectivity_matrix=W,
                                 connectivity_penalty=1.0)
    sa_p = solve_simulated_annealing(prob_p; iterations=4_000, restarts=4, seed=77)
    @test all(sa_p.best.targets_met)
    @test all(persistence_probability(prob_p, sa_p.best.selected) .>= 0.85 - 1e-7)

    # 2. Core-Area Zonation (CAZ and ABF) + edge penalty + locks.
    prob_locked = lock_out(lock_in(prob, [1]), [16])
    z_caz = zonation_ranking(prob_locked; rule=:caz, use_cost=true)
    z_abf = zonation_ranking(prob_locked; rule=:abf, use_cost=true, edge_penalty=0.5)
    @test z_caz isa ZonationResult
    @test z_caz.rank[16] == 1       # locked_out removed first
    @test z_caz.rank[1] == 16       # locked_in removed last (highest priority)
    @test z_caz.priority[16] == 0.0
    @test z_caz.priority[1] == 1.0
    @test sort(z_caz.removal_order) == collect(1:16)
    @test z_caz.fraction_protected[1] == 0.0
    @test z_caz.fraction_protected[end] == 1.0
    # Representation curves are monotonically non-decreasing as protected fraction grows.
    @test all(diff(z_caz.mean_representation) .>= -1e-12)
    @test all(diff(z_caz.min_representation) .>= -1e-12)
    @test all(diff(z_abf.mean_representation) .>= -1e-12)

    zp_frac = zonation_plan(prob_locked, z_caz; fraction=0.25)
    @test zp_frac.selected[1] == 1.0
    @test zp_frac.selected[16] == 0.0
    @test sum(zp_frac.selected) == 4.0

    zp_bud = zonation_plan(prob_locked, z_caz; budget=40.0)
    @test zp_bud.cost <= 40.0 + 1e-9
    @test zp_bud.selected[1] == 1.0
    @test zp_bud.selected[16] == 0.0

    # Zonation also computes exact persistence curves for ProbabilisticCoverageTarget.
    z_prob = zonation_ranking(prob_p; rule=:caz)
    @test all(diff(z_prob.min_representation) .>= -1e-12)
    @test isapprox(z_prob.feature_curves[end, :],
                   persistence_probability(prob_p, ones(16)); atol=1e-12)

    # 3. Greedy Complementarity (deterministic, probabilistic, and budget-limited).
    g_sol = solve_greedy(prob)
    @test g_sol.method === :greedy
    @test all(g_sol.targets_met)
    @test sol_exact.cost <= g_sol.cost + 1e-6 ||
          sol_exact.objective_value <= g_sol.objective_value + 1e-6

    g_prob = solve_greedy(prob_p)
    @test all(g_prob.targets_met)

    g_bud = solve_greedy(prob; budget=25.0)
    @test g_bud.cost <= 25.0 + 1e-9

    # Tables & show for heuristics.
    @test Tables.istable(ZonationResult)
    @test length(Tables.rows(z_caz)) == 16
    @test occursin("SimulatedAnnealingResult", sprint(show, sa1))
    @test occursin("ZonationResult", sprint(show, z_caz))
end
