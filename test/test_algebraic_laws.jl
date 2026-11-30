@testset "algebraic laws, exact equivalences, and ecosystem parity" begin
    # ------------------------------------------------------------------
    # Law 1: Strict associativity of `glue_regions`
    # ------------------------------------------------------------------
    B2 = grid_boundary_matrix(2, 2)
    rng = Xoshiro(31415)
    regA = OpenConservationRegion(:A,
                                  ConservationProblem(rand(rng, 4) .+ 1.0, rand(rng, 4, 2);
                                                      unit_names=[:a1, :a2, :a3, :a4],
                                                      feature_names=[:f1, :f2],
                                                      targets=AbsoluteTarget([0.5, 0.5]),
                                                      boundary_matrix=B2,
                                                      boundary_penalty=1.0),
                                  Dict(:east => [3, 4], :north => [1, 3]))
    regB = OpenConservationRegion(:B,
                                  ConservationProblem(rand(rng, 4) .+ 1.0, rand(rng, 4, 2);
                                                      unit_names=[:b1, :b2, :b3, :b4],
                                                      feature_names=[:f1, :f2],
                                                      targets=AbsoluteTarget([0.4, 0.6]),
                                                      boundary_matrix=B2,
                                                      boundary_penalty=1.0),
                                  Dict(:west => [1, 2], :east => [3, 4], :north => [1, 3]))
    regC = OpenConservationRegion(:C,
                                  ConservationProblem(rand(rng, 4) .+ 1.0, rand(rng, 4, 2);
                                                      unit_names=[:c1, :c2, :c3, :c4],
                                                      feature_names=[:f1, :f2],
                                                      targets=AbsoluteTarget([0.3, 0.7]),
                                                      boundary_matrix=B2,
                                                      boundary_penalty=1.0),
                                  Dict(:west => [1, 2], :north => [1, 3]))

    eAB = [(:a3, :b1, 1.0), (:a4, :b2, 1.0)]
    eBC = [(:b3, :c1, 1.0), (:b4, :c2, 1.0)]
    left_assoc = glue_regions(glue_regions(regA, regB, eAB), regC, eBC; name=:ABC)
    right_assoc = glue_regions(regA, glue_regions(regB, regC, eBC), eAB; name=:ABC)

    @test left_assoc.problem.unit_names == right_assoc.problem.unit_names
    @test left_assoc.problem.costs == right_assoc.problem.costs
    @test Matrix(left_assoc.problem.representation) ==
          Matrix(right_assoc.problem.representation)
    @test Matrix(left_assoc.problem.boundary_matrix) ==
          Matrix(right_assoc.problem.boundary_matrix)
    @test isapprox(resolve_targets(left_assoc.problem),
                   resolve_targets(right_assoc.problem); atol=1e-12)
    @test left_assoc.ports[:north] == right_assoc.ports[:north]
    @test Matrix(left_assoc.problem.boundary_matrix) == Matrix(grid_boundary_matrix(2, 6))

    # ------------------------------------------------------------------
    # Law 2: Exact boundary-length additivity across 100 random plans
    #   B_glued(x1 ∪ x2) = B1(x1) + B2(x2) - 2 ∑_{(i,k) ∈ shared} b_{ik} x_{1,i} x_{2,k}
    # ------------------------------------------------------------------
    ab_glued = glue_regions(regA, regB, eAB)
    for _ in 1:100
        x1 = Float64.(rand(rng, Bool, 4))
        x2 = Float64.(rand(rng, Bool, 4))
        x12 = vcat(x1, x2)
        b_glued = boundary_length(ab_glued.problem, x12)
        b_rhs = boundary_length(regA.problem, x1) + boundary_length(regB.problem, x2) -
                2.0 * (1.0 * x1[3] * x2[1] + 1.0 * x1[4] * x2[2])
        @test isapprox(b_glued, b_rhs; atol=1e-12)
    end

    # ------------------------------------------------------------------
    # Law 3: Tropical convolution of regional Pareto frontiers matches exact global MILP
    # ------------------------------------------------------------------
    p_r1 = ConservationProblem([2.0, 3.0, 5.0, 4.0],
                               [1.5 0.5; 2.0 1.2; 3.5 2.0; 1.8 2.2];
                               unit_names=[:r1_1, :r1_2, :r1_3, :r1_4],
                               feature_names=[:s1, :s2])
    p_r2 = ConservationProblem([1.0, 4.0, 3.0, 6.0],
                               [0.9 0.4; 2.8 1.6; 1.5 2.1; 4.2 3.1];
                               unit_names=[:r2_1, :r2_2, :r2_3, :r2_4],
                               feature_names=[:s1, :s2])
    reg1 = OpenConservationRegion(:R1, p_r1)
    reg2 = OpenConservationRegion(:R2, p_r2)
    global_reg = glue_regions(reg1, reg2, Tuple{Int,Int,Float64}[])

    # Every integer budget is reachable since costs are exact integers.
    b1 = collect(0.0:1.0:sum(p_r1.costs))
    b2 = collect(0.0:1.0:sum(p_r2.costs))
    b_all = collect(0.0:1.0:(sum(p_r1.costs) + sum(p_r2.costs)))

    F1 = pareto_frontier_budget(p_r1, b1; optimizer=HiGHS.Optimizer,
                                objective_builder=MaxUtilityObjective)
    F2 = pareto_frontier_budget(p_r2, b2; optimizer=HiGHS.Optimizer,
                                objective_builder=MaxUtilityObjective)
    F_conv = convolve_pareto_frontiers(F1, F2)
    F_glob = pareto_frontier_budget(global_reg.problem, b_all; optimizer=HiGHS.Optimizer,
                                    objective_builder=MaxUtilityObjective)

    @test length(F_conv.costs) == length(F_glob.costs)
    @test isapprox(F_conv.costs, F_glob.costs; atol=1e-7)
    @test isapprox(F_conv.values, F_glob.values; atol=1e-7)

    # ------------------------------------------------------------------
    # Law 4: Exact equivalence of :simple vs :knapsack Beyer boundary linearizations
    # ------------------------------------------------------------------
    B4 = grid_boundary_matrix(3, 3)
    for trial in 1:5
        rt = Xoshiro(100 + trial)
        c = 5.0 .+ 10.0 .* rand(rt, 9)
        R = rand(rt, 9, 3)
        blm = 0.5 * trial
        pt = ConservationProblem(c, R; targets=RelativeTarget(0.4),
                                 boundary_matrix=B4, boundary_penalty=blm)
        s_simple = solve_plan(pt, MinSetObjective(); optimizer=HiGHS.Optimizer,
                              boundary_formulation=:simple)
        s_knap = solve_plan(pt, MinSetObjective(); optimizer=HiGHS.Optimizer,
                            boundary_formulation=:knapsack)
        @test isapprox(s_simple.objective_value, s_knap.objective_value; atol=1e-6)
        @test all(s_simple.targets_met) && all(s_knap.targets_met)
    end

    # Multi-zone :simple vs :knapsack equivalence as well.
    C_z = [8.0 3.0; 11.0 4.5; 9.0 4.0; 10.0 3.5; 7.0 3.0; 12.0 5.0]
    R_z = zeros(6, 2, 2)
    R_z[:, :, 1] = [0.9 0.2; 0.3 0.8; 0.7 0.5; 0.2 0.9; 0.6 0.4; 0.4 0.7]
    R_z[:, :, 2] = [0.4 0.1; 0.1 0.4; 0.3 0.2; 0.1 0.5; 0.3 0.2; 0.2 0.3]
    zs = ZoneSpec([:core, :buffer], C_z, R_z; zone_boundary=[1.0 0.4; 0.4 1.0])
    mz = ConservationProblem(zs; boundary_matrix=grid_boundary_matrix(2, 3),
                             boundary_penalty=1.5, targets=AbsoluteTarget([1.6, 1.6]))
    mz_simple = solve_plan(mz, MinSetObjective(); optimizer=HiGHS.Optimizer,
                           boundary_formulation=:simple)
    mz_knap = solve_plan(mz, MinSetObjective(); optimizer=HiGHS.Optimizer,
                         boundary_formulation=:knapsack)
    @test isapprox(mz_simple.objective_value, mz_knap.objective_value; atol=1e-6)

    # ------------------------------------------------------------------
    # Law 5: Exact log-linearized probabilistic coverage verified vs exhaustive brute force
    # ------------------------------------------------------------------
    rng_p = Xoshiro(777)
    N_p = 10
    c_p = 3.0 .+ 7.0 .* rand(rng_p, N_p)
    P_occ = 0.05 .+ 0.55 .* rand(rng_p, N_p, 3)
    T_p = [0.80, 0.85, 0.75]
    prob_p = ConservationProblem(c_p, P_occ; targets=ProbabilisticCoverageTarget(T_p))
    sol_p = solve_plan(prob_p, MinSetObjective(); optimizer=HiGHS.Optimizer)

    # Exhaustive brute-force oracle over all 2^10 = 1024 subsets!
    best_bf_cost = Inf
    for mask in 0:(2 ^ N_p - 1)
        x = Float64[(mask >> (i - 1)) & 1 for i in 1:N_p]
        pers = persistence_probability(prob_p, x)
        if all(pers[j] >= T_p[j] - 1e-12 for j in 1:3)
            cst = dot(c_p, x)
            cst < best_bf_cost && (best_bf_cost = cst)
        end
    end
    @test isapprox(sol_p.cost, best_bf_cost; atol=1e-6)
    @test all(persistence_probability(prob_p, sol_p.selected) .>= T_p .- 1e-7)

    # ------------------------------------------------------------------
    # Law 6: Exact DecisionAnalysis parity (Expectation, CVaR, WorstCase)
    # ------------------------------------------------------------------
    sc1 = [1.0 0.2; 0.7 0.5; 0.2 0.9; 0.3 0.7; 0.6 0.4]
    sc2 = [0.3 0.2; 0.8 0.3; 0.2 0.7; 0.4 0.8; 0.5 0.5]
    sc3 = [0.8 0.1; 0.2 0.9; 0.4 0.3; 0.8 0.6; 0.2 0.7]
    sc4 = [0.5 0.4; 0.5 0.5; 0.6 0.2; 0.2 0.9; 0.7 0.3]
    p_sc = ConservationProblem([8.0, 9.0, 7.0, 10.0, 8.5], sc1;
                               targets=AbsoluteTarget([1.1, 1.1]),
                               scenarios=[sc1, sc2, sc3, sc4],
                               scenario_names=[:s1, :s2, :s3, :s4],
                               scenario_weights=[0.4, 0.3, 0.2, 0.1])
    B_sc = 20.0
    sol_exp = solve_plan(p_sc, CVaRPortfolioObjective(B_sc; alpha=0.25, lambda=0.0);
                         optimizer=HiGHS.Optimizer)
    sol_cvar = solve_plan(p_sc, CVaRPortfolioObjective(B_sc; alpha=0.25, lambda=1.0);
                          optimizer=HiGHS.Optimizer)
    sol_tail = solve_plan(p_sc, CVaRPortfolioObjective(B_sc; alpha=0.05, lambda=1.0);
                          optimizer=HiGHS.Optimizer)
    sol_rob = solve_plan(p_sc, RobustMinShortfallObjective(B_sc);
                         optimizer=HiGHS.Optimizer)

    # As α <= min_s p_s (0.05 <= 0.10) with λ = 1, CVaR_α == worst-case shortfall!
    @test isapprox(sol_tail.objective_value, sol_rob.objective_value; atol=1e-6)

    dp = portfolio_decision_problem(p_sc,
                                    [:exp => sol_exp, :cvar => sol_cvar,
                                     :rob => sol_rob])
    exp_vals = DecisionAnalysis.aggregate(DecisionAnalysis.Expectation(), dp)
    cvar_vals = DecisionAnalysis.aggregate(DecisionAnalysis.CVaR(0.25), dp)
    wc_vals = DecisionAnalysis.aggregate(DecisionAnalysis.WorstCase(), dp)

    @test isapprox(-exp_vals[1], sol_exp.objective_value; atol=1e-6)
    @test isapprox(-cvar_vals[2], sol_cvar.objective_value; atol=1e-6)
    @test isapprox(-wc_vals[3], sol_rob.objective_value; atol=1e-6)

    # ------------------------------------------------------------------
    # Law 7: ResilienceCore CoarseningBound parity & triangle inequality
    # ------------------------------------------------------------------
    cb1 = ResilienceCore.coarsening_bound(sol_p; fine_model=:exact_opt,
                                          coarse_model=:milp_sol, metric=:l1)
    g_p = solve_greedy(prob_p)
    cb2 = ResilienceCore.coarsening_bound(sol_p, g_p; fine_model=:milp_sol,
                                          coarse_model=:greedy_sol, metric=:l1)
    cb_chain = ResilienceCore.compose_bounds(cb1, cb2)
    @test isapprox(cb_chain.error_bound, cb1.error_bound + cb2.error_bound; atol=1e-12)
    @test isapprox(ResilienceCore.total_error_bound(ResilienceCore.derivation_ledger(cb_chain)),
                   cb_chain.error_bound; atol=1e-12)

    # ------------------------------------------------------------------
    # Law 8: ADR 0009 hygiene — zero Catlab / GATlab / ACSets in Project.toml
    # ------------------------------------------------------------------
    proj_text = read(joinpath(pkgdir(ConservationPlanning), "Project.toml"), String)
    for forbidden in ("Catlab", "GATlab", "ACSets")
        @test !occursin(forbidden, proj_text)
    end
end
