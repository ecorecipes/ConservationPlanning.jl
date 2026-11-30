@testset "irreplaceability, Pareto frontiers, open-region gluing, and EcologicalInterfaces" begin
    # 1. Irreplaceability: unit 1 uniquely hosts feature 1 -> essential (1.0 / Inf)!
    costs = [10.0, 8.0, 9.0, 11.0, 7.0]
    rep = [1.0 0.0;
           0.0 0.6;
           0.0 0.5;
           0.0 0.4;
           0.0 0.5]
    prob = ConservationProblem(costs, rep;
                               unit_names=[:core, :s2, :s3, :s4, :s5],
                               feature_names=[:endemic, :widespread],
                               targets=AbsoluteTarget([0.8, 1.0]))

    fer = ferrier_irreplaceability(prob)
    @test fer isa FerrierResult
    @test fer.scores[1] == 1.0
    @test all(0.0 <= s <= 1.0 for s in fer.scores)
    # Unit 2 has more widespread habitat than unit 4 -> higher Ferrier score.
    @test fer.scores[2] > fer.scores[4]

    sol = solve_plan(prob, MinSetObjective(); optimizer=HiGHS.Optimizer)
    rc = replacement_cost_irreplaceability(prob, sol; optimizer=HiGHS.Optimizer)
    @test rc isa ReplacementCostResult
    @test rc.essential[1] == true
    @test isinf(rc.replacement_cost[1])
    for i in 1:5
        if sol.selected[i] < 0.5
            @test rc.replacement_cost[i] == 0.0
        end
    end

    # 2. Budget & BLM Pareto frontiers.
    B = grid_boundary_matrix(3, 3)
    rng = Xoshiro(99)
    p9 = ConservationProblem(5.0 .+ 5.0 .* rand(rng, 9), rand(rng, 9, 3);
                             targets=RelativeTarget(0.4), boundary_matrix=B)
    bf = pareto_frontier_budget(p9, [10.0, 20.0, 30.0, 45.0, 60.0];
                                optimizer=HiGHS.Optimizer,
                                objective_builder=MaxUtilityObjective)
    @test bf isa BudgetFrontier
    @test all(diff(bf.costs) .> 0.0)
    @test all(diff(bf.values) .> 0.0)

    blmf = pareto_frontier_blm(p9, [0.0, 0.5, 2.0, 6.0]; optimizer=HiGHS.Optimizer)
    @test blmf isa BLMFrontier
    @test blmf.boundary_lengths[end] <= blmf.boundary_lengths[1] + 1e-7
    @test blmf.costs[end] >= blmf.costs[1] - 1e-7
    @test any(blmf.is_pareto)

    # 3. OpenConservationRegion & port-based gluing.
    B_sub = grid_boundary_matrix(2, 2)
    p_west = ConservationProblem([5.0, 6.0, 7.0, 8.0], [1.0 0.2; 0.4 0.8; 0.3 0.5; 0.9 0.1];
                                 unit_names=[:w1, :w2, :w3, :w4],
                                 feature_names=[:f1, :f2],
                                 targets=AbsoluteTarget([1.0, 0.8]),
                                 boundary_matrix=B_sub, boundary_penalty=1.0)
    p_east = ConservationProblem([4.0, 9.0, 6.0, 5.0], [0.5 0.6; 0.7 0.2; 0.2 0.9; 0.8 0.4];
                                 unit_names=[:e1, :e2, :e3, :e4],
                                 feature_names=[:f1, :f2],
                                 targets=AbsoluteTarget([0.8, 1.0]),
                                 boundary_matrix=B_sub, boundary_penalty=1.0)
    # Column 2 of 2x2 grid is units [3, 4]; column 1 is units [1, 2].
    reg_w = OpenConservationRegion(:west, p_west,
                                   Dict(:east_edge => [3, 4], :outer => [1, 2]))
    reg_e = OpenConservationRegion(:east, p_east,
                                   Dict(:west_edge => [1, 2], :outer => [3, 4]))
    glued = glue_regions(reg_w, reg_e, :east_edge, :west_edge; edge_lengths=1.0)
    @test n_units(glued.problem) == 8
    @test !haskey(glued.ports, :east_edge)
    @test !haskey(glued.ports, :west_edge)
    @test glued.ports[:outer] == [1, 2, 7, 8]
    # Glued 2x2 + 2x2 along east/west border must match grid_boundary_matrix(2, 4) identically!
    @test Matrix(glued.problem.boundary_matrix) == Matrix(grid_boundary_matrix(2, 4))

    # 4. Summaries & Tables.jl.
    ps = plan_summary(sol)
    fs = feature_summary(sol)
    @test ps.all_targets_met == true
    @test ps.cost == sol.cost
    @test Tables.istable(FeatureSummaryTable)
    @test length(Tables.rows(fs)) == 2
    @test Tables.istable(FerrierResult)
    @test Tables.istable(ReplacementCostResult)
    @test Tables.istable(BudgetFrontier)
    @test Tables.istable(BLMFrontier)

    # 5. EcologicalInterfaces verbs & live DecisionAnalysis.outcomes integration!
    sc1 = [1.0 0.2; 0.4 0.9; 0.8 0.3; 0.1 0.8]
    sc2 = [0.6 0.1; 0.5 0.7; 0.9 0.2; 0.2 0.6]
    p_ei = ConservationProblem([10.0, 12.0, 9.0, 11.0], sc1;
                               targets=AbsoluteTarget([1.0, 1.0]),
                               scenarios=[sc1, sc2],
                               scenario_names=[:base, :dry],
                               scenario_weights=[0.6, 0.4])
    sol_a = solve_plan(p_ei, MinSetObjective(); optimizer=HiGHS.Optimizer)
    act_a = ReservePlanAction(:minset, sol_a)
    act_b = ReservePlanAction(:protect_all, ones(4))

    @test parameter_draws(p_ei) == (; scenario=[:base, :dry])
    @test draw_weights(p_ei) == [0.6, 0.4]

    sim_dry = simulate(apply_action(with_parameters(p_ei, :dry), act_a))
    out_dry = outcome(sim_dry)
    @test out_dry.cost == sol_a.cost
    @test isfinite(out_dry.weighted_shortfall)

    # Live DecisionAnalysis.outcomes call via EcologicalInterfaces!
    ot = DecisionAnalysis.outcomes(p_ei,
                                   [:baseline => no_intervention, :minset => act_a,
                                    :all => act_b],
                                   parameter_draws(p_ei);
                                   replicates=1, seed=1)
    @test ot isa DecisionAnalysis.OutcomeTable
    pt = DecisionAnalysis.payoff_table(ot,
                                       DecisionAnalysis.FunctionUtility(o -> -o.weighted_shortfall))
    @test size(pt.Q) == (3, 2)
    @test pt.Q[3, 1] >= pt.Q[1, 1]  # protect_all has less shortfall than no_intervention
end
