@testset "weak-dependency extensions: Graphs, DecisionAnalysis, ResilienceCore" begin
    # ------------------------------------------------------------------
    # 1. ConservationPlanningGraphsExt
    # ------------------------------------------------------------------
    g = Graphs.grid([3, 3])
    B_g = boundary_matrix_from_graph(g; external_boundary=0.0)
    B_ref = grid_boundary_matrix(3, 3; external_boundary=false)
    @test Matrix(B_g) == Matrix(B_ref)

    # Dendritic river DAG: 1 -> 3, 2 -> 3, 3 -> 4, 4 -> 5
    dag = Graphs.SimpleDiGraph(5)
    Graphs.add_edge!(dag, 1, 3)
    Graphs.add_edge!(dag, 2, 3)
    Graphs.add_edge!(dag, 3, 4)
    Graphs.add_edge!(dag, 4, 5)
    W_up = upstream_connectivity_matrix(dag; transitive=true, decay=0.8)
    @test W_up[1, 3] == 1.0
    @test W_up[1, 4] == 0.8
    @test isapprox(W_up[1, 5], 0.64; atol=1e-12)
    @test W_up[5, 1] == 0.0

    # Reject undirected and cyclic graphs.
    @test_throws PlanSpecificationError upstream_connectivity_matrix(g)
    cyc = Graphs.SimpleDiGraph(2)
    Graphs.add_edge!(cyc, 1, 2)
    Graphs.add_edge!(cyc, 2, 1)
    @test_throws PlanSpecificationError upstream_connectivity_matrix(cyc)

    # Connected reserve components.
    # Units 1, 2, 3 (col 1) and unit 9 (isolated corner) on 3x3 grid.
    mask = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    cc = connected_reserve_components(g, mask)
    @test cc.n_components == 2
    @test cc.component_sizes == [3, 1]
    @test cc.largest_component_fraction == 0.75
    @test cc.isolated_units == [9]

    # Shortest corridor weights.
    W_corr = shortest_corridor_weights(g; decay=0.5, max_distance=2)
    @test isapprox(W_corr[1, 2], exp(-0.5); atol=1e-12)
    @test isapprox(W_corr[1, 5], exp(-1.0); atol=1e-12)  # Manhattan distance 2
    @test W_corr[1, 9] == 0.0                           # distance 4 > max_distance 2

    # ------------------------------------------------------------------
    # 2. ConservationPlanningDecisionAnalysisExt
    # ------------------------------------------------------------------
    sc1 = [1.0 0.1; 0.8 0.3; 0.2 0.9; 0.1 0.8; 0.6 0.6]
    sc2 = [0.2 0.1; 0.9 0.4; 0.3 0.8; 0.2 0.7; 0.5 0.5]
    sc3 = [0.9 0.2; 0.2 0.8; 0.1 0.4; 0.7 0.9; 0.4 0.5]
    prob_sc = ConservationProblem([10.0, 11.0, 10.0, 11.0, 13.0], sc1;
                                  feature_names=[:spA, :spB],
                                  targets=AbsoluteTarget([1.0, 1.0]),
                                  scenarios=[sc1, sc2, sc3],
                                  scenario_names=[:cool, :moderate, :hot],
                                  scenario_weights=[0.5, 0.3, 0.2])

    sol_exp = solve_plan(prob_sc, CVaRPortfolioObjective(23.0; alpha=0.2, lambda=0.0);
                         optimizer=HiGHS.Optimizer)
    sol_cvar = solve_plan(prob_sc, CVaRPortfolioObjective(23.0; alpha=0.2, lambda=1.0);
                          optimizer=HiGHS.Optimizer)
    sol_rob = solve_plan(prob_sc, RobustMinShortfallObjective(23.0);
                         optimizer=HiGHS.Optimizer)

    dp = portfolio_decision_problem(prob_sc,
                                    [:expected => sol_exp, :cvar => sol_cvar,
                                     :robust => sol_rob])
    @test dp isa DecisionAnalysis.DecisionProblem
    @test DecisionAnalysis.first_choice(DecisionAnalysis.decide(dp,
                                                                DecisionAnalysis.MaxExpectedUtility())) in
          (:expected, :cvar, :robust)
    @test DecisionAnalysis.evpi(dp) >= -1e-12

    credal = DecisionAnalysis.CredalSet(prob_sc.scenario_names,
                                        [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5], [0.7, 0.2, 0.1]])
    dp_cred = portfolio_decision_problem(prob_sc,
                                         [:expected => sol_exp, :cvar => sol_cvar,
                                          :robust => sol_rob]; belief=credal)
    res_gm = DecisionAnalysis.decide(dp_cred, DecisionAnalysis.GammaMaximin())
    @test !isempty(res_gm.chosen)
    res_sa = DecisionAnalysis.decide(dp_cred,
                                     DecisionAnalysis.DecisionRule(DecisionAnalysis.SmoothAmbiguity(1.0)))
    @test !isempty(res_sa.chosen)
    r_evpi = DecisionAnalysis.robust_evpi(dp_cred)
    @test isfinite(r_evpi.upper)
    @test r_evpi.lower <= r_evpi.upper + 1e-12

    # Pre-acquisition survey VOI (Raymond et al. 2020 closed form: survey iff d * C * (1 - p) > M).
    # Unit 1: p=0.1, C=7146, d=0.7, M=750 -> 0.7 * 7146 * 0.9 = 4501.98 > 750 -> :survey!
    # Unit 2: p=0.9, C=2000, d=0.7, M=750 -> 0.7 * 2000 * 0.1 = 140 < 750 -> :act_now!
    p_voi = ConservationProblem([7146.0, 2000.0, 5000.0],
                                [0.10; 0.90; 0.25;;];
                                unit_names=[:p1, :p2, :p3],
                                feature_names=[:rare_frog])
    voi = parcel_survey_voi(p_voi; feature=1, survey_costs=750.0, detection_probs=0.7,
                            budget=5000.0, method=:exact)
    @test voi.choices[1] === :survey
    @test voi.choices[2] === :act_now
    @test :p1 in voi.survey_first_units
    @test :p2 in voi.act_now_units
    @test voi.selection.value >= voi.never_survey.value - 1e-12
    @test voi.selection.cost <= 5000.0 + 1e-9

    # ------------------------------------------------------------------
    # 3. ConservationPlanningResilienceCoreExt
    # ------------------------------------------------------------------
    B = grid_boundary_matrix(3, 3)
    p9 = ConservationProblem(5.0 .+ collect(1.0:9.0),
                             [1.0 0.0; 0.5 0.5; 0.0 1.0; 0.6 0.2; 0.4 0.6;
                              0.2 0.8; 0.8 0.1; 0.3 0.7; 0.1 0.9];
                             targets=RelativeTarget(0.5), boundary_matrix=B,
                             boundary_penalty=1.0)
    sol_m = solve_plan(p9, MinSetObjective(); optimizer=HiGHS.Optimizer)
    sa_m = solve_simulated_annealing(p9; iterations=1_500, restarts=3, seed=7)

    evs = ResilienceCore.derivation_events(sol_m; name=:grid_reserve)
    @test length(evs) == 1
    @test evs[1] isa ResilienceCore.DerivationEvent
    @test evs[1].verification === :checked_runtime

    ledger = ResilienceCore.derivation_ledger(sol_m; name=:grid_reserve)
    @test ledger isa ResilienceCore.ModelLedger
    ld = ResilienceCore.ledger_dict(ledger)
    @test ld["schema"] == ResilienceCore.DERIVATION_LEDGER_SCHEMA

    cb_mip = optimality_coarsening_bound(sol_m)
    @test cb_mip isa ResilienceCore.CoarseningBound
    @test cb_mip.error_bound <= 1e-6

    cb_sa = optimality_coarsening_bound(sol_m, sa_m.best)
    @test cb_sa isa ResilienceCore.CoarseningBound
    @test isapprox(cb_sa.error_bound,
                   abs(sa_m.best.objective_value - sol_m.objective_value); atol=1e-6)

    # OpenConservationRegion provenance ledger.
    reg = OpenConservationRegion(:north, p9, Dict(:south => [3, 6, 9]))
    reg_ledger = ResilienceCore.derivation_ledger(reg)
    @test reg_ledger.model_name === :north
    @test ResilienceCore.total_error_bound(reg_ledger) == 0.0
end
