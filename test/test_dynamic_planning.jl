# Tests for multi-period dynamic reserve & staged-intervention scheduling
# (`src/dynamic_planning.jl`).

@testset "Multi-period dynamic reserve and staged-intervention scheduling" begin
    costs = Float64[4.0, 5.0, 6.0, 3.0, 7.0, 4.5]
    R = Float64[
        3.0 1.0 0.0;
        1.0 4.0 1.0;
        0.0 2.0 5.0;
        2.0 1.0 2.0;
        4.0 3.0 1.0;
        1.0 2.0 4.0
    ]
    B = grid_boundary_matrix(2, 3)
    W = river_connectivity_matrix([(1, 2), (2, 3), (4, 5), (5, 6)], 6)

    @testset "single-period exact equivalence with static solve_plan" begin
        prob = ConservationProblem(
            costs, R;
            targets = RelativeTarget(0.55),
            boundary_matrix = B,
            boundary_penalty = 0.25,
            connectivity_matrix = W,
            connectivity_penalty = 0.15
        )
        dprob = DynamicConservationProblem(prob, 1; period_budgets = [100.0])
        @test n_periods(dprob) == 1
        @test n_units(dprob) == 6
        @test n_features(dprob) == 3

        for obj in (
                MinSetObjective(),
                MaxUtilityObjective(15.0),
                MaxCoverageObjective(15.0; mode = :capped),
                MaxCoverageObjective(15.0; mode = :features),
                MaxCoverageObjective(15.0; mode = :uncapped),
                MinShortfallObjective(15.0; relative = true),
                MinShortfallObjective(15.0; relative = false),
                MinLargestShortfallObjective(15.0; relative = true),
            )
            for bform in (:simple, :knapsack)
                s_static = solve_plan(
                    prob, obj; optimizer = HiGHS.Optimizer, boundary_formulation = bform
                )
                s_dyn = solve_dynamic_plan(
                    dprob, obj, HiGHS.Optimizer; boundary_formulation = bform
                )
                @test s_dyn.status === :optimal
                @test isapprox(s_dyn.objective_value, s_static.objective_value; atol = 1.0e-6)
                @test s_dyn.cumulative_selected == s_dyn.schedule
                @test isapprox(s_dyn.total_cost, s_dyn.discounted_cost; atol = 1.0e-12)
            end
        end

        # Scenario-ensemble CVaR & Robust equivalence at T = 1
        scs = clayton_tail_scenarios(R, 2.0, 12; rng = Xoshiro(42))
        prob_sc = with_scenarios(prob, scs)
        dprob_sc = DynamicConservationProblem(prob_sc, 1; period_budgets = [100.0])
        for obj in (
                CVaRPortfolioObjective(15.0; alpha = 0.25, lambda = 0.6),
                RobustMinShortfallObjective(15.0),
            )
            s_st = solve_plan(prob_sc, obj; optimizer = HiGHS.Optimizer)
            s_dy = solve_dynamic_plan(dprob_sc, obj; optimizer = HiGHS.Optimizer)
            @test isapprox(s_dy.objective_value, s_st.objective_value; atol = 1.0e-6)
        end

        # ProbabilisticCoverageTarget equivalence at T = 1
        P_occ = clamp.(R ./ 6.0, 0.0, 0.95)
        prob_p = ConservationProblem(
            costs, P_occ; targets = ProbabilisticCoverageTarget(0.7)
        )
        dprob_p = DynamicConservationProblem(prob_p, 1; period_budgets = [100.0])
        sp_st = solve_plan(prob_p, MinSetObjective(); optimizer = HiGHS.Optimizer)
        sp_dy = solve_dynamic_plan(dprob_p, MinSetObjective(), HiGHS.Optimizer)
        @test isapprox(sp_dy.objective_value, sp_st.objective_value; atol = 1.0e-6)
        @test all(sp_dy.final_targets_met)
    end

    @testset "per-period budgets and irreversible cumulative activation" begin
        prob = ConservationProblem(costs, R; targets = RelativeTarget(0.6))
        budgets = Float64[8.0, 8.0, 8.0]
        dprob = DynamicConservationProblem(prob, 3; period_budgets = budgets)
        sol = solve_dynamic_plan(dprob, MinSetObjective(), HiGHS.Optimizer)

        @test sol.status === :optimal
        @test all(sol.final_targets_met)
        # Per-period budget caps respected
        for t in 1:3
            @test sol.period_costs[t] <= budgets[t] + 1.0e-7
        end
        # Each unit activated at most once and cumulative selection is non-decreasing
        for i in 1:6
            @test sum(sol.schedule[i, :]) <= 1.0 + 1.0e-9
            @test sol.cumulative_selected[i, 1] <= sol.cumulative_selected[i, 2] + 1.0e-9
            @test sol.cumulative_selected[i, 2] <= sol.cumulative_selected[i, 3] + 1.0e-9
        end
        @test isapprox(sum(sol.period_costs), sol.total_cost; atol = 1.0e-9)
        @test isapprox(sol.period_representation[:, 3], R' * sol.cumulative_selected[:, 3]; atol = 1.0e-9)
    end

    @testset "prerequisite constraints (lag 0 and lag 1 chains)" begin
        # Unit 3 has very high value but requires 1 => 2 => 3 in sequence
        c_p = Float64[3.0, 3.0, 3.0, 3.0]
        R_p = Float64[
            1.0 0.0;
            1.0 0.0;
            10.0 10.0;
            2.0 2.0
        ]
        prob_p = ConservationProblem(c_p, R_p)

        # lag = 1: unit 1 must activate by t=1, unit 2 by t=2, unit 3 cannot activate until t=3
        dprob_lag1 = DynamicConservationProblem(
            prob_p, 3;
            period_budgets = [4.0, 4.0, 4.0],
            prerequisites = [1 => 2, 2 => 3],
            prerequisite_lag = 1
        )
        sol_lag1 = solve_dynamic_plan(
            dprob_lag1, MaxUtilityObjective(12.0), HiGHS.Optimizer
        )
        @test sol_lag1.status === :optimal
        @test sol_lag1.cumulative_selected[1, 1] == 1.0
        @test sol_lag1.cumulative_selected[2, 1] == 0.0
        @test sol_lag1.cumulative_selected[2, 2] == 1.0
        @test sol_lag1.cumulative_selected[3, 1] == 0.0
        @test sol_lag1.cumulative_selected[3, 2] == 0.0
        @test sol_lag1.cumulative_selected[3, 3] == 1.0

        # lag = 0 with large period-1 budget allows activating 1, 2, 3 together in period 1
        dprob_lag0 = DynamicConservationProblem(
            prob_p, 2;
            period_budgets = [10.0, 10.0],
            prerequisites = [1 => 2, 2 => 3],
            prerequisite_lag = 0
        )
        sol_lag0 = solve_dynamic_plan(
            dprob_lag0, MaxUtilityObjective(12.0), HiGHS.Optimizer
        )
        @test sol_lag0.cumulative_selected[1, 1] == 1.0
        @test sol_lag0.cumulative_selected[2, 1] == 1.0
        @test sol_lag0.cumulative_selected[3, 1] == 1.0
    end

    @testset "habitat loss probabilities prioritise high-threat units early" begin
        # Two identical-cost, identical-value parcels; only enough budget for 1 per period.
        # Parcel 1 faces 50% per-period loss; Parcel 2 faces 0% loss.
        # Optimal dynamic schedule MUST protect Parcel 1 in period 1 and Parcel 2 in period 2.
        c_loss = Float64[5.0, 5.0]
        R_loss = Float64[10.0 10.0; 10.0 10.0]
        prob_loss = ConservationProblem(c_loss, R_loss)
        dprob_loss = DynamicConservationProblem(
            prob_loss, 2;
            period_budgets = [5.0, 5.0],
            loss_probabilities = [0.5, 0.0]
        )
        sol_loss = solve_dynamic_plan(
            dprob_loss, MaxUtilityObjective(10.0), HiGHS.Optimizer
        )
        @test sol_loss.schedule[1, 1] == 1.0
        @test sol_loss.schedule[2, 2] == 1.0
        # Zero loss suffered: effective survival is 1.0 for both parcels by period 2
        @test isapprox(sol_loss.effective_selected[:, 2], [1.0, 1.0]; atol = 1.0e-9)

        # Time-varying loss matrix: reverse threat to parcel 2
        L_mat = Float64[0.0 0.0; 0.6 0.0]
        dprob_loss2 = DynamicConservationProblem(
            prob_loss, 2;
            period_budgets = [5.0, 5.0],
            loss_probabilities = L_mat
        )
        sol_loss2 = solve_dynamic_plan(
            dprob_loss2, MaxUtilityObjective(10.0), HiGHS.Optimizer
        )
        @test sol_loss2.schedule[2, 1] == 1.0
        @test sol_loss2.schedule[1, 2] == 1.0
    end

    @testset "discounting, reversible decisions, and locked units" begin
        # With discount_factor < 1 and no habitat loss, MinSetObjective defers spending to period T
        c_d = Float64[5.0, 5.0]
        R_d = Float64[1.0; 1.0;;]
        prob_d = ConservationProblem(c_d, R_d; targets = AbsoluteTarget(1.0))
        dprob_d = DynamicConservationProblem(
            prob_d, 3; period_budgets = [10.0, 10.0, 10.0], discount_factor = 0.8
        )
        sol_d = solve_dynamic_plan(dprob_d, MinSetObjective(), HiGHS.Optimizer)
        @test sol_d.period_costs[1] == 0.0
        @test sol_d.period_costs[2] == 0.0
        @test sol_d.period_costs[3] == 5.0
        @test isapprox(sol_d.discounted_cost, 5.0 * 0.8^2; atol = 1.0e-9)

        # Reversible interventions (irreversible = false) incur cost every active period
        prob_rev = ConservationProblem(Float64[4.0, 4.0], Float64[5.0; 2.0;;])
        dprob_rev = DynamicConservationProblem(
            prob_rev, 3; period_budgets = [4.0, 4.0, 4.0], irreversible = false
        )
        sol_rev = solve_dynamic_plan(
            dprob_rev, MaxUtilityObjective(12.0), HiGHS.Optimizer
        )
        @test sol_rev.schedule[1, :] == [1.0, 1.0, 1.0]
        @test sol_rev.total_cost == 12.0
        @test isapprox(sol_rev.objective_value, 15.0; atol = 1.0e-7)

        # Locked-in and locked-out status honoured; infeasible plan throws InfeasiblePlanError
        prob_lk = lock_out(lock_in(prob_d, [1]), [2])
        dprob_lk = DynamicConservationProblem(prob_lk, 2; period_budgets = [5.0, 5.0])
        sol_lk = solve_dynamic_plan(dprob_lk, MinSetObjective(), HiGHS.Optimizer)
        @test sol_lk.schedule[1, 1] == 1.0
        @test sum(sol_lk.schedule[2, :]) == 0.0

        dprob_inf = DynamicConservationProblem(prob_d, 2; period_budgets = [1.0, 1.0])
        @test_throws InfeasiblePlanError solve_dynamic_plan(
            dprob_inf, MinSetObjective(), HiGHS.Optimizer
        )
    end

    @testset "dynamic CVaR with Clayton tail shocks, LP relaxation, and Base.show" begin
        prob = ConservationProblem(costs, R; targets = RelativeTarget(0.6))
        scs = clayton_tail_scenarios(R, 3.0, 15; rng = Xoshiro(2026))
        prob_sc = with_scenarios(prob, scs)
        dprob = DynamicConservationProblem(
            prob_sc, 3;
            period_budgets = [9.0, 9.0, 9.0],
            discount_factor = 0.95,
            prerequisites = [1 => 2],
            loss_probabilities = [0.1, 0.05, 0.2, 0.0, 0.15, 0.05]
        )
        obj = CVaRPortfolioObjective(22.0; alpha = 0.2, lambda = 0.7)
        dprog = build_dynamic_program(dprob, obj; evaluation_mode = :cumulative)
        sol_milp = solve_dynamic_plan(dprog, HiGHS.Optimizer)
        sol_lp = solve_dynamic_plan(
            dprob, obj, HiGHS.Optimizer; decision_type = :proportion
        )
        @test sol_milp.status === :optimal
        @test sol_lp.status === :optimal
        @test sol_lp.objective_value <= sol_milp.objective_value + 1.0e-6

        # Plain-text show methods
        @test occursin("DynamicConservationProblem", sprint(show, dprob))
        @test occursin("DynamicConservationProgram", sprint(show, dprog))
        @test occursin("DynamicConservationSolution", sprint(show, sol_milp))
    end

    @testset "validation errors" begin
        prob = ConservationProblem(costs, R)
        @test_throws ArgumentError DynamicConservationProblem(prob, 0; period_budgets = Float64[])
        @test_throws PlanSpecificationError DynamicConservationProblem(prob, 2; period_budgets = [5.0])
        @test_throws ArgumentError DynamicConservationProblem(prob, 2; period_budgets = [-1.0, 5.0])
        @test_throws ArgumentError DynamicConservationProblem(prob, 2; period_budgets = 5.0, discount_factor = 0.0)
        @test_throws ArgumentError DynamicConservationProblem(prob, 2; period_budgets = 5.0, discount_factor = 1.5)
        @test_throws PlanSpecificationError DynamicConservationProblem(prob, 2; period_budgets = 5.0, prerequisites = [1 => 1])
        @test_throws ArgumentError DynamicConservationProblem(prob, 2; period_budgets = 5.0, prerequisites = [1 => 99])
        @test_throws ArgumentError DynamicConservationProblem(prob, 2; period_budgets = 5.0, prerequisite_lag = -1)
        @test_throws ArgumentError DynamicConservationProblem(prob, 2; period_budgets = 5.0, loss_probabilities = fill(1.5, 6))
        @test_throws PlanSpecificationError DynamicConservationProblem(prob, 2; period_budgets = 5.0, loss_probabilities = [0.1, 0.2])
        dprob = DynamicConservationProblem(prob, 2; period_budgets = [5.0, 5.0])
        @test_throws PlanSpecificationError build_dynamic_program(dprob, MinSetObjective())
        @test_throws ArgumentError build_dynamic_program(dprob, MaxUtilityObjective(10.0); evaluation_mode = :bad)
    end
end
