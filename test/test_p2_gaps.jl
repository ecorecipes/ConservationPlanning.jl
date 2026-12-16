# Tests for Priority 2 gaps in ConservationPlanning.jl:
# 1. SignedConnectivityPenalty (beneficial corridors + negative containment/spillover penalties)
# 2. jurisdictional_region_game (K >= 2 jurisdictions, unilateral vs Nash vs coordinated, PoA)

@testset "Priority 2: SignedConnectivityPenalty & Jurisdictional Region Games" begin
    # ------------------------------------------------------------------
    # 1. SignedConnectivityPenalty
    # ------------------------------------------------------------------
    @testset "SignedConnectivityPenalty — evaluation, MILP containment & rescue" begin
        # 4 planning units:
        # Unit 1: focal-managed source (locked in, carries feature 1 only)
        # Unit 2: native refuge CONNECTED to unit 1 via negative spillover corridor (-5.0)
        # Unit 3: isolated native refuge (no corridor to unit 1, same cost & feature 2)
        # Unit 4: downstream native unit with beneficial rescue corridor from unit 3 (+4.0)
        costs = [1.0, 2.0, 2.0, 2.0]
        rep = [
            1.0 0.0;
            0.0 1.0;
            0.0 1.0;
            0.0 0.5
        ]
        W_signed = [
            0.0 -5.0  0.0  0.0;
            0.0  0.0  0.0  0.0;
            0.0  0.0  0.0  4.0;
            0.0  0.0  0.0  0.0
        ]
        scp = SignedConnectivityPenalty(W_signed; positive_penalty = 1.0, negative_penalty = 1.0)
        @test scp isa SignedConnectivityPenalty

        # Exact component decomposition checks
        c_spill = signed_connectivity_components(scp, [1.0, 1.0, 0.0, 0.0])
        @test c_spill.positive ≈ 0.0 atol = 1.0e-12
        @test c_spill.negative ≈ 5.0 atol = 1.0e-12
        @test c_spill.total ≈ 5.0 atol = 1.0e-12
        @test connectivity_penalty_value(scp, [1.0, 1.0, 0.0, 0.0]) ≈ 5.0 atol = 1.0e-12

        c_safe = signed_connectivity_components(scp, [1.0, 0.0, 1.0, 0.0])
        @test c_safe.positive ≈ 0.0 atol = 1.0e-12
        @test c_safe.negative ≈ 0.0 atol = 1.0e-12
        @test c_safe.total ≈ 0.0 atol = 1.0e-12

        # Selecting downstream unit 4 without upstream source 3 incurs positive penalty 4.0
        c_broken = signed_connectivity_components(scp, [1.0, 0.0, 0.0, 1.0])
        @test c_broken.positive ≈ 4.0 atol = 1.0e-12
        @test c_broken.negative ≈ 0.0 atol = 1.0e-12
        @test c_broken.total ≈ 4.0 atol = 1.0e-12

        # Selecting both 3 and 4 clears positive penalty and avoids spillover on 2
        c_pair = signed_connectivity_components(scp, [1.0, 0.0, 1.0, 1.0])
        @test c_pair.total ≈ 0.0 atol = 1.0e-12

        # MILP MinSetObjective: must avoid spillover-exposed refuge 2 and pick isolated refuge 3
        prob = ConservationProblem(
            costs, rep;
            status = [:locked_in, :available, :available, :available],
            targets = AbsoluteTarget([1.0, 1.0])
        )
        prob_signed = with_connectivity_penalty(prob, scp)
        sol = solve_plan(prob_signed, MinSetObjective(); optimizer = HiGHS.Optimizer, silent = true)
        @test sol.status === :optimal
        @test sol.selected ≈ [1.0, 0.0, 1.0, 0.0] atol = 1.0e-6
        @test sol.connectivity_penalty ≈ 0.0 atol = 1.0e-8
        @test sol.objective_value ≈ sol.cost + prob_signed.connectivity_penalty * sol.connectivity_penalty atol = 1.0e-8

        # Even if unit 2 is slightly cheaper than unit 3, strong containment penalty still chooses 3!
        prob_cheap2 = ConservationProblem(
            [1.0, 1.5, 2.0, 2.0], rep;
            status = [:locked_in, :available, :available, :available],
            targets = AbsoluteTarget([1.0, 1.0]),
            signed_connectivity = scp
        )
        sol_contain = solve_plan(prob_cheap2, MinSetObjective(); optimizer = HiGHS.Optimizer, silent = true)
        @test sol_contain.selected ≈ [1.0, 0.0, 1.0, 0.0] atol = 1.0e-6
        @test sol_contain.objective_value ≈ 3.0 atol = 1.0e-8

        # Flipping corridor (1, 2) to beneficial symmetric positive weight selects 2 over 3
        W_pos_sym = [0.0 5.0 0.0 0.0; 5.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]
        scp_sym = SignedConnectivityPenalty(
            W_pos_sym, zeros(4, 4);
            positive_penalty = 1.0, negative_penalty = 0.0, asymmetric_positive = false
        )
        prob_sym = with_connectivity_penalty(prob, scp_sym)
        sol_sym = solve_plan(prob_sym, MinSetObjective(); optimizer = HiGHS.Optimizer, silent = true)
        @test sol_sym.selected ≈ [1.0, 1.0, 0.0, 0.0] atol = 1.0e-6
        @test sol_sym.connectivity_penalty ≈ 0.0 atol = 1.0e-8

        # MaxUtilityObjective with signed connectivity penalty (budget allows 2 units beyond locked 1)
        prob_max = with_connectivity_penalty(
            ConservationProblem(
                [1.0, 1.0, 1.0, 1.0], [1.0; 3.0; 2.5; 2.0;;];
                status = [:locked_in, :available, :available, :available]
            ),
            SignedConnectivityPenalty(
                [0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 2.0; 0.0 0.0 0.0 0.0],
                [0.0 4.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0];
                positive_penalty = 1.0, negative_penalty = 1.0
            )
        )
        sol_max = solve_plan(
            prob_max, MaxUtilityObjective(3.0);
            optimizer = HiGHS.Optimizer, silent = true
        )
        @test sol_max.status === :optimal
        # Picking unit 2 gives utility 3 - 4 = -1, whereas units 3 & 4 give utility 2.5 + 2.0 = 4.5!
        @test sol_max.selected ≈ [1.0, 0.0, 1.0, 1.0] atol = 1.0e-6
        @test sol_max.objective_value ≈ 5.5 atol = 1.0e-8

        # Simulated annealing matches exact containment behaviour on signed problem
        sa = solve_simulated_annealing(prob_cheap2; iterations = 2000, restarts = 5, seed = 7)
        @test sa.best.selected ≈ [1.0, 0.0, 1.0, 0.0] atol = 1.0e-6
        @test sa.best.connectivity_penalty ≈ 0.0 atol = 1.0e-8

        # Validation errors
        @test_throws PlanSpecificationError SignedConnectivityPenalty(ones(2, 3), ones(2, 3))
        @test_throws PlanSpecificationError SignedConnectivityPenalty(ones(2, 2), ones(3, 3))
        @test_throws ArgumentError SignedConnectivityPenalty(ones(2, 2), zeros(2, 2); positive_penalty = -1.0)
    end

    # ------------------------------------------------------------------
    # 2. jurisdictional_region_game
    # ------------------------------------------------------------------
    @testset "jurisdictional_region_game — baseline, shared-pool PoA & K >= 3" begin
        # (a) Zero-externality baseline: unilateral == Nash == coordinated, PoA == 1.0
        prob_base = ConservationProblem(
            [1.0, 2.0, 1.0, 2.0],
            [3.0; 2.0; 3.0; 2.0;;]
        )
        g_zero = jurisdictional_region_game(
            prob_base, [:North, :North, :South, :South];
            budgets = [1.5, 1.5], optimizer = HiGHS.Optimizer
        )
        @test g_zero isa JurisdictionalGameResult
        @test g_zero.n_jurisdictions == 2
        @test g_zero.jurisdiction_names == [:North, :South]
        @test g_zero.unilateral_selection ≈ g_zero.coordinated_selection atol = 1.0e-8
        @test g_zero.nash_selection ≈ g_zero.coordinated_selection atol = 1.0e-8
        @test g_zero.coordination_gap ≈ 0.0 atol = 1.0e-10
        @test g_zero.price_of_anarchy ≈ 1.0 atol = 1.0e-10
        @test g_zero.nash_converged

        # (b) Transboundary shared-pool free-riding game (K = 2, finite PoA > 1):
        # Each jurisdiction has 1 locally profitable core site (v = 3, c = 1) and
        # 1 watershed site (v = 1, c = 1.4 -> locally -0.4, but shared_pool_benefit = 1.2
        # adds +1.2 to the neighbour, making global net gain +0.8 > 0!).
        prob_pool = ConservationProblem(
            [1.0, 1.4, 1.0, 1.4],
            [3.0; 1.0; 3.0; 1.0;;]
        )
        g_pool_milp = jurisdictional_region_game(
            prob_pool, [:RegionA, :RegionA, :RegionB, :RegionB];
            shared_pool_benefit = 1.2,
            cost_weight = 1.0,
            optimizer = HiGHS.Optimizer
        )
        # Nash/unilateral selects only the core sites [1, 0, 1, 0];
        # Coordinated selects ALL 4 sites [1, 1, 1, 1]!
        @test g_pool_milp.nash_selection ≈ [1.0, 0.0, 1.0, 0.0] atol = 1.0e-6
        @test g_pool_milp.coordinated_selection ≈ [1.0, 1.0, 1.0, 1.0] atol = 1.0e-6
        @test g_pool_milp.coordinated_welfare > g_pool_milp.nash_welfare
        # Exact analytical welfare:
        # Nash: 2 * (3.0 - 1.0 + 1.2 * 3.0) = 11.2
        # Coordinated: 11.2 + 2 * (1.0 - 1.4 + 1.2 * 1.0) = 12.8 -> gap = 1.6, PoA = 12.8 / 11.2
        @test g_pool_milp.nash_welfare ≈ 11.2 atol = 1.0e-8
        @test g_pool_milp.coordinated_welfare ≈ 12.8 atol = 1.0e-8
        @test g_pool_milp.coordination_gap ≈ 1.6 atol = 1.0e-8
        @test g_pool_milp.price_of_anarchy ≈ 12.8 / 11.2 atol = 1.0e-8
        @test g_pool_milp.price_of_anarchy > 1.0
        @test g_pool_milp.nash_converged

        # Solver-free exact enumerator matches MILP identically
        g_pool_free = jurisdictional_region_game(
            prob_pool, [:RegionA, :RegionA, :RegionB, :RegionB];
            shared_pool_benefit = 1.2,
            cost_weight = 1.0,
            optimizer = nothing
        )
        @test g_pool_free.nash_welfare ≈ g_pool_milp.nash_welfare atol = 1.0e-8
        @test g_pool_free.coordinated_welfare ≈ g_pool_milp.coordinated_welfare atol = 1.0e-8
        @test g_pool_free.price_of_anarchy ≈ g_pool_milp.price_of_anarchy atol = 1.0e-8

        # (c) Cross-boundary synergy & unilateral coordination failure (2 regions):
        # Interior units (1, 4) have local value 2.1; border corridor units (2, 3) have local
        # value 1.8 each, PLUS cross-border rescue synergy S[2, 3] = S[3, 2] = 2.0!
        # Unilaterally (assuming neighbour = 0), each region picks its interior unit (2.1 > 1.8),
        # getting total welfare 4.2, whereas coordinated planning picks the matching border
        # corridor (2, 3), getting total welfare 1.8 + 1.8 + 2.0 + 2.0 = 7.6!
        prob_border = ConservationProblem(
            [1.0, 1.0, 1.0, 1.0],
            [2.1; 1.8; 1.8; 2.1;;]
        )
        S_border = [
            0.0 0.0 0.0 0.0;
            0.0 0.0 2.0 0.0;
            0.0 2.0 0.0 0.0;
            0.0 0.0 0.0 0.0
        ]
        g_syn = jurisdictional_region_game(
            prob_border, [[1, 2], [3, 4]];
            budgets = [1.0, 1.0],
            spillover_matrix = S_border,
            spillover_mode = :synergy,
            optimizer = HiGHS.Optimizer
        )
        @test g_syn.unilateral_selection ≈ [1.0, 0.0, 0.0, 1.0] atol = 1.0e-6
        @test g_syn.nash_selection ≈ [1.0, 0.0, 0.0, 1.0] atol = 1.0e-6
        @test g_syn.coordinated_selection ≈ [0.0, 1.0, 1.0, 0.0] atol = 1.0e-6
        @test g_syn.nash_welfare ≈ 4.2 atol = 1.0e-8
        @test g_syn.coordinated_welfare ≈ 7.6 atol = 1.0e-8
        @test g_syn.coordination_gap ≈ 3.4 atol = 1.0e-8
        @test g_syn.price_of_anarchy ≈ 7.6 / 4.2 atol = 1.0e-8
        @test g_syn.cross_boundary_externality.coordinated ≈ 4.0 atol = 1.0e-8
        @test g_syn.cross_boundary_externality.nash ≈ 0.0 atol = 1.0e-8

        # (d) K = 3 jurisdictions (upstream -> midstream -> downstream river cascade)
        prob_3 = ConservationProblem(
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [2.0; 1.2; 2.0; 1.2; 2.0; 1.2;;]
        )
        S_3 = zeros(6, 6)
        S_3[2, 4] = 3.0 # Region 1 protecting unit 2 helps Region 2
        S_3[4, 6] = 3.0 # Region 2 protecting unit 4 helps Region 3
        g3 = jurisdictional_region_game(
            prob_3, [:Up, :Up, :Mid, :Mid, :Down, :Down];
            budgets = [1.0, 1.0, 1.0],
            spillover_matrix = S_3,
            spillover_mode = :public_good,
            optimizer = HiGHS.Optimizer
        )
        @test g3.n_jurisdictions == 3
        @test g3.jurisdiction_names == [:Up, :Mid, :Down]
        # Unilateral/Nash ignore outgoing public good -> pick [1, 0, 1, 0, 1, 0] (welfare 6.0)
        # Coordinated picks [0, 1, 0, 1, 1, 0] -> 1.2 + 1.2 + 2.0 + 3.0 + 3.0 = 10.4!
        @test g3.nash_welfare ≈ 6.0 atol = 1.0e-8
        @test g3.coordinated_welfare ≈ 10.4 atol = 1.0e-8
        @test g3.coordination_gap ≈ 4.4 atol = 1.0e-8
        @test g3.price_of_anarchy ≈ 10.4 / 6.0 atol = 1.0e-8

        # (e) OpenConservationRegion overload
        p1 = ConservationProblem([1.0, 1.4], [3.0; 1.0;;]; unit_names = [:a1, :a2])
        p2 = ConservationProblem([1.0, 1.4], [3.0; 1.0;;]; unit_names = [:b1, :b2])
        reg1 = OpenConservationRegion(:West, p1, Dict(:border => [2]))
        reg2 = OpenConservationRegion(:East, p2, Dict(:border => [1]))
        g_reg = jurisdictional_region_game(
            [reg1, reg2];
            shared_pool_benefit = 1.2,
            cost_weight = 1.0,
            optimizer = HiGHS.Optimizer
        )
        @test g_reg.jurisdiction_names == [:West, :East]
        @test g_reg.coordination_gap ≈ 1.6 atol = 1.0e-8
        @test g_reg.price_of_anarchy ≈ 12.8 / 11.2 atol = 1.0e-8

        # Validation errors
        @test_throws PlanSpecificationError jurisdictional_region_game(prob_base, [:Only, :Only, :Only, :Only])
        @test_throws PlanSpecificationError jurisdictional_region_game(prob_base, [[1, 2], [2, 3, 4]])
        @test_throws PlanSpecificationError jurisdictional_region_game(prob_base, [:A, :A, :B, :B]; budgets = [1.0])
    end
end
