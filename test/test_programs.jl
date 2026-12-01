@testset "JuMP programmes and exact MILP/LP objectives" begin
    # 1. MinSetObjective with and without boundary penalty.
    B = grid_boundary_matrix(3, 3)
    costs = [10.0, 12.0, 15.0, 9.0, 11.0, 14.0, 8.0, 10.0, 13.0]
    rep = [1.0 0.0 0.2;
           0.6 0.4 0.1;
           0.0 0.8 0.5;
           0.8 0.2 0.0;
           0.5 0.5 0.5;
           0.1 0.7 0.6;
           0.2 0.1 0.9;
           0.3 0.6 0.4;
           0.0 0.4 0.8]
    prob = ConservationProblem(costs, rep;
                               feature_names=[:bird, :amphibian, :plant],
                               targets=RelativeTarget(0.45),
                               boundary_matrix=B)

    prog0 = build_program(prob, MinSetObjective())
    @test prog0 isa ConservationProgram
    sol0 = solve_plan(prog0; optimizer=HiGHS.Optimizer)
    @test sol0.status === :optimal
    @test sol0.method === :milp
    @test sol0.mip_gap <= 1e-6
    @test all(sol0.targets_met)
    @test isapprox(sol0.objective_value, sol0.cost; atol=1e-7)

    # Higher BLM reduces or keeps boundary length at equal or higher cost.
    prob_blm = with_boundary_penalty(prob, 4.0)
    sol_blm = solve_plan(prob_blm, MinSetObjective(); optimizer=HiGHS.Optimizer)
    @test all(sol_blm.targets_met)
    @test sol_blm.boundary_length <= sol0.boundary_length + 1e-7
    @test sol_blm.cost >= sol0.cost - 1e-7
    @test isapprox(sol_blm.objective_value,
                   sol_blm.cost + 4.0 * sol_blm.boundary_length; atol=1e-6)

    # Proportion LP relaxation has lower or equal objective than binary MILP.
    sol_lp = solve_plan(prob_blm, MinSetObjective();
                        optimizer=HiGHS.Optimizer, decision_type=:proportion)
    @test sol_lp.method === :lp
    @test sol_lp.objective_value <= sol_blm.objective_value + 1e-6
    @test all(0.0 <= v <= 1.0 for v in sol_lp.selected)

    # Lock-in and lock-out respected.
    prob_lock = lock_out(lock_in(prob, [3]), [1])
    sol_lock = solve_plan(prob_lock, MinSetObjective(); optimizer=HiGHS.Optimizer)
    @test sol_lock.selected[3] == 1.0
    @test sol_lock.selected[1] == 0.0
    @test all(sol_lock.targets_met)

    # Infeasible plan throws InfeasiblePlanError.
    prob_inf = with_targets(lock_out(prob, collect(1:8)), RelativeTarget(0.95))
    @test_throws InfeasiblePlanError solve_plan(prob_inf, MinSetObjective();
                                                optimizer=HiGHS.Optimizer)

    # 2. MaxCoverageObjective (:capped, :features, :uncapped).
    budget = 35.0
    sol_cap = solve_plan(prob, MaxCoverageObjective(budget; mode=:capped);
                         optimizer=HiGHS.Optimizer)
    @test sol_cap.cost <= budget + 1e-7

    sol_feat = solve_plan(prob, MaxCoverageObjective(budget; mode=:features);
                          optimizer=HiGHS.Optimizer)
    @test sol_feat.cost <= budget + 1e-7
    @test isapprox(sol_feat.objective_value,
                   sum(prob.feature_weights[j] for j in 1:3 if sol_feat.targets_met[j]);
                   atol=1e-6)

    sol_unc = solve_plan(prob, MaxUtilityObjective(budget); optimizer=HiGHS.Optimizer)
    @test sol_unc.cost <= budget + 1e-7
    @test isapprox(sol_unc.objective_value,
                   dot(prob.feature_weights, sol_unc.feature_representation); atol=1e-6)

    # 3. MinShortfallObjective & MinLargestShortfallObjective.
    sol_sf = solve_plan(prob, MinShortfallObjective(25.0; relative=true);
                        optimizer=HiGHS.Optimizer)
    sol_lsf = solve_plan(prob, MinLargestShortfallObjective(25.0; relative=true);
                         optimizer=HiGHS.Optimizer)
    @test sol_sf.cost <= 25.0 + 1e-7
    @test sol_lsf.cost <= 25.0 + 1e-7
    # MinLargestShortfall must have max relative shortfall <= MinShortfall's max relative shortfall.
    T = resolve_targets(prob)
    max_sf_minsum = maximum(max(0.0, T[j] - sol_sf.feature_representation[j]) / T[j]
                            for j in 1:3)
    max_sf_minimax = maximum(max(0.0, T[j] - sol_lsf.feature_representation[j]) / T[j]
                             for j in 1:3)
    @test max_sf_minimax <= max_sf_minsum + 1e-6
    @test isapprox(sol_lsf.objective_value, max_sf_minimax; atol=1e-6)

    # 4. ProbabilisticCoverageTarget exact log-linearized MILP.
    p_occ = [0.6 0.1; 0.5 0.4; 0.3 0.6; 0.1 0.5; 0.4 0.3; 0.2 0.7]
    p_costs = [5.0, 6.0, 7.0, 4.0, 5.5, 8.0]
    p_prob = ConservationProblem(p_costs, p_occ;
                                 feature_names=[:rare_orchid, :newt],
                                 targets=ProbabilisticCoverageTarget([0.85, 0.85]))
    sol_p = solve_plan(p_prob, MinSetObjective(); optimizer=HiGHS.Optimizer)
    @test all(sol_p.targets_met)
    @test all(persistence_probability(p_prob, sol_p.selected) .>= 0.85 - 1e-7)

    # 5. Multi-zone MILP with zone-boundary matrix.
    B4 = grid_boundary_matrix(2, 2)
    C_z = [10.0 4.0; 12.0 5.0; 9.0 3.5; 11.0 4.5]
    R_z = zeros(4, 2, 2)
    R_z[:, :, 1] = [1.0 0.2; 0.2 1.0; 0.9 0.3; 0.3 0.9]
    R_z[:, :, 2] = [0.4 0.1; 0.1 0.5; 0.5 0.2; 0.2 0.4]
    zs = ZoneSpec([:sanctuary, :sustainable], C_z, R_z;
                  zone_boundary=[1.0 0.5; 0.5 1.0])
    mz = ConservationProblem(zs; boundary_matrix=B4, boundary_penalty=1.0,
                             targets=AbsoluteTarget([1.3, 1.3]))
    sol_mz = solve_plan(mz, MinSetObjective(); optimizer=HiGHS.Optimizer)
    @test sol_mz.zone_allocation !== nothing
    @test size(sol_mz.zone_allocation) == (4, 2)
    @test all(sum(sol_mz.zone_allocation; dims=2) .<= 1.0 + 1e-7)
    @test all(sol_mz.targets_met)
    @test isapprox(sol_mz.objective_value,
                   sol_mz.cost + 1.0 * sol_mz.boundary_length; atol=1e-6)

    # 6. Asymmetric directed river-network connectivity.
    # Chain 1 -> 2 -> 3 -> 4; species only in downstream 3, 4; high connectivity penalty
    # forces upstream 1, 2 to be protected too!
    W_riv = river_connectivity_matrix([1 => 2, 2 => 3, 3 => 4], 4; transitive=true,
                                      decay=1.0)
    riv_prob = ConservationProblem([5.0, 5.0, 5.0, 5.0], [0.0; 0.0; 1.0; 1.0;;];
                                   targets=AbsoluteTarget([1.0]),
                                   connectivity_matrix=W_riv,
                                   connectivity_penalty=20.0)
    sol_riv = solve_plan(riv_prob, MinSetObjective(); optimizer=HiGHS.Optimizer)
    # Selecting 3 requires 1 and 2 to avoid 20*2 = 40 penalty (cost 5+5 = 10 < 40).
    @test sol_riv.selected[3] == 1.0
    @test sol_riv.selected[1] == 1.0
    @test sol_riv.selected[2] == 1.0
    @test sol_riv.connectivity_penalty == 0.0

    # 7. Scenario ensemble: CVaRPortfolioObjective and RobustMinShortfallObjective.
    sc1 = [1.0 0.2; 0.8 0.4; 0.1 1.0; 0.2 0.8]
    sc2 = [0.3 0.2; 0.9 0.5; 0.1 0.9; 0.3 0.7]
    sc3 = [0.9 0.1; 0.2 0.8; 0.4 0.3; 0.8 0.9]
    p_sc = ConservationProblem([10.0, 12.0, 10.0, 12.0], sc1;
                               targets=AbsoluteTarget([1.0, 1.0]),
                               scenarios=[sc1, sc2, sc3],
                               scenario_names=[:mild, :warm, :extreme],
                               scenario_weights=[0.5, 0.3, 0.2])
    sol_cvar = solve_plan(p_sc, CVaRPortfolioObjective(24.0; alpha=0.2, lambda=0.7);
                          optimizer=HiGHS.Optimizer)
    sol_rob = solve_plan(p_sc, RobustMinShortfallObjective(24.0);
                         optimizer=HiGHS.Optimizer)
    @test sol_cvar.cost <= 24.0 + 1e-7
    @test sol_rob.cost <= 24.0 + 1e-7

    # 8. Relative boundary scaling, calibrate_blm, and empty-reserve collapse warning.
    prob_sf_blm = with_boundary_penalty(prob, 0.5)
    # With raw boundary scaling on a 3x3 grid (unit perimeter = 4), BLM = 0.5 adds >= 2.0
    # per cell whereas total relative shortfall across 3 features is <= 3.0 -> empty reserve!
    sol_collapse = @test_logs (:warn, r"empty reserve") solve_plan(prob_sf_blm,
                                                                   MinShortfallObjective(40.0;
                                                                                         relative=true,
                                                                                         boundary_scale=:raw);
                                                                   optimizer=HiGHS.Optimizer)
    @test sol_collapse.cost == 0.0
    @test all(==(0.0), sol_collapse.selected)

    # With boundary_scale = :relative, the same textbook BLM = 0.5 avoids collapse!
    obj_sf_rel = MinShortfallObjective(40.0; relative=true, boundary_scale=:relative)
    sol_rel = solve_plan(prob_sf_blm, obj_sf_rel; optimizer=HiGHS.Optimizer)
    @test sol_rel.cost > 0.0
    @test sum(sol_rel.selected) >= 1.0
    b_div = max(1.0, sum(B) / 2.0)
    expected_rel_sf = sum(max(0.0, T[j] - sol_rel.feature_representation[j]) / T[j]
                          for j in 1:3)
    @test isapprox(sol_rel.objective_value,
                   expected_rel_sf + (0.5 / b_div) * sol_rel.boundary_length; atol=1e-6)

    # Also verify boundary_scale = :relative on MinLargestShortfall, CVaR, and RobustMinShortfall.
    sol_lsf_rel = solve_plan(prob_sf_blm,
                             MinLargestShortfallObjective(40.0; relative=true,
                                                          boundary_scale=:relative);
                             optimizer=HiGHS.Optimizer)
    @test sol_lsf_rel.cost > 0.0

    B2 = grid_boundary_matrix(2, 2)
    p_sc_blm = with_boundary_penalty(ConservationProblem([10.0, 12.0, 10.0, 12.0], sc1;
                                                         targets=AbsoluteTarget([1.0, 1.0]),
                                                         boundary_matrix=B2,
                                                         scenarios=[sc1, sc2, sc3],
                                                         scenario_names=[:mild, :warm,
                                                                         :extreme],
                                                         scenario_weights=[0.5, 0.3, 0.2]),
                                     0.5)
    sol_cvar_rel = solve_plan(p_sc_blm,
                              CVaRPortfolioObjective(24.0; alpha=0.2, lambda=0.7,
                                                     boundary_scale=:relative);
                              optimizer=HiGHS.Optimizer)
    sol_rob_rel = solve_plan(p_sc_blm,
                             RobustMinShortfallObjective(24.0; boundary_scale=:relative);
                             optimizer=HiGHS.Optimizer)
    @test sol_cvar_rel.cost > 0.0
    @test sol_rob_rel.cost > 0.0
    @test_throws ArgumentError MinShortfallObjective(40.0; boundary_scale=:invalid)
    @test_throws ArgumentError MinLargestShortfallObjective(40.0; boundary_scale=:invalid)
    @test_throws ArgumentError CVaRPortfolioObjective(24.0; boundary_scale=:invalid)
    @test_throws ArgumentError RobustMinShortfallObjective(24.0; boundary_scale=:invalid)

    # calibrate_blm returns finite positive scale-appropriate BLM across all objectives.
    for obj_c in (MinSetObjective(),
                  MaxCoverageObjective(40.0; mode=:capped),
                  MaxCoverageObjective(40.0; mode=:features),
                  MaxUtilityObjective(40.0),
                  MinShortfallObjective(40.0; relative=true),
                  MinShortfallObjective(40.0; relative=false),
                  MinShortfallObjective(40.0; relative=true, boundary_scale=:relative),
                  MinLargestShortfallObjective(40.0; relative=true))
        blm_est = calibrate_blm(prob, obj_c; target_ratio=0.1)
        @test isfinite(blm_est) && blm_est > 0.0
    end
    blm_sf_raw = calibrate_blm(prob, MinShortfallObjective(40.0; boundary_scale=:raw);
                               target_ratio=0.1)
    blm_sf_rel = calibrate_blm(prob, MinShortfallObjective(40.0; boundary_scale=:relative);
                               target_ratio=0.1)
    @test isapprox(blm_sf_rel / blm_sf_raw, b_div; rtol=1e-12)
    sol_cal = solve_plan(with_boundary_penalty(prob, blm_sf_raw),
                         MinShortfallObjective(40.0; boundary_scale=:raw);
                         optimizer=HiGHS.Optimizer)
    @test sol_cal.cost > 0.0
    @test isfinite(calibrate_blm(p_sc_blm, CVaRPortfolioObjective(24.0)))
    @test isfinite(calibrate_blm(p_sc_blm, RobustMinShortfallObjective(24.0)))
    @test_throws ArgumentError calibrate_blm(prob, MinSetObjective(); target_ratio=0.0)
    @test_throws PlanSpecificationError calibrate_blm(p_prob, MinSetObjective())

    # Tables.jl and show.
    @test Tables.istable(ConservationSolution)
    rows = Tables.rows(sol_mz)
    @test length(rows) == 4
    @test haskey(rows[1], :zone)
    @test occursin("ConservationSolution", sprint(show, sol0))
    @test occursin("ConservationProgram", sprint(show, prog0))
    @test occursin("ConservationProblem", sprint(show, prob))
end
