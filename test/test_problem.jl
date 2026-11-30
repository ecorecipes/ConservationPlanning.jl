@testset "problem specification, targets, zones, and spatial matrices" begin
    costs = [10.0, 20.0, 15.0, 12.0]
    rep = [1.0 0.0; 0.5 1.0; 0.0 0.5; 0.5 0.5]
    prob = ConservationProblem(costs, rep;
                               unit_names=[:u1, :u2, :u3, :u4],
                               feature_names=[:owl, :frog],
                               feature_weights=[2.0, 1.0],
                               targets=RelativeTarget(0.5))

    @test n_units(prob) == 4
    @test n_features(prob) == 2
    @test n_zones(prob) == 1
    @test n_scenarios(prob) == 0
    @test feature_totals(prob) == [2.0, 2.0]
    @test resolve_targets(prob) == [1.0, 1.0]

    # Immutability: mutating caller arrays must not affect prob.
    costs[1] = 999.0
    rep[1, 1] = 999.0
    @test prob.costs[1] == 10.0
    @test prob.representation[1, 1] == 1.0

    # Lock-in / lock-out modifiers by index, Symbol, and Bool mask.
    p_in = lock_in(prob, [:u1])
    @test p_in.status == [:locked_in, :available, :available, :available]
    @test prob.status == [:available, :available, :available, :available]

    p_out = lock_out(p_in, [false, false, true, false])
    @test p_out.status == [:locked_in, :available, :locked_out, :available]

    p_abs = with_targets(prob, AbsoluteTarget([0.8, 1.2]))
    @test resolve_targets(p_abs) == [0.8, 1.2]

    # Grid boundary matrix: 2x2 unit grid.
    B = grid_boundary_matrix(2, 2; edge_length=1.0, external_boundary=true)
    @test size(B) == (4, 4)
    @test B == transpose(B)
    # Every cell in 2x2 has 2 internal edges and 2 external edges (perimeter 4).
    for i in 1:4
        @test B[i, i] == 2.0
        @test sum(B[:, i]) == 4.0
    end
    @test boundary_length(B, [1.0, 0.0, 0.0, 0.0]) == 4.0
    @test boundary_length(B, [1.0, 1.0, 0.0, 0.0]) == 6.0  # adjacent pair
    @test boundary_length(B, [1.0, 0.0, 0.0, 1.0]) == 8.0  # diagonal non-adjacent
    @test boundary_length(B, [1.0, 1.0, 1.0, 1.0]) == 8.0  # 2x2 square perimeter

    B_noext = grid_boundary_matrix(1, 2; edge_length=2.0, external_boundary=false)
    @test boundary_length(B_noext, [1.0, 0.0]) == 2.0
    @test boundary_length(B_noext, [1.0, 1.0]) == 0.0

    # Asymmetric river connectivity: 1 -> 2 -> 3.
    W = river_connectivity_matrix([1 => 2, 2 => 3], 3; transitive=true, decay=0.5)
    @test W[1, 2] == 1.0
    @test W[2, 3] == 1.0
    @test W[1, 3] == 0.5
    @test W[2, 1] == 0.0
    # Downstream without upstream incurs penalty; upstream without downstream is zero.
    @test connectivity_penalty_value(W, [1.0, 0.0, 0.0]) == 0.0
    @test connectivity_penalty_value(W, [0.0, 1.0, 0.0]) == 1.0
    @test connectivity_penalty_value(W, [0.0, 0.0, 1.0]) == 1.5
    @test connectivity_penalty_value(W, [1.0, 1.0, 1.0]) == 0.0
    @test connectivity_penalty_value(W, [1.0, 1.0, 0.0]) == 0.0

    # Probabilistic persistence calculation.
    p_mat = [0.5 0.2; 0.5 0.5; 0.0 1.0]
    p_prob = ConservationProblem([1.0, 1.0, 1.0], p_mat;
                                 targets=ProbabilisticCoverageTarget([0.75, 0.9]))
    @test isapprox(persistence_probability(p_prob, [1.0, 1.0, 0.0]), [0.75, 0.6];
                   atol=1e-12)
    @test isapprox(feature_representation(p_prob, [1.0, 0.0, 1.0]), [0.5, 1.0]; atol=1e-12)

    # Multi-zone specification.
    C_z = [10.0 4.0; 12.0 5.0; 8.0 3.0; 9.0 4.0]
    R_z = zeros(4, 2, 2)
    R_z[:, :, 1] = [1.0 0.2; 0.3 1.0; 0.8 0.4; 0.2 0.9]
    R_z[:, :, 2] = [0.5 0.1; 0.1 0.6; 0.4 0.2; 0.1 0.5]
    ZB = [1.0 0.5; 0.5 1.0]
    zs = ZoneSpec([:sanctuary, :harvest], C_z, R_z;
                  zone_boundary=ZB, locked_zones=[:sanctuary, nothing, nothing, nothing])
    mz = ConservationProblem(zs; boundary_matrix=B, boundary_penalty=0.5,
                             targets=RelativeTarget(0.4))
    @test n_zones(mz) == 2
    X = [1.0 0.0; 0.0 1.0; 0.0 0.0; 0.0 0.0]
    # Unit 1 in z1 (perim 4 * 1.0), unit 2 in z2 (perim 4 * 1.0), shared edge 1 * 0.5 -> 8 - 1 = 7
    @test isapprox(boundary_length(mz, X), 7.0; atol=1e-12)
    @test isapprox(feature_representation(mz, X), [1.1, 0.8]; atol=1e-12)

    # Validation errors.
    @test_throws ArgumentError RelativeTarget(1.5)
    @test_throws ArgumentError AbsoluteTarget(-1.0)
    @test_throws ArgumentError ProbabilisticCoverageTarget(-0.1)
    @test_throws PlanSpecificationError ConservationProblem([1.0], [1.0 1.0];
                                                            targets=RelativeTarget([0.5]))
    @test_throws PlanSpecificationError ConservationProblem([1.0], [2.0;;];
                                                            targets=ProbabilisticCoverageTarget(0.5))
    @test_throws PlanSpecificationError river_connectivity_matrix([1 => 2, 2 => 1], 2;
                                                                  transitive=true)
    @test_throws PlanSpecificationError resolve_targets(ConservationProblem([1.0], [1.0;;]))
    @test_throws ArgumentError ConservationProblem([-1.0], [1.0;;])
    @test_throws PlanSpecificationError ConservationProblem([1.0, 1.0], [1.0;; 1.0]';
                                                            unit_names=[:a, :a])
end
