# Tests for Conception-Pluralistic Systematic Reserve Design (Newman & Peres-Neto 2026)
# and the `ConservationPlanningBiodiversityMetricsExt` weak-dependency extension.

const _CONCEPTION_VAL_DIR = joinpath(@__DIR__, "fixtures", "validation")

function _conception_fixture_matrix(rows)
    return permutedims(reduce(hcat, [Float64.(r) for r in rows]))
end

function _conception_fixture_bool_matrix(rows)
    return permutedims(reduce(hcat, [Bool.(r) for r in rows]))
end

@testset "conception-pluralistic systematic reserve design" begin
    # ------------------------------------------------------------------
    # 1. Core `conception_reserve_audit`, `conception_unit_table`, Tables.jl, show
    # ------------------------------------------------------------------
    @testset "core audit invariants, container polymorphism, and Tables.jl" begin
        costs = [5.1, 6.4, 7.2, 5.8, 8.3, 6.9, 9.1, 11.4]
        unames = Symbol[Symbol(:u_, i) for i in 1:8]
        R = [
            0.8 0.1 0.2;
            0.2 0.9 0.1;
            0.6 0.5 0.2;
            0.1 0.2 0.9;
            0.7 0.4 0.6;
            0.3 0.7 0.5;
            0.9 0.2 0.8;
            0.1 0.1 0.1
        ]
        p_bal = ConservationProblem(
            costs, R; unit_names = unames,
            feature_names = [:sp1, :sp2, :sp3],
            targets = RelativeTarget(0.5)
        )
        p_end = ConservationProblem(
            costs, R; unit_names = unames,
            feature_names = [:sp1, :sp2, :sp3],
            feature_weights = [1.0, 1.0, 3.0],
            targets = AbsoluteTarget([0.8, 0.9, 2.2])
        )
        p_prob = ConservationProblem(
            costs, R; unit_names = unames,
            feature_names = [:sp1, :sp2, :sp3],
            feature_weights = [1.0, 1.5, 1.0],
            targets = ProbabilisticCoverageTarget([0.9, 0.92, 0.85])
        )

        # Test Vector{Pair}, NamedTuple, and Dict inputs
        audit_vec = conception_reserve_audit(
            [
                :balanced => p_bal,
                :endemic => p_end,
                :probabilistic => p_prob,
            ];
            optimizer = HiGHS.Optimizer, mip_gap = 0.0
        )
        audit_nt = conception_reserve_audit(
            (; balanced = p_bal, endemic = p_end, probabilistic = p_prob);
            optimizer = HiGHS.Optimizer, mip_gap = 0.0
        )
        audit_dict = conception_reserve_audit(
            Dict(:balanced => p_bal, :endemic => p_end, :probabilistic => p_prob);
            optimizer = HiGHS.Optimizer, mip_gap = 0.0
        )

        @test audit_vec isa ConceptionReserveAudit
        @test audit_vec.conception_names == [:balanced, :endemic, :probabilistic]
        @test audit_vec.unit_names == unames
        @test length(audit_vec.solutions) == 3
        @test size(audit_vec.selection_matrix) == (3, 8)
        @test audit_nt.selection_matrix == audit_vec.selection_matrix
        @test audit_nt.pairwise_jaccard == audit_vec.pairwise_jaccard
        @test isapprox(
            audit_nt.cross_conception_shortfall,
            audit_vec.cross_conception_shortfall; atol = 1.0e-12
        )
        @test Set(audit_dict.conception_names) == Set(audit_vec.conception_names)
        @test audit_dict.consensus_units == audit_vec.consensus_units
        @test audit_dict.contested_units == audit_vec.contested_units
        @test audit_dict.never_selected_units == audit_vec.never_selected_units

        # Exact partition of planning units
        all_part = sort!(
            vcat(
                audit_vec.consensus_units,
                audit_vec.contested_units,
                audit_vec.never_selected_units
            )
        )
        @test all_part == collect(1:8)
        @test isempty(intersect(audit_vec.consensus_units, audit_vec.contested_units))
        @test isempty(intersect(audit_vec.consensus_units, audit_vec.never_selected_units))
        @test isempty(intersect(audit_vec.contested_units, audit_vec.never_selected_units))
        @test all(audit_vec.selection_frequency[audit_vec.consensus_units] .== 1.0)
        @test all(audit_vec.selection_frequency[audit_vec.never_selected_units] .== 0.0)
        @test all(0.0 .< audit_vec.selection_frequency[audit_vec.contested_units] .< 1.0)

        # Pairwise Jaccard properties
        J = audit_vec.pairwise_jaccard
        @test size(J) == (3, 3)
        @test isapprox(J, transpose(J); atol = 1.0e-15)
        @test all(diag(J) .== 1.0)
        @test all(0.0 .<= J .<= 1.0)

        # Cross-conception achievement & shortfall properties (including asymmetry)
        A = audit_vec.cross_conception_achievement
        S = audit_vec.cross_conception_shortfall
        @test size(A) == (3, 3)
        @test size(S) == (3, 3)
        @test all(diag(A) .== 1.0)
        @test all(diag(S) .== 0.0)
        @test all(0.0 .<= A .<= 1.0)
        @test isapprox(S, 1.0 .- A; atol = 1.0e-14)
        @test maximum(abs.(S .- transpose(S))) > 1.0e-3

        # `conception_unit_table` & `Tables.jl` interface
        tbl = conception_unit_table(audit_vec)
        @test Tables.istable(tbl)
        @test Tables.rowaccess(tbl)
        @test Tables.istable(audit_vec)
        @test Tables.rowaccess(audit_vec)
        @test length(tbl) == 8
        ct = Tables.columntable(tbl)
        ct_audit = Tables.columntable(audit_vec)
        @test ct == ct_audit
        @test ct.unit == unames
        @test ct.selection_frequency == audit_vec.selection_frequency
        @test ct.balanced == Vector{Bool}(audit_vec.selection_matrix[1, :])
        @test ct.endemic == Vector{Bool}(audit_vec.selection_matrix[2, :])
        @test ct.probabilistic == Vector{Bool}(audit_vec.selection_matrix[3, :])
        for u in 1:8
            if u in audit_vec.consensus_units
                @test ct.status[u] === :consensus
            elseif u in audit_vec.never_selected_units
                @test ct.status[u] === :excluded
            else
                @test ct.status[u] === :contested
            end
        end

        # Collision-safe column naming when a conception name matches a reserved column
        audit_col = conception_reserve_audit(
            [:status => p_bal, :unit => p_end];
            optimizer = HiGHS.Optimizer
        )
        ct_col = Tables.columntable(conception_unit_table(audit_col))
        @test haskey(ct_col, :status)
        @test haskey(ct_col, :conception_status)
        @test haskey(ct_col, :conception_unit)

        # Base.show formatting
        s_str = sprint(show, audit_vec)
        @test occursin("ConceptionReserveAudit", s_str)
        @test occursin("consensus", s_str)
        @test occursin("contested", s_str)
        @test occursin("mean_jaccard", s_str)
    end

    # ------------------------------------------------------------------
    # 2. Alternative objectives (MaxUtility, MinShortfall, MinLargestShortfall,
    #    MaxCoverage(:features), CVaR/Robust, attached objective + single-arg solve_plan)
    # ------------------------------------------------------------------
    @testset "objective dispatch and single-arg solve_plan" begin
        costs = [5.0, 6.0, 7.0, 8.0]
        R1 = [1.0 0.1; 0.2 0.9; 0.6 0.6; 0.1 0.1]
        R2 = [0.1 1.0; 0.9 0.2; 0.4 0.5; 0.8 0.8]
        p1 = ConservationProblem(
            costs, R1;
            targets = AbsoluteTarget([1.0, 1.0]),
            objective = MaxCoverageObjective(12.0; mode = :capped)
        )
        p2 = ConservationProblem(
            costs, R2;
            targets = AbsoluteTarget([1.0, 1.0]),
            objective = MaxCoverageObjective(12.0; mode = :capped)
        )

        # Single-arg solve_plan uses attached objective
        s1 = solve_plan(p1; optimizer = HiGHS.Optimizer)
        s1_exp = solve_plan(
            p1, MaxCoverageObjective(12.0; mode = :capped);
            optimizer = HiGHS.Optimizer
        )
        @test isapprox(s1.objective_value, s1_exp.objective_value; atol = 1.0e-10)
        @test occursin("MaxCoverageObjective", sprint(show, p1))

        # Positional objective override
        a_util = conception_reserve_audit(
            [:c1 => p1, :c2 => p2], MaxUtilityObjective(12.0);
            optimizer = HiGHS.Optimizer
        )
        @test all(diag(a_util.cross_conception_achievement) .== 1.0)
        @test all(diag(a_util.cross_conception_shortfall) .== 0.0)

        # Budget keyword override
        a_bud = conception_reserve_audit(
            [:c1 => p1, :c2 => p2];
            optimizer = HiGHS.Optimizer, budget = 12.0
        )
        @test all(a_bud.total_costs .<= 12.0 + 1.0e-9)

        # MinShortfall, MinLargestShortfall, and MaxCoverage(:features)
        for obj in (
                MinShortfallObjective(12.0),
                MinLargestShortfallObjective(12.0),
                MaxCoverageObjective(12.0; mode = :features),
            )
            a_obj = conception_reserve_audit(
                [:c1 => p1, :c2 => p2], obj;
                optimizer = HiGHS.Optimizer
            )
            @test all(diag(a_obj.cross_conception_achievement) .== 1.0)
            @test all(diag(a_obj.cross_conception_shortfall) .== 0.0)
            @test all(a_obj.cross_conception_shortfall .>= 0.0)
        end

        # Scenario-ensemble CVaR & RobustMinShortfall
        p1_sc = with_scenarios(p1, [R1, 0.8 .* R1]; scenario_weights = [0.6, 0.4])
        p2_sc = with_scenarios(p2, [R2, 0.7 .* R2]; scenario_weights = [0.6, 0.4])
        a_cvar = conception_reserve_audit(
            [:c1 => p1_sc, :c2 => p2_sc],
            CVaRPortfolioObjective(12.0; alpha = 0.4, lambda = 0.5);
            optimizer = HiGHS.Optimizer
        )
        @test all(diag(a_cvar.cross_conception_achievement) .== 1.0)
        @test all(a_cvar.cross_conception_shortfall .>= 0.0)
    end

    # ------------------------------------------------------------------
    # 3. Validation error handling for `conception_reserve_audit`
    # ------------------------------------------------------------------
    @testset "audit specification errors" begin
        p_a = ConservationProblem(
            [1.0, 2.0], [1.0 0.0; 0.0 1.0];
            unit_names = [:u1, :u2], targets = RelativeTarget(0.5)
        )
        p_diff_n = ConservationProblem(
            [1.0, 2.0, 3.0], [1.0 0.0; 0.0 1.0; 0.5 0.5];
            unit_names = [:u1, :u2, :u3], targets = RelativeTarget(0.5)
        )
        p_diff_names = ConservationProblem(
            [1.0, 2.0], [1.0 0.0; 0.0 1.0];
            unit_names = [:a, :b], targets = RelativeTarget(0.5)
        )
        p_no_obj = ConservationProblem([1.0, 2.0], [1.0 0.0; 0.0 1.0]; unit_names = [:u1, :u2])

        @test_throws PlanSpecificationError conception_reserve_audit(
            Pair{Symbol, ConservationProblem}[]; optimizer = HiGHS.Optimizer
        )
        @test_throws PlanSpecificationError conception_reserve_audit(
            [:dup => p_a, :dup => p_a]; optimizer = HiGHS.Optimizer
        )
        @test_throws PlanSpecificationError conception_reserve_audit(
            [:a => p_a, :b => p_diff_n]; optimizer = HiGHS.Optimizer
        )
        @test_throws PlanSpecificationError conception_reserve_audit(
            [:a => p_a, :b => p_diff_names]; optimizer = HiGHS.Optimizer
        )
        @test_throws PlanSpecificationError conception_reserve_audit(
            [:a => p_no_obj]; optimizer = HiGHS.Optimizer
        )
        @test_throws ArgumentError conception_reserve_audit(
            [p_a]; optimizer = HiGHS.Optimizer
        )

        # Multi-zone rejection
        zs = ZoneSpec(
            [:z1, :z2], [1.0 2.0; 2.0 3.0],
            reshape([1.0, 0.0, 0.0, 1.0], 2, 1, 2)
        )
        p_mz = ConservationProblem(zs; targets = RelativeTarget(0.5))
        @test_throws PlanSpecificationError conception_reserve_audit(
            [:mz => p_mz]; optimizer = HiGHS.Optimizer
        )
    end

    # ------------------------------------------------------------------
    # 4. Live `ConservationPlanningBiodiversityMetricsExt`:
    #    `biodiversity_planning_suite` -> `conception_reserve_audit`
    # ------------------------------------------------------------------
    @testset "ConservationPlanningBiodiversityMetricsExt: biodiversity_planning_suite" begin
        # Dedicated dark-diversity divergence check: degraded high-dark site beats
        # isolated site under :dark_inclusive when budget is tight!
        comm_dark = [
            10.0 10.0 10.0 10.0 0.0 0.0;
            10.0 10.0 10.0 0.0 0.0 0.0;
            10.0 10.0 0.0 10.0 0.0 0.0;
            10.0 0.0 10.0 10.0 0.0 0.0;
            10.0 0.0 0.0 0.0 0.0 0.0;  # degraded guild-A site: only sp1 obs, high dark for sp2,3,4!
            0.0 0.0 0.0 0.0 10.0 10.0  # isolated guild-B site: sp5, sp6 obs (2 obs, 0 dark)
        ]
        costs_dark = [20.0, 20.0, 20.0, 20.0, 5.0, 5.0]
        suite_dark = biodiversity_planning_suite(
            comm_dark, costs_dark;
            budget = 5.0,
            q_orders = [0.0],
            include_dark = true,
            dark_method = :beals
        )
        @test first.(suite_dark) == [:richness_q0, :dark_inclusive]
        audit_dark = conception_reserve_audit(suite_dark; optimizer = HiGHS.Optimizer, mip_gap = 0.0)
        # Under richness_q0: site 6 (2 obs species) beats site 5 (1 obs species)
        @test audit_dark.selection_matrix[1, 6] == true
        @test audit_dark.selection_matrix[1, 5] == false
        # Under dark_inclusive: site 5 (1 obs + 3 * (2/3) = 3.0 pool!) beats site 6 (2.0)!
        @test audit_dark.selection_matrix[2, 5] == true
        @test audit_dark.selection_matrix[2, 6] == false
        @test audit_dark.pairwise_jaccard[1, 2] == 0.0
        @test audit_dark.cross_conception_shortfall[1, 2] > 0.2
        @test audit_dark.cross_conception_shortfall[2, 1] > 0.4

        # Hypergeometric dark method + custom q_orders + mixed traits + reordered species_names + Newick/PhyloTree
        comm_ext = [
            40.0 5.0 0.0 15.0;
            25.0 25.0 25.0 25.0;
            0.0 0.0 50.0 50.0;
            90.0 5.0 0.0 0.0;
            0.0 30.0 30.0 0.0
        ]
        costs_ext = [4.0, 6.0, 5.5, 4.5, 5.0]
        traits_tbl = (
            body_size = [1.0, 2.0, 8.0, 15.0],
            diet = [:herb, :herb, :omni, :carn],
        )
        tree_ext = BiodiversityMetrics.parse_newick(
            "((delta:5.0,gamma:4.0):2.0,(alpha:1.0,beta:1.2):1.5);"
        )
        sp_names = [:alpha, :beta, :gamma, :delta]
        u_names = [:north, :central, :south, :east, :west]

        suite_ext = biodiversity_planning_suite(
            comm_ext, costs_ext;
            budget = 10.5,
            traits = traits_tbl,
            tree = tree_ext,
            dark_method = :hypergeometric,
            include_dark = true,
            q_orders = [0.0, 0.5, 1.0, 2.0, Inf],
            unit_names = u_names,
            species_names = sp_names
        )
        @test first.(suite_ext) == [
            :richness_q0, :hill_q0_5, :shannon_q1, :simpson_q2, :hill_qInf,
            :dark_inclusive, :functional_fdis, :phylogenetic_pd,
        ]
        audit_ext = conception_reserve_audit(suite_ext; optimizer = HiGHS.Optimizer, mip_gap = 0.0)
        @test audit_ext.unit_names == u_names
        @test length(audit_ext.solutions) == 8

        # Exact Faith's PD identity: MILP objective of :phylogenetic_pd == BiodiversityMetrics.faith_pd of pooled reserve!
        sol_pd = audit_ext.solutions[end]
        sel_rows = findall(>(0.5), sol_pd.selected)
        pooled_pd = vec(sum(comm_ext[sel_rows, :]; dims = 1))
        exact_pd = BiodiversityMetrics.faith_pd(
            pooled_pd, tree_ext;
            species = sp_names, include_root = true
        )
        @test isapprox(sol_pd.objective_value, exact_pd; atol = 1.0e-10)

        # Exact gamma species richness identity for :richness_q0
        sol_q0 = audit_ext.solutions[1]
        sel_q0 = findall(>(0.5), sol_q0.selected)
        pooled_q0 = vec(sum(comm_ext[sel_q0, :]; dims = 1))
        @test isapprox(
            sol_q0.objective_value,
            BiodiversityMetrics.hill_number(pooled_q0, 0.0); atol = 1.0e-10
        )

        # Exact site-sum Shannon entropy identity for :shannon_q1
        sol_q1 = audit_ext.solutions[3]
        sel_q1 = findall(>(0.5), sol_q1.selected)
        expected_h = sum(BiodiversityMetrics.shannon_entropy(comm_ext[i, :]) for i in sel_q1)
        @test isapprox(sol_q1.objective_value, expected_h; atol = 1.0e-10)

        # Exact site-sum FDis identity for :functional_fdis
        sol_fd = audit_ext.solutions[7]
        sel_fd = findall(>(0.5), sol_fd.selected)
        fd_res = BiodiversityMetrics.functional_diversity(comm_ext, traits_tbl)
        expected_fdis = sum(fd_res.fdis[i] for i in sel_fd)
        @test isapprox(sol_fd.objective_value, expected_fdis; atol = 1.0e-10)

        # Newick string input and include_dark = false
        suite_nodark = biodiversity_planning_suite(
            comm_ext, costs_ext;
            budget = 10.5,
            tree = "((delta:5.0,gamma:4.0):2.0,(alpha:1.0,beta:1.2):1.5);",
            include_dark = false,
            species_names = sp_names
        )
        @test first.(suite_nodark) == [:richness_q0, :shannon_q1, :simpson_q2, :phylogenetic_pd]

        # Validation errors on biodiversity_planning_suite
        @test_throws ArgumentError biodiversity_planning_suite(
            comm_ext, costs_ext; budget = -1.0
        )
        @test_throws ArgumentError biodiversity_planning_suite(
            comm_ext, costs_ext; budget = 10.0, dark_method = :invalid
        )
        @test_throws ArgumentError biodiversity_planning_suite(
            comm_ext, costs_ext; budget = 10.0, q_orders = Float64[]
        )
        @test_throws PlanSpecificationError biodiversity_planning_suite(
            comm_ext, [1.0, 2.0]; budget = 10.0
        )
        @test_throws ArgumentError biodiversity_planning_suite(
            comm_ext, costs_ext; budget = 10.0, tree = 42
        )
    end

    # ------------------------------------------------------------------
    # 5. Cross-language parity against Python `scipy.optimize.milp` (HiGHS, gap = 0)
    # ------------------------------------------------------------------
    @testset "Python scipy.optimize.milp parity (< 1e-10)" begin
        ref = JSON.parsefile(joinpath(_CONCEPTION_VAL_DIR, "conception_planning_parity.json"))
        @test occursin("scipy.optimize.milp", ref["provenance"]["solver"])

        # Benchmark 1: 6-conception biodiversity_planning_suite
        b1 = ref["biodiversity_suite_benchmark"]
        comm1 = _conception_fixture_matrix(b1["comm"])
        costs1 = Float64.(b1["costs"])
        traits1 = _conception_fixture_matrix(b1["traits"])
        tree1 = BiodiversityMetrics.parse_newick(String(b1["newick"]))
        unames1 = Symbol.(b1["unit_names"])
        snames1 = Symbol.(b1["species_names"])
        budget1 = Float64(b1["budget"])

        suite1 = biodiversity_planning_suite(
            comm1, costs1;
            budget = budget1,
            traits = traits1,
            tree = tree1,
            dark_method = :beals,
            include_dark = true,
            q_orders = [0.0, 1.0, 2.0],
            unit_names = unames1,
            species_names = snames1
        )
        audit1 = conception_reserve_audit(suite1; optimizer = HiGHS.Optimizer, mip_gap = 0.0)
        py1 = b1["audit"]

        @test audit1.conception_names == Symbol.(py1["conception_names"])
        @test audit1.selection_matrix == _conception_fixture_bool_matrix(py1["selection_matrix"])
        @test isapprox(
            audit1.selection_frequency, Float64.(py1["selection_frequency"]);
            atol = 1.0e-12
        )
        @test audit1.consensus_units == Int.(py1["consensus_units_1based"])
        @test audit1.contested_units == Int.(py1["contested_units_1based"])
        @test audit1.never_selected_units == Int.(py1["never_selected_units_1based"])
        @test isapprox(
            audit1.total_costs, Float64.(py1["total_costs"]);
            atol = 1.0e-10
        )
        @test isapprox(
            Float64[s.objective_value for s in audit1.solutions],
            Float64.(py1["objectives"]);
            atol = 1.0e-10
        )
        @test isapprox(
            audit1.pairwise_jaccard,
            _conception_fixture_matrix(py1["pairwise_jaccard"]);
            atol = 1.0e-12
        )
        @test isapprox(
            audit1.cross_conception_achievement,
            _conception_fixture_matrix(py1["cross_conception_achievement"]);
            atol = 1.0e-10
        )
        @test isapprox(
            audit1.cross_conception_shortfall,
            _conception_fixture_matrix(py1["cross_conception_shortfall"]);
            atol = 1.0e-10
        )

        # Verify exact Faith's PD on Benchmark 1's phylogenetic_pd solution
        sol_pd1 = audit1.solutions[6]
        pooled_pd1 = vec(sum(comm1[findall(>(0.5), sol_pd1.selected), :]; dims = 1))
        @test isapprox(
            sol_pd1.objective_value,
            BiodiversityMetrics.faith_pd(pooled_pd1, tree1; species = snames1);
            atol = 1.0e-10
        )

        # Benchmark 2: 3-conception MinSetObjective audit
        b2 = ref["minset_audit_benchmark"]
        costs2 = Float64.(b2["costs"])
        R2 = _conception_fixture_matrix(b2["representation"])
        unames2 = Symbol.(b2["unit_names"])

        p2_bal = ConservationProblem(
            costs2, R2; unit_names = unames2,
            targets = RelativeTarget(Float64(b2["relative_target_fraction"]))
        )
        p2_end = ConservationProblem(
            costs2, R2; unit_names = unames2,
            feature_weights = Float64.(b2["endemic_weights"]),
            targets = AbsoluteTarget(Float64.(b2["endemic_targets"]))
        )
        p2_prob = ConservationProblem(
            costs2, R2; unit_names = unames2,
            feature_weights = Float64.(b2["prob_weights"]),
            targets = ProbabilisticCoverageTarget(Float64.(b2["prob_thresholds"]))
        )

        audit2 = conception_reserve_audit(
            [
                :balanced_relative => p2_bal,
                :endemic_absolute => p2_end,
                :probabilistic_persistence => p2_prob,
            ];
            optimizer = HiGHS.Optimizer, mip_gap = 0.0
        )
        py2 = b2["audit"]

        @test audit2.conception_names == Symbol.(py2["conception_names"])
        @test audit2.selection_matrix == _conception_fixture_bool_matrix(py2["selection_matrix"])
        @test audit2.consensus_units == Int.(py2["consensus_units_1based"])
        @test audit2.contested_units == Int.(py2["contested_units_1based"])
        @test audit2.never_selected_units == Int.(py2["never_selected_units_1based"])
        @test isapprox(audit2.total_costs, Float64.(py2["total_costs"]); atol = 1.0e-10)
        @test isapprox(
            audit2.pairwise_jaccard,
            _conception_fixture_matrix(py2["pairwise_jaccard"]);
            atol = 1.0e-12
        )
        @test isapprox(
            audit2.cross_conception_achievement,
            _conception_fixture_matrix(py2["cross_conception_achievement"]);
            atol = 1.0e-10
        )
        @test isapprox(
            audit2.cross_conception_shortfall,
            _conception_fixture_matrix(py2["cross_conception_shortfall"]);
            atol = 1.0e-10
        )
    end
end
