# Tests for correlated systemic-tail-shock scenario generators (`src/scenarios.jl`).

function _average_ranks(x::AbstractVector{Float64})
    n = length(x)
    p = sortperm(x)
    r = Vector{Float64}(undef, n)
    i = 1
    while i <= n
        j = i
        while j < n && x[p[j + 1]] == x[p[i]]
            j += 1
        end
        avg = 0.5 * (i + j)
        for k in i:j
            r[p[k]] = avg
        end
        i = j + 1
    end
    return r
end

function _spearman_corr(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    return cor(_average_ranks(x), _average_ranks(y))
end

function _kendall_tau(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    n = length(x)
    conc = 0
    disc = 0
    @inbounds for i in 1:(n - 1)
        xi = x[i]
        yi = y[i]
        for j in (i + 1):n
            dx = x[j] - xi
            dy = y[j] - yi
            prod = dx * dy
            if prod > 0.0
                conc += 1
            elseif prod < 0.0
                disc += 1
            end
        end
    end
    return (conc - disc) / (0.5 * n * (n - 1))
end

function _empirical_tail_dependence(
        x::AbstractVector{Float64}, y::AbstractVector{Float64}, q::Float64
    )
    n = length(x)
    u = _average_ranks(x) ./ (n + 1.0)
    v = _average_ranks(y) ./ (n + 1.0)
    lo_idx = findall(<=(q), u)
    hi_idx = findall(>=(1.0 - q), u)
    lam_l = isempty(lo_idx) ? 0.0 : mean(v[i] <= q for i in lo_idx)
    lam_u = isempty(hi_idx) ? 0.0 : mean(v[i] >= 1.0 - q for i in hi_idx)
    return lam_l, lam_u
end

@testset "Correlated systemic-tail-shock scenario generators" begin
    base_R = Float64[
        0.55 0.05 0.08 0.22;
        0.08 0.62 0.05 0.06;
        0.12 0.04 0.06 0.6;
        0.24 0.14 0.16 0.42;
        0.06 0.08 0.62 0.1;
        0.18 0.12 0.36 0.16;
        0.14 0.1 0.72 0.14;
        0.26 0.24 0.48 0.38
    ]
    N, M = size(base_R)

    @testset "reproducibility, shapes, and clamp invariants" begin
        g1 = gaussian_copula_scenarios(base_R, 0.4, 25; rng = Xoshiro(99))
        g2 = gaussian_copula_scenarios(base_R, 0.4, 25; rng = Xoshiro(99))
        @test g1 == g2
        @test length(g1) == 25
        @test all(size(sc) == (N, M) for sc in g1)
        for sc in g1
            @test all(isfinite, sc)
            @test all(>=(0.0), sc)
            ratios = sc ./ base_R
            @test minimum(ratios) >= 0.05 - 1.0e-12
            @test maximum(ratios) <= 2.0 + 1.0e-12
        end

        t1 = student_t_copula_scenarios(base_R, 0.4, 3.0, 25; rng = Xoshiro(99))
        t2 = student_t_copula_scenarios(base_R, 0.4, 3.0, 25; rng = Xoshiro(99))
        @test t1 == t2
        @test all(size(sc) == (N, M) for sc in t1)

        c1 = clayton_tail_scenarios(base_R, 2.5, 25; rng = Xoshiro(99))
        c2 = clayton_tail_scenarios(base_R, 2.5, 25; rng = Xoshiro(99))
        @test c1 == c2
        @test all(size(sc) == (N, M) for sc in c1)

        p1 = precedent_shock_scenarios(base_R, 0.35, 25; shock_group = 5:8, rng = Xoshiro(99))
        p2 = precedent_shock_scenarios(base_R, 0.35, 25; shock_group = 5:8, rng = Xoshiro(99))
        @test p1 == p2
        @test all(size(sc) == (N, M) for sc in p1)
    end

    @testset "boundary cases: rho = 0, rho = 1, negative rho, theta = 0, extreme theta" begin
        unit_R = ones(Float64, 3, 2)
        g_comon = gaussian_copula_scenarios(
            unit_R, 1.0, 20; vols = 0.2, rng = Xoshiro(7)
        )
        for sc in g_comon
            @test sc[1, 1] ≈ sc[2, 1] atol = 1.0e-12
            @test sc[2, 1] ≈ sc[3, 1] atol = 1.0e-12
        end

        g_neg = gaussian_copula_scenarios(
            ones(Float64, 3, 1), -0.4, 4000;
            vols = 0.25, lower_clamp = 1.0e-9, upper_clamp = 1.0e9, rng = Xoshiro(11)
        )
        x1 = Float64[sc[1, 1] for sc in g_neg]
        x2 = Float64[sc[2, 1] for sc in g_neg]
        @test isapprox(_spearman_corr(x1, x2), (6.0 / pi) * asin(-0.4 / 2.0); atol = 0.04)

        # Single-unit matrix edge case
        g_one = gaussian_copula_scenarios(ones(Float64, 1, 2), 0.5, 10; rng = Xoshiro(12))
        @test length(g_one) == 10 && size(g_one[1]) == (1, 2)

        # Clayton independence limit (theta == 0) and high-theta log-frailty stability
        c_ind = clayton_tail_scenarios(
            ones(Float64, 2, 1), 0.0, 3000;
            vols = 0.25, lower_clamp = 1.0e-9, upper_clamp = 1.0e9, rng = Xoshiro(13)
        )
        @test abs(_spearman_corr(Float64[s[1, 1] for s in c_ind], Float64[s[2, 1] for s in c_ind])) < 0.05

        c_hi = clayton_tail_scenarios(ones(Float64, 4, 2), 50.0, 50; rng = Xoshiro(14))
        @test all(all(isfinite, sc) && all(>=(0.0), sc) for sc in c_hi)
    end

    @testset "analytical Spearman/Kendall correlations and tail dependence" begin
        unit_R = ones(Float64, 2, 1)
        S_mc = 12_000
        lo, hi = 1.0e-9, 1.0e9

        # Gaussian copula (rho = 0.65)
        rho_g = 0.65
        g_sc = gaussian_copula_scenarios(
            unit_R, rho_g, S_mc; vols = 0.3, lower_clamp = lo, upper_clamp = hi,
            rng = Xoshiro(101)
        )
        g1 = Float64[sc[1, 1] for sc in g_sc]
        g2 = Float64[sc[2, 1] for sc in g_sc]
        @test isapprox(mean(g1), 1.0; atol = 0.02)
        @test isapprox(_spearman_corr(g1, g2), (6.0 / pi) * asin(rho_g / 2.0); atol = 0.025)
        @test isapprox(_kendall_tau(g1[1:2500], g2[1:2500]), (2.0 / pi) * asin(rho_g); atol = 0.03)
        gl, gu = _empirical_tail_dependence(g1, g2, 0.01)

        # Student-t copula (rho = 0.65, df = 2.5): same Kendall tau, heavier symmetric tails
        df_t = 2.5
        t_sc = student_t_copula_scenarios(
            unit_R, rho_g, df_t, S_mc; vols = 0.3, lower_clamp = lo, upper_clamp = hi,
            rng = Xoshiro(202)
        )
        t1 = Float64[sc[1, 1] for sc in t_sc]
        t2 = Float64[sc[2, 1] for sc in t_sc]
        @test isapprox(mean(t1), 1.0; atol = 0.02)
        @test isapprox(_kendall_tau(t1[1:2500], t2[1:2500]), (2.0 / pi) * asin(rho_g); atol = 0.035)
        tl, tu = _empirical_tail_dependence(t1, t2, 0.01)
        @test tl > gl + 0.12
        @test tu > gu + 0.12
        @test abs(tl - tu) < 0.08

        # Clayton copula (theta = 2.0 and 4.0): exact tau = theta/(theta+2), lambda_L = 2^(-1/theta), lambda_U = 0
        for theta in (2.0, 4.0)
            c_sc = clayton_tail_scenarios(
                unit_R, theta, S_mc; vols = 0.3, lower_clamp = lo, upper_clamp = hi,
                rng = Xoshiro(300 + Int(theta))
            )
            c1 = Float64[sc[1, 1] for sc in c_sc]
            c2 = Float64[sc[2, 1] for sc in c_sc]
            @test isapprox(mean(c1), 1.0; atol = 0.02)
            tau_theo = theta / (theta + 2.0)
            @test isapprox(_kendall_tau(c1[1:2500], c2[1:2500]), tau_theo; atol = 0.035)
            cl, cu = _empirical_tail_dependence(c1, c2, 0.01)
            lam_l_theo = 2.0^(-1.0 / theta)
            @test isapprox(cl, lam_l_theo; atol = 0.08)
            @test cu < 0.08
            @test cl > cu + 0.5
        end
    end

    @testset "precedent_shock_scenarios and CVaR portfolio integration" begin
        vols_c14 = Float64[0.14, 0.16, 0.18, 0.19, 0.28, 0.3, 0.4, 0.44]
        sc_none = precedent_shock_scenarios(
            base_R, 0.35, 80; shock_group = Int[], vols = vols_c14, rng = Xoshiro(2026)
        )
        sc_sub = precedent_shock_scenarios(
            base_R, 0.35, 80; shock_group = 5:8, vols = vols_c14, rng = Xoshiro(2026)
        )
        mask_58 = Bool[i >= 5 for i in 1:N]
        sc_mask = precedent_shock_scenarios(
            base_R, 0.35, 80; shock_group = mask_58, vols = vols_c14, rng = Xoshiro(2026)
        )
        @test sc_sub == sc_mask
        # Units 1:4 are untouched by the shock on 5:8; shocked scenarios reduce units 5:8
        for s in 1:80
            @test sc_sub[s][1:4, :] == sc_none[s][1:4, :]
            @test all(sc_sub[s][5:8, :] .<= sc_none[s][5:8, :] .+ 1.0e-12)
        end
        @test mean(sum(sc[5:8, :]) for sc in sc_sub) < mean(sum(sc[5:8, :]) for sc in sc_none)

        # Default shock_group = nothing applies shock portfolio-wide
        sc_all = precedent_shock_scenarios(
            base_R, 0.35, 80; vols = vols_c14, rng = Xoshiro(2026)
        )
        @test mean(sum(sc[1:4, :]) for sc in sc_all) < mean(sum(sc[1:4, :]) for sc in sc_none)

        # Direct integration with ConservationProblem + CVaRPortfolioObjective + HiGHS
        costs = Float64[4.2, 4.0, 4.8, 3.8, 5.2, 4.6, 5.8, 5.5]
        targets = AbsoluteTarget([0.85, 0.8, 1.15, 0.95])
        prob_base = ConservationProblem(costs, base_R; targets = targets)
        prob_none = with_scenarios(prob_base, sc_none)
        prob_shock = with_scenarios(prob_base, sc_sub)
        obj = CVaRPortfolioObjective(22.0; alpha = 0.1, lambda = 0.8)
        sol_none = solve_plan(prob_none, obj; optimizer = HiGHS.Optimizer)
        sol_shock = solve_plan(prob_shock, obj; optimizer = HiGHS.Optimizer)
        @test sol_none.status === :optimal
        @test sol_shock.status === :optimal
        @test sol_shock.objective_value >= sol_none.objective_value - 1.0e-9

        # Clayton lower-tail shock elevates CVaR shortfall relative to independent baseline
        sc_ind = clayton_tail_scenarios(base_R, 0.0, 60; vols = vols_c14, rng = Xoshiro(77))
        sc_clay = clayton_tail_scenarios(base_R, 4.0, 60; vols = vols_c14, rng = Xoshiro(77))
        sol_ind = solve_plan(with_scenarios(prob_base, sc_ind), obj; optimizer = HiGHS.Optimizer)
        sol_clay = solve_plan(with_scenarios(prob_base, sc_clay), obj; optimizer = HiGHS.Optimizer)
        @test sol_clay.objective_value > sol_ind.objective_value
    end

    @testset "input validation" begin
        R2 = ones(Float64, 3, 2)
        @test_throws ArgumentError gaussian_copula_scenarios(R2, 1.1, 10)
        @test_throws ArgumentError gaussian_copula_scenarios(R2, -0.5, 10)
        @test_throws ArgumentError gaussian_copula_scenarios(R2, 0.2, 0)
        @test_throws ArgumentError gaussian_copula_scenarios(R2, 0.2, 10; lower_clamp = 2.0, upper_clamp = 1.0)
        @test_throws ArgumentError gaussian_copula_scenarios([-1.0 1.0; 1.0 1.0], 0.2, 10)
        @test_throws PlanSpecificationError gaussian_copula_scenarios(R2, 0.2, 10; vols = [0.1, 0.2])
        @test_throws ArgumentError student_t_copula_scenarios(R2, 0.2, 0.0, 10)
        @test_throws ArgumentError student_t_copula_scenarios(R2, 0.2, -3.0, 10)
        @test_throws ArgumentError clayton_tail_scenarios(R2, -0.1, 10)
        @test_throws ArgumentError precedent_shock_scenarios(R2, 0.2, 10; shock_multiplier = -0.5)
        @test_throws ArgumentError precedent_shock_scenarios(R2, 0.2, 10; shock_group = [0, 2])
        @test_throws PlanSpecificationError precedent_shock_scenarios(R2, 0.2, 10; shock_group = [true, false])
    end
end
