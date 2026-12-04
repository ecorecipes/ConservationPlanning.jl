# Correlated systemic-tail-shock scenario generators for risk-averse conservation portfolio
# optimisation (Gaussian copula, Student-t copula, Marshall-Olkin Gamma-frailty Clayton
# copula, and coupled social-licence / regulatory precedent-shock scenarios).

# ==============================================================================
# Pure-Julia special functions and samplers (zero extra package dependencies)
# ==============================================================================

# Wichura (1988) AS 241 rational approximation to the standard normal quantile Φ⁻¹(p),
# accurate to full IEEE 754 Float64 precision over (0, 1).
function _norminvcdf(p::Float64)
    q = p - 0.5
    if abs(q) <= 0.425
        r = 0.180625 - q * q
        num = (
            (
                (
                    (
                        (
                            (
                                (2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r +
                                    6.7265770927008700853e4
                            ) * r + 4.5921953931549871457e4
                        ) * r +
                            1.3731693765509461125e4
                    ) * r + 1.9715909503065514427e3
                ) * r +
                    1.3314166789178437745e2
            ) * r + 3.387132872796366608e0
        )
        den = (
            (
                (
                    (
                        (
                            (
                                (5.226495278852854561e3 * r + 2.8729085735721942674e4) * r +
                                    3.930789580009271061e4
                            ) * r + 2.1213794301586595867e4
                        ) * r +
                            5.3941960214247511077e3
                    ) * r + 6.871870074920579083e2
                ) * r +
                    4.2313330701600911252e1
            ) * r + 1.0
        )
        return q * num / den
    end
    r = q < 0.0 ? p : 1.0 - p
    r = sqrt(-log(r))
    if r <= 5.0
        r = r - 1.6
        num = (
            (
                (
                    (
                        (
                            (
                                (7.7454501427834140764e-4 * r + 2.27238449892691845833e-2) * r +
                                    2.4178072517745061177e-1
                            ) * r + 1.27045825245236838258e0
                        ) * r +
                            3.64784832476320460504e0
                    ) * r + 5.7694972214606914055e0
                ) * r +
                    4.6303378461565452959e0
            ) * r + 1.42343711074968357734e0
        )
        den = (
            (
                (
                    (
                        (
                            (
                                (1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r +
                                    1.51986665636164571966e-2
                            ) * r + 1.4810397642748007459e-1
                        ) * r +
                            6.8976733498510000455e-1
                    ) * r + 1.6763848301838038494e0
                ) * r +
                    2.05319162663775882187e0
            ) * r + 1.0
        )
    else
        r = r - 5.0
        num = (
            (
                (
                    (
                        (
                            (
                                (2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r +
                                    1.2426609473880784386e-3
                            ) * r + 2.6532189526576123093e-2
                        ) * r +
                            2.9656057182850489123e-1
                    ) * r + 1.7848265399172913358e0
                ) * r +
                    5.4637849111641143699e0
            ) * r + 6.6579046435011037772e0
        )
        den = (
            (
                (
                    (
                        (
                            (
                                (2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r +
                                    1.8463183175100546818e-5
                            ) * r + 7.868691311456132591e-4
                        ) * r +
                            1.48753612908506148525e-2
                    ) * r + 1.3692988092273580531e-1
                ) * r +
                    5.9983220655588793769e-1
            ) * r + 1.0
        )
    end
    val = num / den
    return q < 0.0 ? -val : val
end

const _LANCZOS_G = 7.0
const _LANCZOS_COEFFS = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)

function _loggamma(x::Float64)
    if x < 0.5
        return log(pi / sin(pi * x)) - _loggamma(1.0 - x)
    end
    z = x - 1.0
    a = _LANCZOS_COEFFS[1]
    @inbounds for k in 1:8
        a += _LANCZOS_COEFFS[k + 1] / (z + k)
    end
    t = z + _LANCZOS_G + 0.5
    return 0.5 * log(2.0 * pi) + (z + 0.5) * log(t) - t + log(a)
end

function _betacf(a::Float64, b::Float64, x::Float64)
    tiny = 1.0e-30
    eps_tol = 1.0e-14
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    abs(d) < tiny && (d = tiny)
    d = 1.0 / d
    h = d
    for m in 1:400
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        abs(d) < tiny && (d = tiny)
        c = 1.0 + aa / c
        abs(c) < tiny && (c = tiny)
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        abs(d) < tiny && (d = tiny)
        c = 1.0 + aa / c
        abs(c) < tiny && (c = tiny)
        d = 1.0 / d
        del = d * c
        h *= del
        abs(del - 1.0) < eps_tol && break
    end
    return h
end

function _betainc_reg(a::Float64, b::Float64, x::Float64)
    x <= 0.0 && return 0.0
    x >= 1.0 && return 1.0
    lbeta = _loggamma(a) + _loggamma(b) - _loggamma(a + b)
    front = exp(a * log(x) + b * log1p(-x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0)
        return clamp(front * _betacf(a, b, x) / a, 0.0, 1.0)
    else
        return clamp(1.0 - front * _betacf(b, a, 1.0 - x) / b, 0.0, 1.0)
    end
end

function _student_t_cdf(t::Float64, df::Float64)
    t == 0.0 && return 0.5
    x = df / (df + t * t)
    ib = _betainc_reg(0.5 * df, 0.5, x)
    return t > 0.0 ? 1.0 - 0.5 * ib : 0.5 * ib
end

# Marsaglia & Tsang (2000) exact sampler for Gamma(alpha, 1) with alpha >= 1.
function _rand_gamma_ge1(rng::AbstractRNG, alpha::Float64)
    d = alpha - 1.0 / 3.0
    c = 1.0 / sqrt(9.0 * d)
    while true
        x = randn(rng)
        v = 1.0 + c * x
        v <= 0.0 && continue
        v = v * v * v
        u = rand(rng)
        x2 = x * x
        if u < 1.0 - 0.0331 * x2 * x2
            return d * v
        end
        if log(u) < 0.5 * x2 + d * (1.0 - v + log(v))
            return d * v
        end
    end
    return
end

# Sample log(V) where V ~ Gamma(alpha, 1) for any alpha > 0 without underflow.
function _rand_log_gamma(rng::AbstractRNG, alpha::Float64)
    if alpha >= 1.0
        return log(_rand_gamma_ge1(rng, alpha))
    else
        # V = G * U^(1/alpha) with G ~ Gamma(alpha + 1, 1), -log(U) ~ Exp(1).
        g = _rand_gamma_ge1(rng, alpha + 1.0)
        e0 = randexp(rng)
        return log(g) - e0 / alpha
    end
end

function _rand_gamma(rng::AbstractRNG, alpha::Float64)
    if alpha >= 1.0
        return _rand_gamma_ge1(rng, alpha)
    else
        return exp(_rand_log_gamma(rng, alpha))
    end
end

function _log1pexp(x::Float64)
    x > 35.0 && return x
    x < -35.0 && return exp(x)
    return log1p(exp(x))
end

# ==============================================================================
# Shared validation and equicorrelated Gaussian draw helper
# ==============================================================================

function _validate_scenario_inputs(
        base_R::AbstractMatrix{<:Real},
        n_scenarios::Integer,
        vols::Union{Nothing, Real, AbstractVector{<:Real}},
        lower_clamp::Real,
        upper_clamp::Real
    )
    N, M = size(base_R)
    (N >= 1 && M >= 1) ||
        throw(PlanSpecificationError("base_R must have at least 1 unit and 1 feature, got $(size(base_R))"))
    R = Matrix{Float64}(undef, N, M)
    for idx in eachindex(R)
        v = Float64(base_R[idx])
        (isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("base_R entries must be finite and nonnegative, got $(base_R[idx])"))
        R[idx] = v
    end
    S = Int(n_scenarios)
    S >= 1 || throw(ArgumentError("n_scenarios must be >= 1, got $n_scenarios"))

    lo = Float64(lower_clamp)
    hi = Float64(upper_clamp)
    (isfinite(lo) && lo >= 0.0) ||
        throw(ArgumentError("lower_clamp must be finite and nonnegative, got $lower_clamp"))
    (isfinite(hi) && hi >= lo) ||
        throw(ArgumentError("upper_clamp must be finite and >= lower_clamp ($lo), got $upper_clamp"))

    v_vec = if vols === nothing
        fill(0.25, N)
    elseif vols isa Real
        fv = Float64(vols)
        (isfinite(fv) && fv >= 0.0) ||
            throw(ArgumentError("vols must be finite and nonnegative, got $vols"))
        fill(fv, N)
    else
        length(vols) == N ||
            throw(PlanSpecificationError("vols has length $(length(vols)), expected $N"))
        out = Vector{Float64}(undef, N)
        for i in 1:N
            fv = Float64(vols[i])
            (isfinite(fv) && fv >= 0.0) ||
                throw(ArgumentError("vols[$i] must be finite and nonnegative, got $(vols[i])"))
            out[i] = fv
        end
        out
    end
    return R, S, v_vec, lo, hi
end

function _equicorr_factor(N::Int, rho::Real)
    r = Float64(rho)
    isfinite(r) || throw(ArgumentError("rho must be finite, got $rho"))
    if N == 1
        (-1.0 <= r <= 1.0) ||
            throw(ArgumentError("rho must lie in [-1, 1] for N = 1, got $rho"))
        return r, nothing
    end
    min_rho = -1.0 / (N - 1)
    (min_rho < r <= 1.0) ||
        throw(ArgumentError("rho must lie in ($(min_rho), 1.0] for N = $N units, got $rho"))
    if r == 0.0 || r == 1.0
        return r, nothing
    end
    Sigma = fill(r, N, N)
    for i in 1:N
        Sigma[i, i] = 1.0
    end
    L = Matrix{Float64}(cholesky(Symmetric(Sigma)).L)
    return r, L
end

function _draw_equicorr_normal!(
        z::Vector{Float64},
        eps::Vector{Float64},
        rng::AbstractRNG,
        r::Float64,
        L::Union{Nothing, Matrix{Float64}}
    )
    N = length(z)
    if r == 1.0
        z0 = randn(rng)
        fill!(z, z0)
    elseif L === nothing
        randn!(rng, z)
    else
        randn!(rng, eps)
        mul!(z, L, eps)
    end
    return z
end

function _scale_base_matrix(
        R::Matrix{Float64},
        z::Vector{Float64},
        vols::Vector{Float64},
        lo::Float64,
        hi::Float64
    )
    N, M = size(R)
    Rs = Matrix{Float64}(undef, N, M)
    @inbounds for i in 1:N
        vi = vols[i]
        mult = clamp(exp(vi * z[i] - 0.5 * vi * vi), lo, hi)
        for j in 1:M
            Rs[i, j] = R[i, j] * mult
        end
    end
    return Rs
end

# ==============================================================================
# Public scenario generators
# ==============================================================================

"""
    gaussian_copula_scenarios(base_R::AbstractMatrix, rho::Real, n_scenarios::Integer;
                              vols = nothing,
                              lower_clamp::Real = 0.05,
                              upper_clamp::Real = 2.0,
                              rng::AbstractRNG = Xoshiro(2026)) -> Vector{Matrix{Float64}}

Generate `n_scenarios` correlated `N × M` conservation representation scenario matrices from
an equicorrelated Gaussian copula with pairwise linear correlation `rho ∈ (-1/(N-1), 1]`
and unit-mean lognormal unit multipliers:

```math
R^{(s)}_{ij} = R_{ij} \\cdot \\operatorname{clamp}\\!\\left(
  \\exp\\!\\left(\\sigma_i Z^{(s)}_i - \\tfrac{1}{2}\\sigma_i^2\\right),
  \\, \\text{lower\\_clamp}, \\, \\text{upper\\_clamp}
\\right), \\quad Z^{(s)} \\sim \\mathcal{N}(0, \\Sigma(\\rho)).
```

Before clamping, each unit multiplier has analytical mean `1.0`, Spearman rank correlation
`ρ_S = (6/π) arcsin(ρ/2)`, Kendall rank correlation `τ = (2/π) arcsin(ρ)`, and zero tail
dependence (`λ_L = λ_U = 0` for `ρ < 1`).

Keywords:
- `vols`: per-unit lognormal volatility `σ_i ≥ 0` (a length-`N` vector, a scalar broadcast
  across units, or `nothing` for uniform `0.25`).
- `lower_clamp`, `upper_clamp`: nonnegative multiplier bounds (`0 ≤ lower_clamp ≤ upper_clamp`).
- `rng`: random number generator (default `Xoshiro(2026)`).
"""
function gaussian_copula_scenarios(
        base_R::AbstractMatrix{<:Real},
        rho::Real,
        n_scenarios::Integer;
        vols::Union{Nothing, Real, AbstractVector{<:Real}} = nothing,
        lower_clamp::Real = 0.05,
        upper_clamp::Real = 2.0,
        rng::AbstractRNG = Xoshiro(2026)
    )
    R, S, v_vec, lo, hi = _validate_scenario_inputs(
        base_R, n_scenarios, vols, lower_clamp, upper_clamp
    )
    N = size(R, 1)
    r, L = _equicorr_factor(N, rho)
    z = Vector{Float64}(undef, N)
    eps = Vector{Float64}(undef, N)
    scenarios = Vector{Matrix{Float64}}(undef, S)
    for s in 1:S
        _draw_equicorr_normal!(z, eps, rng, r, L)
        scenarios[s] = _scale_base_matrix(R, z, v_vec, lo, hi)
    end
    return scenarios
end

"""
    student_t_copula_scenarios(base_R::AbstractMatrix, rho::Real, df::Real,
                               n_scenarios::Integer;
                               vols = nothing,
                               lower_clamp::Real = 0.05,
                               upper_clamp::Real = 2.0,
                               rng::AbstractRNG = Xoshiro(2026)) -> Vector{Matrix{Float64}}

Generate `n_scenarios` correlated `N × M` conservation representation scenario matrices from
an equicorrelated Student-`t` copula with dispersion correlation `rho ∈ (-1/(N-1), 1]` and
degrees of freedom `df > 0`, mapped onto identical unit-mean lognormal marginals.

Each scenario draws `Z ~ N(0, Σ(ρ))` and independent `W ~ χ²(df)`, sets
`T_i = Z_i / √(W / df)`, converts to uniform copula marginals `U_i = F_{t,df}(T_i)`, maps to
standard normal scores `z_i = Φ⁻¹(U_i)`, and scales row `i` of `base_R` by
`clamp(exp(σ_i z_i - 0.5 σ_i²), lower_clamp, upper_clamp)`.

Compared with [`gaussian_copula_scenarios`](@ref), the Student-`t` copula preserves the same
Kendall rank correlation `τ = (2/π) arcsin(ρ)` while introducing heavy symmetric upper- and
lower-tail dependence:

```math
\\lambda_L = \\lambda_U = 2\\, F_{t,\\, \\nu + 1}\\!\\left(
  -\\sqrt{\\frac{(\\nu + 1)(1 - \\rho)}{1 + \\rho}}
\\right) > 0,
```

causing simultaneous multi-unit ecological shortfalls to cluster in the extremes.
"""
function student_t_copula_scenarios(
        base_R::AbstractMatrix{<:Real},
        rho::Real,
        df::Real,
        n_scenarios::Integer;
        vols::Union{Nothing, Real, AbstractVector{<:Real}} = nothing,
        lower_clamp::Real = 0.05,
        upper_clamp::Real = 2.0,
        rng::AbstractRNG = Xoshiro(2026)
    )
    nu = Float64(df)
    (isfinite(nu) && nu > 0.0) ||
        throw(ArgumentError("df must be finite and positive, got $df"))
    R, S, v_vec, lo, hi = _validate_scenario_inputs(
        base_R, n_scenarios, vols, lower_clamp, upper_clamp
    )
    N = size(R, 1)
    r, L = _equicorr_factor(N, rho)
    z = Vector{Float64}(undef, N)
    eps = Vector{Float64}(undef, N)
    scenarios = Vector{Matrix{Float64}}(undef, S)
    half_nu = 0.5 * nu
    u_lo = 1.0e-15
    u_hi = 1.0 - 1.0e-15
    for s in 1:S
        _draw_equicorr_normal!(z, eps, rng, r, L)
        # W ~ χ²(nu) = 2 * Gamma(nu/2, 1) ⇒ √(W / nu) = √(Gamma(nu/2, 1) / (nu/2)).
        scale = sqrt(_rand_gamma(rng, half_nu) / half_nu)
        @inbounds for i in 1:N
            u = clamp(_student_t_cdf(z[i] / scale, nu), u_lo, u_hi)
            z[i] = _norminvcdf(u)
        end
        scenarios[s] = _scale_base_matrix(R, z, v_vec, lo, hi)
    end
    return scenarios
end

"""
    clayton_tail_scenarios(base_R::AbstractMatrix, theta::Real, n_scenarios::Integer;
                           vols = nothing,
                           lower_clamp::Real = 0.05,
                           upper_clamp::Real = 2.0,
                           rng::AbstractRNG = Xoshiro(2026)) -> Vector{Matrix{Float64}}

Generate `n_scenarios` correlated `N × M` conservation representation scenario matrices with
asymmetric lower-tail systemic shock dependence using the exact Marshall–Olkin (1988)
Gamma-frailty Clayton copula with parameter `theta ≥ 0`.

For `theta > 0`, each scenario draws a common frailty `V ~ Gamma(1/θ, 1)` (in log space to
prevent underflow for large `θ`) and independent `E_i ~ Exp(1)`, sets
`U_i = (1 + E_i / V)^(-1/θ)`, transforms to standard normal scores `z_i = Φ⁻¹(U_i)`, and
scales row `i` of `base_R` by `clamp(exp(σ_i z_i - 0.5 σ_i²), lower_clamp, upper_clamp)`.
At `theta == 0`, units are independent (`τ = 0`, `λ_L = 0`).

Analytical dependence properties before clamping:
- Kendall's tau: `τ = θ / (θ + 2)`.
- Lower-tail dependence: `λ_L = 2^(-1/θ)` (simultaneous crash risk across units).
- Upper-tail dependence: `λ_U = 0` (asymmetric: favourable outcomes do not cluster in the
  upper tail).
"""
function clayton_tail_scenarios(
        base_R::AbstractMatrix{<:Real},
        theta::Real,
        n_scenarios::Integer;
        vols::Union{Nothing, Real, AbstractVector{<:Real}} = nothing,
        lower_clamp::Real = 0.05,
        upper_clamp::Real = 2.0,
        rng::AbstractRNG = Xoshiro(2026)
    )
    th = Float64(theta)
    (isfinite(th) && th >= 0.0) ||
        throw(ArgumentError("theta must be finite and nonnegative, got $theta"))
    R, S, v_vec, lo, hi = _validate_scenario_inputs(
        base_R, n_scenarios, vols, lower_clamp, upper_clamp
    )
    N = size(R, 1)
    z = Vector{Float64}(undef, N)
    scenarios = Vector{Matrix{Float64}}(undef, S)
    if th == 0.0
        for s in 1:S
            randn!(rng, z)
            scenarios[s] = _scale_base_matrix(R, z, v_vec, lo, hi)
        end
        return scenarios
    end
    inv_th = 1.0 / th
    u_lo = 1.0e-15
    u_hi = 1.0 - 1.0e-15
    for s in 1:S
        log_v = _rand_log_gamma(rng, inv_th)
        @inbounds for i in 1:N
            ei = randexp(rng)
            log_u = -inv_th * _log1pexp(log(ei) - log_v)
            u = clamp(exp(log_u), u_lo, u_hi)
            z[i] = _norminvcdf(u)
        end
        scenarios[s] = _scale_base_matrix(R, z, v_vec, lo, hi)
    end
    return scenarios
end

function _resolve_shock_mask(shock_group, N::Int)
    shock_group === nothing && return trues(N)
    if shock_group isa AbstractVector{Bool}
        length(shock_group) == N ||
            throw(PlanSpecificationError("boolean shock_group has length $(length(shock_group)), expected $N"))
        return BitVector(shock_group)
    end
    mask = falses(N)
    for idx in shock_group
        idx isa Integer ||
            throw(ArgumentError("shock_group elements must be integer unit indices or a boolean vector, got $(typeof(idx))"))
        k = Int(idx)
        (1 <= k <= N) ||
            throw(ArgumentError("shock_group index $k out of bounds for $N planning units"))
        mask[k] = true
    end
    return mask
end

"""
    precedent_shock_scenarios(base_R::AbstractMatrix, rho::Real, n_scenarios::Integer;
                              shock_group = nothing,
                              shock_threshold::Real = -1.65,
                              shock_multiplier::Real = 0.45,
                              vols = nothing,
                              lower_clamp::Real = 0.12,
                              upper_clamp::Real = 1.45,
                              rng::AbstractRNG = Xoshiro(2026)) -> Vector{Matrix{Float64}}

Generate `n_scenarios` correlated `N × M` representation scenarios combining an equicorrelated
Gaussian copula (`rho ∈ (-1/(N-1), 1]`) with a coupled systemic / regulatory precedent shock.

In each scenario `s`, a latent Gaussian vector `z ~ N(0, Σ(ρ))` is drawn. Whenever any unit
suffers an extreme adverse draw (`minimum(z) < shock_threshold`, default `-1.65`), every
unit in `shock_group` receives an additional multiplicative penalty `shock_multiplier`
(default `0.45`) before clamping to `[lower_clamp, upper_clamp]`.

Keywords:
- `shock_group`: `nothing` (default; applies the spillover shock to all `N` units), an
  iterable/range of 1-based unit indices (e.g. `5:8` to restrict spillover to a biotech or
  intervention class, or `Int[]` to disable the shock), or a length-`N` boolean mask.
- `shock_threshold`: standard-normal trigger threshold for `minimum(z)` (default `-1.65`).
- `shock_multiplier`: nonnegative multiplicative penalty applied to `shock_group` when
  triggered (default `0.45`).
- `vols`: per-unit volatility vector, scalar, or `nothing` (default uniform `0.25`).
- `lower_clamp`, `upper_clamp`: multiplier bounds (defaults `0.12` and `1.45`).
- `rng`: random number generator (default `Xoshiro(2026)`).
"""
function precedent_shock_scenarios(
        base_R::AbstractMatrix{<:Real},
        rho::Real,
        n_scenarios::Integer;
        shock_group = nothing,
        shock_threshold::Real = -1.65,
        shock_multiplier::Real = 0.45,
        vols::Union{Nothing, Real, AbstractVector{<:Real}} = nothing,
        lower_clamp::Real = 0.12,
        upper_clamp::Real = 1.45,
        rng::AbstractRNG = Xoshiro(2026)
    )
    thr = Float64(shock_threshold)
    isfinite(thr) ||
        throw(ArgumentError("shock_threshold must be finite, got $shock_threshold"))
    smult = Float64(shock_multiplier)
    (isfinite(smult) && smult >= 0.0) ||
        throw(ArgumentError("shock_multiplier must be finite and nonnegative, got $shock_multiplier"))
    R, S, v_vec, lo, hi = _validate_scenario_inputs(
        base_R, n_scenarios, vols, lower_clamp, upper_clamp
    )
    N, M = size(R)
    mask = _resolve_shock_mask(shock_group, N)
    r, L = _equicorr_factor(N, rho)
    z = Vector{Float64}(undef, N)
    eps = Vector{Float64}(undef, N)
    scenarios = Vector{Matrix{Float64}}(undef, S)
    for s in 1:S
        _draw_equicorr_normal!(z, eps, rng, r, L)
        triggered = minimum(z) < thr
        Rs = Matrix{Float64}(undef, N, M)
        @inbounds for i in 1:N
            vi = v_vec[i]
            mult = exp(vi * z[i] - 0.5 * vi * vi)
            if triggered && mask[i]
                mult *= smult
            end
            mult = clamp(mult, lo, hi)
            for j in 1:M
                Rs[i, j] = R[i, j] * mult
            end
        end
        scenarios[s] = Rs
    end
    return scenarios
end
