# Conservation planning objective types (solver-agnostic descriptors compiled by
# `build_program` in `src/programs.jl`).

"""
    AbstractConservationObjective

Abstract supertype for conservation planning objectives compiled into a
[`ConservationProgram`](@ref) by [`build_program`](@ref):

- [`MinSetObjective`](@ref): minimum-set reserve selection meeting all targets.
- [`MaxCoverageObjective`](@ref): budget-constrained maximum target coverage.
- [`MinShortfallObjective`](@ref): budget-constrained minimum weighted target shortfall.
- [`MinLargestShortfallObjective`](@ref): budget-constrained minimax (Rawlsian) shortfall.
- [`MaxUtilityObjective`](@ref): budget-constrained maximum weighted feature utility.
- [`CVaRPortfolioObjective`](@ref): scenario-ensemble risk-averse expected + CVaR shortfall.
- [`RobustMinShortfallObjective`](@ref): worst-case scenario shortfall across an ensemble.
"""
abstract type AbstractConservationObjective end

"""
    MinSetObjective()

Minimum-set cover objective (Marxan / `prioritizr`; Beyer et al. 2016):

```math
\\min_{x} \\; \\sum_{i} c_i x_i + \\mathrm{BLM}\\, B(x) + \\lambda_c C(x)
```

subject to meeting every feature target in `prob.targets` (deterministic linear targets
`∑_i r_{ij} x_i ≥ T_j` or exact log-linearized [`ProbabilisticCoverageTarget`](@ref)
persistence targets `1 - ∏_i (1 - p_{ij})^{x_i} ≥ T_j`), lock-in / lock-out status
constraints, and multi-zone exclusivity `∑_z x_{iz} ≤ 1`.
"""
struct MinSetObjective <: AbstractConservationObjective end

"""
    MaxCoverageObjective(budget::Real; mode::Symbol = :capped)

Budget-constrained maximum feature representation / coverage objective under
`∑ c_i x_i ≤ budget`.

Modes:
- `:capped` (default when `prob.targets !== nothing`): maximise weighted representation
  capped at each feature's target, `∑_j w_j y_j - BLM B(x) - λ_c C(x)` with
  `0 ≤ y_j ≤ T_j` and `y_j ≤ ∑_i r_{ij} x_i` (for [`ProbabilisticCoverageTarget`](@ref),
  binary target attainment `y_j ∈ {0, 1}`).
- `:features` (Church et al. 1996 / `prioritizr` maximum features): maximise weighted
  count of features fully meeting their target, `∑_j w_j y_j - BLM B(x) - λ_c C(x)` with
  binary `y_j ∈ {0, 1}` and `∑_i r_{ij} x_i ≥ T_j y_j`.
- `:uncapped` (used automatically when `prob.targets === nothing`): maximise total
  weighted representation `∑_j w_j ∑_i r_{ij} x_i - BLM B(x) - λ_c C(x)`.
"""
struct MaxCoverageObjective <: AbstractConservationObjective
    budget::Float64
    mode::Symbol

    function MaxCoverageObjective(budget::Real; mode::Symbol = :capped)
        b = Float64(budget)
        (isfinite(b) && b >= 0.0) ||
            throw(ArgumentError("budget must be finite and nonnegative, got $budget"))
        mode in (:capped, :features, :uncapped) ||
            throw(ArgumentError("mode must be :capped, :features, or :uncapped, got :$mode"))
        return new(b, mode)
    end
end

"""
    MinShortfallObjective(budget::Real; relative::Bool = true,
                          boundary_scale::Symbol = :raw)

Budget-constrained minimum weighted target shortfall objective (`prioritizr`):

```math
\\min_{x, s \\ge 0} \\; \\sum_{j=1}^{M} w_j \\tilde{s}_j + \\mathrm{BLM}\\, \\tilde{B}(x) + \\lambda_c C(x)
\\quad \\text{s.t.} \\quad \\sum_i r_{ij} x_i + s_j \\ge T_j, \\; \\sum_i c_i x_i \\le B,
```

where `s̃_j = s_j / T_j` when `relative = true` (default, skipped for `T_j = 0`) and
`s̃_j = s_j` when `relative = false`. Supports [`ProbabilisticCoverageTarget`](@ref) in
exact log-failure space.

Keyword `boundary_scale` controls how the boundary penalty term `B̃(x)` is scaled:
- `:raw` (default): unscaled boundary length `B̃(x) = B(x)`.
- `:relative`: normalised by total landscape boundary perimeter
  `B̃(x) = B(x) / max(1.0, sum(B) / 2)`, so textbook BLM values in `0.1–1.0` scale
  naturally against `[0, M]` relative shortfalls instead of collapsing to an empty reserve.
"""
struct MinShortfallObjective <: AbstractConservationObjective
    budget::Float64
    relative::Bool
    boundary_scale::Symbol

    function MinShortfallObjective(
            budget::Real; relative::Bool = true,
            boundary_scale::Symbol = :raw
        )
        b = Float64(budget)
        (isfinite(b) && b >= 0.0) ||
            throw(ArgumentError("budget must be finite and nonnegative, got $budget"))
        boundary_scale in (:raw, :relative) ||
            throw(ArgumentError("boundary_scale must be :raw or :relative, got :$boundary_scale"))
        return new(b, relative, boundary_scale)
    end
end

"""
    MinLargestShortfallObjective(budget::Real; relative::Bool = true,
                                 boundary_scale::Symbol = :raw)

Minimax / Rawlsian equity conservation objective (`prioritizr`): minimise the largest
weighted target shortfall across all features under budget `B`:

```math
\\min_{x, s \\ge 0, t \\ge 0} \\; t + \\mathrm{BLM}\\, \\tilde{B}(x) + \\lambda_c C(x)
\\quad \\text{s.t.} \\quad w_j \\tilde{s}_j \\le t \\; \\forall j,
\\; \\sum_i r_{ij} x_i + s_j \\ge T_j, \\; \\sum_i c_i x_i \\le B.
```

Uses relative shortfall `s̃_j = s_j / T_j` when `relative = true` (default) and absolute
shortfall `s_j` when `relative = false`. Set `boundary_scale = :relative` (default `:raw`)
to divide the boundary expression by `max(1.0, sum(B) / 2)` so textbook BLM values scale
against `[0, 1]` relative minimax shortfalls.
"""
struct MinLargestShortfallObjective <: AbstractConservationObjective
    budget::Float64
    relative::Bool
    boundary_scale::Symbol

    function MinLargestShortfallObjective(
            budget::Real; relative::Bool = true,
            boundary_scale::Symbol = :raw
        )
        b = Float64(budget)
        (isfinite(b) && b >= 0.0) ||
            throw(ArgumentError("budget must be finite and nonnegative, got $budget"))
        boundary_scale in (:raw, :relative) ||
            throw(ArgumentError("boundary_scale must be :raw or :relative, got :$boundary_scale"))
        return new(b, relative, boundary_scale)
    end
end

"""
    MaxUtilityObjective(budget::Real)

Budget-constrained maximum weighted feature utility objective:

```math
\\max_{x} \\; \\sum_{j=1}^{M} w_j \\sum_{i=1}^{N} r_{ij} x_i - \\mathrm{BLM}\\, B(x) - \\lambda_c C(x)
\\quad \\text{s.t.} \\quad \\sum_i c_i x_i \\le B.
```

Supports multi-zone problems (`∑_{i, z} R_{ijz} x_{iz}` under `∑_{i, z} C_{iz} x_{iz} ≤ B`).
Because both cost and utility are additive across disjoint regions when `BLM = 0`, its
regional Pareto frontiers compose exactly via [`convolve_pareto_frontiers`](@ref).
"""
struct MaxUtilityObjective <: AbstractConservationObjective
    budget::Float64

    function MaxUtilityObjective(budget::Real)
        b = Float64(budget)
        (isfinite(b) && b >= 0.0) ||
            throw(ArgumentError("budget must be finite and nonnegative, got $budget"))
        return new(b)
    end
end

"""
    CVaRPortfolioObjective(budget::Real;
                           alpha::Real = 0.2,
                           lambda::Real = 0.5,
                           relative::Bool = true,
                           boundary_scale::Symbol = :raw)

Scenario-ensemble risk-averse reserve portfolio objective using the exact
Rockafellar–Uryasev (2000) linear formulation of Conditional Value-at-Risk (`CVaR_α`)
over climate or SDM uncertainty scenarios `s = 1, …, S` with probabilities `p_s`.

Let `L_s(x) = ∑_j w_j s̃_{js}` be the weighted target shortfall in scenario `s` (where
`∑_i R^{(s)}_{ij} x_i + s_{js} ≥ T_j`). The programme solves:

```math
\\min_{x, s \\ge 0, \\eta, z \\ge 0} \\;
(1 - \\lambda) \\sum_{s=1}^{S} p_s L_s(x)
+ \\lambda \\Bigl(\\eta + \\frac{1}{\\alpha} \\sum_{s=1}^{S} p_s z_s\\Bigr)
+ \\mathrm{BLM}\\, \\tilde{B}(x) + \\lambda_c C(x)
```

subject to `z_s ≥ L_s(x) - η` for every scenario `s` and `∑_i c_i x_i ≤ B`:
- `alpha ∈ (0, 1]`: upper tail probability of worst-case shortfall scenarios (e.g.
  `alpha = 0.2` targets the worst 20% of climate scenarios).
- `lambda ∈ [0, 1]`: weight on `CVaR_α` versus expected shortfall (`lambda = 0` is pure
  risk-neutral expected shortfall; `lambda = 1` is pure `CVaR_α`; as `α ≤ min_s p_s` with
  `lambda = 1`, this coincides with [`RobustMinShortfallObjective`](@ref)).
- `boundary_scale ∈ (:raw, :relative)`: `:raw` (default) uses `B̃(x) = B(x)`; `:relative`
  divides `B(x)` by `max(1.0, sum(B) / 2)`.
"""
struct CVaRPortfolioObjective <: AbstractConservationObjective
    budget::Float64
    alpha::Float64
    lambda::Float64
    relative::Bool
    boundary_scale::Symbol

    function CVaRPortfolioObjective(
            budget::Real; alpha::Real = 0.2, lambda::Real = 0.5,
            relative::Bool = true, boundary_scale::Symbol = :raw
        )
        b = Float64(budget)
        (isfinite(b) && b >= 0.0) ||
            throw(ArgumentError("budget must be finite and nonnegative, got $budget"))
        a = Float64(alpha)
        (isfinite(a) && 0.0 < a <= 1.0) ||
            throw(ArgumentError("alpha must lie in (0, 1], got $alpha"))
        l = Float64(lambda)
        (isfinite(l) && 0.0 <= l <= 1.0) ||
            throw(ArgumentError("lambda must lie in [0, 1], got $lambda"))
        boundary_scale in (:raw, :relative) ||
            throw(ArgumentError("boundary_scale must be :raw or :relative, got :$boundary_scale"))
        return new(b, a, l, relative, boundary_scale)
    end
end

"""
    RobustMinShortfallObjective(budget::Real; relative::Bool = true,
                                boundary_scale::Symbol = :raw)

Worst-case (minimax) scenario-ensemble reserve portfolio objective across climate or SDM
uncertainty scenarios `s = 1, …, S`:

```math
\\min_{x, s \\ge 0, t \\ge 0} \\; t + \\mathrm{BLM}\\, \\tilde{B}(x) + \\lambda_c C(x)
\\quad \\text{s.t.} \\quad L_s(x) \\le t \\; \\forall s, \\; \\sum_i c_i x_i \\le B,
```

where `L_s(x)` is the weighted target shortfall in scenario `s`. Set
`boundary_scale = :relative` (default `:raw`) to normalise `B̃(x) = B(x) / max(1.0, sum(B) / 2)`.
"""
struct RobustMinShortfallObjective <: AbstractConservationObjective
    budget::Float64
    relative::Bool
    boundary_scale::Symbol

    function RobustMinShortfallObjective(
            budget::Real; relative::Bool = true,
            boundary_scale::Symbol = :raw
        )
        b = Float64(budget)
        (isfinite(b) && b >= 0.0) ||
            throw(ArgumentError("budget must be finite and nonnegative, got $budget"))
        boundary_scale in (:raw, :relative) ||
            throw(ArgumentError("boundary_scale must be :raw or :relative, got :$boundary_scale"))
        return new(b, relative, boundary_scale)
    end
end
