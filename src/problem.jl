# Core immutable problem types, targets, multi-zone specifications, spatial matrices, and
# problem evaluation helpers.

const _VALID_STATUS = (:available, :locked_in, :locked_out)

# ==============================================================================
# Targets
# ==============================================================================

"""
    AbstractTarget

Abstract supertype for conservation feature targets: [`RelativeTarget`](@ref),
[`AbsoluteTarget`](@ref), and [`ProbabilisticCoverageTarget`](@ref).
"""
abstract type AbstractTarget end

"""
    RelativeTarget(fraction::Real)
    RelativeTarget(fractions::AbstractVector{<:Real})

Relative representation target requiring a fraction `τ_j ∈ [0, 1]` of the total available
amount of each biodiversity feature `j`.

A scalar `fraction` is broadcast to every feature when the target is resolved against a
[`ConservationProblem`](@ref). For a single-zone problem with representation matrix `R`,
feature `j` requires `T_j = τ_j * sum(R[:, j])`. For a multi-zone problem with zone
contributions `R[i, j, z]`, the reference total is `sum_i max_z R[i, j, z]`.
"""
struct RelativeTarget <: AbstractTarget
    fractions::Vector{Float64}
    uniform::Bool

    function RelativeTarget(fractions::AbstractVector{<:Real}; uniform::Bool = false)
        isempty(fractions) &&
            throw(PlanSpecificationError("RelativeTarget requires at least one fraction"))
        vals = Vector{Float64}(undef, length(fractions))
        for (j, v) in enumerate(fractions)
            fv = Float64(v)
            (isfinite(fv) && 0.0 <= fv <= 1.0) ||
                throw(ArgumentError("RelativeTarget fraction[$j] must lie in [0, 1], got $v"))
            vals[j] = fv
        end
        return new(vals, uniform)
    end
end

function RelativeTarget(fraction::Real)
    return RelativeTarget(Float64[Float64(fraction)]; uniform = true)
end

function Base.:(==)(a::RelativeTarget, b::RelativeTarget)
    return a.uniform == b.uniform && a.fractions == b.fractions
end

"""
    AbsoluteTarget(amount::Real)
    AbsoluteTarget(amounts::AbstractVector{<:Real})

Absolute representation target requiring at least `T_j ≥ 0` units of each biodiversity
feature `j`. A scalar `amount` is broadcast to every feature when resolved against a
[`ConservationProblem`](@ref).
"""
struct AbsoluteTarget <: AbstractTarget
    amounts::Vector{Float64}
    uniform::Bool

    function AbsoluteTarget(amounts::AbstractVector{<:Real}; uniform::Bool = false)
        isempty(amounts) &&
            throw(PlanSpecificationError("AbsoluteTarget requires at least one amount"))
        vals = Vector{Float64}(undef, length(amounts))
        for (j, v) in enumerate(amounts)
            fv = Float64(v)
            (isfinite(fv) && fv >= 0.0) ||
                throw(ArgumentError("AbsoluteTarget amount[$j] must be finite and nonnegative, got $v"))
            vals[j] = fv
        end
        return new(vals, uniform)
    end
end

function AbsoluteTarget(amount::Real)
    return AbsoluteTarget(Float64[Float64(amount)]; uniform = true)
end

function Base.:(==)(a::AbsoluteTarget, b::AbsoluteTarget)
    return a.uniform == b.uniform && a.amounts == b.amounts
end

"""
    ProbabilisticCoverageTarget(threshold::Real)
    ProbabilisticCoverageTarget(thresholds::AbstractVector{<:Real})

Probabilistic species-persistence target via exact log-linearization (Haight, ReVelle & Snyder 2000; probabilistic coverage context: Polasky et al. 2000; Camm et al. 2002;
Moilanen et al. 2006) for species distribution model (SDM) occurrence probabilities
`p_{ij} ∈ [0, 1]`.

Assuming conditional independence across planning units, selecting binary units
`x ∈ {0, 1}^N` yields persistence probability

```math
P_j(x) = 1 - \\prod_{i=1}^{N} (1 - p_{ij})^{x_i} \\ge T_j,
```

which admits the exact linear reformulation in log-failure space

```math
\\sum_{i : p_{ij} < 1} \\bigl(-\\log(1 - p_{ij})\\bigr) x_i
+ \\sum_{i : p_{ij} = 1} \\bigl(-\\log(1 - T_j)\\bigr) x_i
\\;\\ge\\; -\\log(1 - T_j)
```

for every feature `j` with `T_j ∈ [0, 1)` (and `∑_{i: p_{ij} = 1} x_i ≥ 1` when `T_j = 1`).
"""
struct ProbabilisticCoverageTarget <: AbstractTarget
    thresholds::Vector{Float64}
    uniform::Bool

    function ProbabilisticCoverageTarget(
            thresholds::AbstractVector{<:Real};
            uniform::Bool = false
        )
        isempty(thresholds) &&
            throw(PlanSpecificationError("ProbabilisticCoverageTarget requires at least one threshold"))
        vals = Vector{Float64}(undef, length(thresholds))
        for (j, v) in enumerate(thresholds)
            fv = Float64(v)
            (isfinite(fv) && 0.0 <= fv <= 1.0) ||
                throw(ArgumentError("ProbabilisticCoverageTarget threshold[$j] must lie in [0, 1], got $v"))
            vals[j] = fv
        end
        return new(vals, uniform)
    end
end

function ProbabilisticCoverageTarget(threshold::Real)
    return ProbabilisticCoverageTarget(Float64[Float64(threshold)]; uniform = true)
end

function Base.:(==)(a::ProbabilisticCoverageTarget, b::ProbabilisticCoverageTarget)
    return a.uniform == b.uniform && a.thresholds == b.thresholds
end

const _TargetUnion = Union{
    Nothing, RelativeTarget, AbsoluteTarget,
    ProbabilisticCoverageTarget,
}

# ==============================================================================
# Multi-zone specification
# ==============================================================================

"""
    ZoneSpec(zone_names, costs, contributions;
             zone_boundary = nothing, locked_zones = nothing)

Immutable multi-zone spatial planning specification (Watts et al. 2009; Hanson et al. 2025)
over `N` planning units, `M` biodiversity features, and `Z` mutually exclusive management
zones (for example, strict sanctuary, sustainable harvest, and active restoration).

Fields:
- `zone_names::Vector{Symbol}`: distinct labels for the `Z` zones.
- `costs::Matrix{Float64}`: `N × Z` nonnegative costs `C[i, z]` of assigning planning unit
  `i` to zone `z`.
- `contributions::Array{Float64,3}`: `N × M × Z` nonnegative feature contributions
  `R[i, j, z]` when unit `i` is assigned to zone `z`.
- `zone_boundary::Matrix{Float64}`: symmetric `Z × Z` nonnegative zone-boundary weight
  matrix (`Z[z₁, z₂]`), defaulting to the `Z × Z` identity matrix (boundary cancellation
  within the same zone only). Diagonal entry `Z[z, z]` scales the perimeter of zone `z`
  and off-diagonal `Z[z₁, z₂]` scales boundary sharing between adjacent units in zones
  `z₁` and `z₂`.
- `locked_zones::Vector{Union{Nothing,Symbol}}`: length-`N` vector locking unit `i` to a
  named zone (`Symbol`), or `nothing` if unlocked.
"""
struct ZoneSpec
    zone_names::Vector{Symbol}
    costs::Matrix{Float64}
    contributions::Array{Float64, 3}
    zone_boundary::Matrix{Float64}
    locked_zones::Vector{Union{Nothing, Symbol}}

    function ZoneSpec(
            zone_names::AbstractVector, costs::AbstractMatrix{<:Real},
            contributions::AbstractArray{<:Real, 3};
            zone_boundary::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
            locked_zones::Union{Nothing, AbstractVector} = nothing
        )
        znames = Symbol[Symbol(z) for z in zone_names]
        Z = length(znames)
        Z >= 1 || throw(PlanSpecificationError("ZoneSpec requires at least one zone"))
        allunique(znames) ||
            throw(PlanSpecificationError("zone_names must be distinct: $znames"))
        N, Zc = size(costs)
        N >= 1 ||
            throw(PlanSpecificationError("ZoneSpec requires at least one planning unit"))
        Zc == Z ||
            throw(PlanSpecificationError("costs has $Zc columns for $Z zones"))
        Nc, M, Zk = size(contributions)
        (Nc == N && Zk == Z && M >= 1) ||
            throw(
            PlanSpecificationError(
                "contributions has size $(size(contributions)), " *
                    "expected ($N, M≥1, $Z)"
            )
        )
        C = Matrix{Float64}(undef, N, Z)
        for idx in eachindex(C)
            v = Float64(costs[idx])
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("zone costs must be finite and nonnegative, got $(costs[idx])"))
            C[idx] = v
        end
        R = Array{Float64, 3}(undef, N, M, Z)
        for idx in eachindex(R)
            v = Float64(contributions[idx])
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("zone contributions must be finite and nonnegative, got $(contributions[idx])"))
            R[idx] = v
        end
        ZB = if zone_boundary === nothing
            Matrix{Float64}(I, Z, Z)
        else
            size(zone_boundary) == (Z, Z) ||
                throw(PlanSpecificationError("zone_boundary must be $Z × $Z, got $(size(zone_boundary))"))
            B = Matrix{Float64}(zone_boundary)
            all(x -> isfinite(x) && x >= 0.0, B) ||
                throw(ArgumentError("zone_boundary entries must be finite and nonnegative"))
            maximum(abs.(B .- transpose(B))) <= 1.0e-10 ||
                throw(PlanSpecificationError("zone_boundary must be symmetric"))
            0.5 .* (B .+ transpose(B))
        end
        lz = Vector{Union{Nothing, Symbol}}(undef, N)
        if locked_zones === nothing
            fill!(lz, nothing)
        else
            length(locked_zones) == N ||
                throw(PlanSpecificationError("locked_zones has length $(length(locked_zones)), expected $N"))
            zset = Set(znames)
            for i in 1:N
                v = locked_zones[i]
                if v === nothing
                    lz[i] = nothing
                else
                    sv = Symbol(v)
                    sv in zset ||
                        throw(PlanSpecificationError("locked_zones[$i] = :$sv is not among zones $znames"))
                    lz[i] = sv
                end
            end
        end
        return new(znames, C, R, ZB, lz)
    end
end

# ==============================================================================
# ConservationProblem
# ==============================================================================

function _validate_boundary_matrix(B::AbstractMatrix{<:Real}, N::Int)
    size(B) == (N, N) ||
        throw(PlanSpecificationError("boundary_matrix must be $N × $N, got $(size(B))"))
    S = SparseMatrixCSC{Float64, Int}(B)
    for v in nonzeros(S)
        (isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("boundary_matrix entries must be finite and nonnegative, got $v"))
    end
    diff_norm = isempty(nonzeros(S)) ? 0.0 :
        maximum(abs, nonzeros(S - transpose(S)); init = 0.0)
    diff_norm <= 1.0e-10 ||
        throw(PlanSpecificationError("boundary_matrix must be symmetric (max asymmetry = $diff_norm)"))
    return dropzeros!(0.5 .* (S .+ SparseMatrixCSC{Float64, Int}(transpose(S))))
end

function _validate_connectivity_matrix(W::AbstractMatrix{<:Real}, N::Int)
    size(W) == (N, N) ||
        throw(PlanSpecificationError("connectivity_matrix must be $N × $N, got $(size(W))"))
    S = SparseMatrixCSC{Float64, Int}(W)
    for v in nonzeros(S)
        (isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("connectivity_matrix entries must be finite and nonnegative, got $v"))
    end
    # Zero diagonal so self-loops never contribute spurious penalties.
    I_idx, J_idx, V_val = findnz(S)
    keep = I_idx .!= J_idx
    return sparse(I_idx[keep], J_idx[keep], V_val[keep], N, N)
end

"""
    SignedConnectivityPenalty(W_pos, W_neg; positive_penalty = 1.0,
                              negative_penalty = 1.0, asymmetric_positive = true)
    SignedConnectivityPenalty(W_signed; positive_penalty = 1.0,
                              negative_penalty = positive_penalty,
                              asymmetric_positive = true)

Signed corridor connectivity penalty supporting **both** beneficial dispersal/rescue
corridors (`positive_weights`, `W⁺ ≥ 0`) and antagonistic containment/spillover corridors
(`negative_weights`, `W⁻ ≥ 0`, where connectivity enables pathogen leakage or maladaptive
strain spillover into refuges).

For a selection vector `x ∈ [0, 1]^N`:
- Positive corridors penalise broken beneficial links:
  - Asymmetric (`asymmetric_positive = true`, default):
    ``C_+(x) = \\sum_{i \\ne k} W^+_{ik} (x_k - \\min(x_i, x_k))``;
  - Symmetric (`asymmetric_positive = false`):
    ``C_+(x) = \\sum_{i < k} (W^+_{ik} + W^+_{ki}) (x_i + x_k - 2 \\min(x_i, x_k))``.
- Negative corridors penalise co-selecting hazardous/spillover-linked units:
  ``C_-(x) = \\sum_{i \\ne k} W^-_{ik} \\min(x_i, x_k)`` (equal to
  ``\\sum_{i \\ne k} W^-_{ik} x_i x_k`` on binary `x ∈ {0, 1}^N`).
- Total penalty: `positive_penalty * C_+(x) + negative_penalty * C_-(x)`.

Attach to a [`ConservationProblem`](@ref) via [`with_connectivity_penalty`](@ref) or the
`signed_connectivity` keyword argument.
"""
struct SignedConnectivityPenalty
    positive_weights::SparseMatrixCSC{Float64, Int}
    negative_weights::SparseMatrixCSC{Float64, Int}
    positive_penalty::Float64
    negative_penalty::Float64
    asymmetric_positive::Bool

    function SignedConnectivityPenalty(
            W_pos::AbstractMatrix{<:Real},
            W_neg::AbstractMatrix{<:Real};
            positive_penalty::Real = 1.0,
            negative_penalty::Real = 1.0,
            asymmetric_positive::Bool = true
        )
        N, Nc = size(W_pos)
        (N >= 1 && N == Nc) ||
            throw(PlanSpecificationError("positive_weights must be a non-empty square matrix, got $(size(W_pos))"))
        size(W_neg) == (N, N) ||
            throw(PlanSpecificationError("negative_weights must match positive_weights size ($N, $N), got $(size(W_neg))"))
        lp = Float64(positive_penalty)
        ln = Float64(negative_penalty)
        (isfinite(lp) && lp >= 0.0) ||
            throw(ArgumentError("positive_penalty must be finite and nonnegative, got $positive_penalty"))
        (isfinite(ln) && ln >= 0.0) ||
            throw(ArgumentError("negative_penalty must be finite and nonnegative, got $negative_penalty"))
        Wp = _validate_connectivity_matrix(W_pos, N)
        Wn = _validate_connectivity_matrix(W_neg, N)
        return new(Wp, Wn, lp, ln, asymmetric_positive)
    end
end

function SignedConnectivityPenalty(
        W_signed::AbstractMatrix{<:Real};
        positive_penalty::Real = 1.0,
        negative_penalty::Real = positive_penalty,
        asymmetric_positive::Bool = true
    )
    N, Nc = size(W_signed)
    (N >= 1 && N == Nc) ||
        throw(PlanSpecificationError("W_signed must be a non-empty square matrix, got $(size(W_signed))"))
    S = SparseMatrixCSC{Float64, Int}(W_signed)
    I_p = Int[]
    J_p = Int[]
    V_p = Float64[]
    I_n = Int[]
    J_n = Int[]
    V_n = Float64[]
    I_all, J_all, V_all = findnz(S)
    for idx in eachindex(V_all)
        v = V_all[idx]
        isfinite(v) || throw(ArgumentError("W_signed entries must be finite, got $v"))
        i = I_all[idx]
        j = J_all[idx]
        i == j && continue
        if v > 0.0
            push!(I_p, i)
            push!(J_p, j)
            push!(V_p, v)
        elseif v < 0.0
            push!(I_n, i)
            push!(J_n, j)
            push!(V_n, -v)
        end
    end
    Wp = sparse(I_p, J_p, V_p, N, N)
    Wn = sparse(I_n, J_n, V_n, N, N)
    return SignedConnectivityPenalty(
        Wp, Wn;
        positive_penalty = positive_penalty,
        negative_penalty = negative_penalty,
        asymmetric_positive = asymmetric_positive
    )
end

function _validate_target_dim(targets::_TargetUnion, M::Int)
    targets === nothing && return nothing
    if targets isa RelativeTarget
        targets.uniform || length(targets.fractions) == M ||
            throw(PlanSpecificationError("RelativeTarget has $(length(targets.fractions)) entries for $M features"))
    elseif targets isa AbsoluteTarget
        targets.uniform || length(targets.amounts) == M ||
            throw(PlanSpecificationError("AbsoluteTarget has $(length(targets.amounts)) entries for $M features"))
    elseif targets isa ProbabilisticCoverageTarget
        targets.uniform || length(targets.thresholds) == M ||
            throw(PlanSpecificationError("ProbabilisticCoverageTarget has $(length(targets.thresholds)) entries for $M features"))
    end
    return targets
end

"""
    ConservationProblem(costs, representation;
                        unit_names = nothing,
                        feature_names = nothing,
                        status = nothing,
                        feature_weights = nothing,
                        targets = nothing,
                        boundary_matrix = nothing,
                        boundary_penalty = 0.0,
                        connectivity_matrix = nothing,
                        connectivity_penalty = 0.0,
                        zones = nothing,
                        scenarios = nothing,
                        scenario_names = nothing,
                        scenario_weights = nothing,
                        objective = nothing)
    ConservationProblem(zones::ZoneSpec; kwargs...)

Immutable specification of a spatial conservation planning problem over `N` planning units
and `M` biodiversity features.

Fields:
- `unit_names::Vector{Symbol}`: unique planning-unit identifiers (`:pu_1, ..., :pu_N` by
  default).
- `costs::Vector{Float64}`: nonnegative acquisition/management cost `c_i` of each unit.
- `status::Vector{Symbol}`: per-unit availability, each `:available`, `:locked_in`, or
  `:locked_out`.
- `feature_names::Vector{Symbol}`: unique biodiversity feature identifiers
  (`:f_1, ..., :f_M` by default).
- `representation::SparseMatrixCSC{Float64,Int}`: `N × M` nonnegative feature
  representation matrix `R[i, j]` (or SDM occurrence probabilities `p_{ij} ∈ [0, 1]` when
  paired with [`ProbabilisticCoverageTarget`](@ref)).
- `feature_weights::Vector{Float64}`: positive feature importance weights `w_j` (default
  ones).
- `targets`: optional [`RelativeTarget`](@ref), [`AbsoluteTarget`](@ref), or
  [`ProbabilisticCoverageTarget`](@ref).
- `boundary_matrix`: optional symmetric `N × N` sparse matrix where diagonal `B[i, i]` is
  the external perimeter of planning unit `i` and off-diagonal `B[i, k]` (`i ≠ k`) is the
  shared border length between units `i` and `k` (Marxan / `prioritizr` convention).
- `boundary_penalty::Float64`: nonnegative Boundary Length Modifier (`BLM ≥ 0`).
- `connectivity_matrix`: optional `N × N` nonnegative (possibly asymmetric) sparse matrix
  where `W[i, k]` weights the directed link from unit `i` to unit `k` (for example,
  upstream reach `i` flowing into downstream reach `k`).
- `connectivity_penalty::Float64`: nonnegative connectivity penalty weight (`λ_c ≥ 0`).
- `zones`: optional [`ZoneSpec`](@ref) for multi-zone spatial planning.
- `scenarios`: optional ensemble `Vector{Matrix{Float64}}` of `S` alternative `N × M`
  representation matrices representing climate or SDM uncertainty, paired with
  `scenario_names` and normalised probabilities `scenario_weights`.
- `objective`: optional default [`AbstractConservationObjective`](@ref) attached to the
  problem so [`solve_plan`](@ref)`(prob; optimizer)` and
  [`conception_reserve_audit`](@ref) can solve `prob` directly without restating its
  objective.
"""
struct ConservationProblem
    unit_names::Vector{Symbol}
    costs::Vector{Float64}
    status::Vector{Symbol}
    feature_names::Vector{Symbol}
    representation::SparseMatrixCSC{Float64, Int}
    feature_weights::Vector{Float64}
    targets::_TargetUnion
    boundary_matrix::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    boundary_penalty::Float64
    connectivity_matrix::Union{Nothing, SparseMatrixCSC{Float64, Int}}
    connectivity_penalty::Float64
    signed_connectivity::Union{Nothing, SignedConnectivityPenalty}
    zones::Union{Nothing, ZoneSpec}
    scenarios::Union{Nothing, Vector{Matrix{Float64}}}
    scenario_names::Vector{Symbol}
    scenario_weights::Vector{Float64}
    objective::Union{Nothing, AbstractConservationObjective}

    function ConservationProblem(
            costs::AbstractVector{<:Real},
            representation::AbstractMatrix{<:Real};
            unit_names::Union{Nothing, AbstractVector} = nothing,
            feature_names::Union{Nothing, AbstractVector} = nothing,
            status::Union{Nothing, AbstractVector} = nothing,
            feature_weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
            targets::_TargetUnion = nothing,
            boundary_matrix::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
            boundary_penalty::Real = 0.0,
            connectivity_matrix::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
            connectivity_penalty::Real = 0.0,
            signed_connectivity::Union{Nothing, SignedConnectivityPenalty} = nothing,
            zones::Union{Nothing, ZoneSpec} = nothing,
            scenarios::Union{
                Nothing,
                AbstractVector{<:AbstractMatrix{<:Real}},
            } = nothing,
            scenario_names::Union{Nothing, AbstractVector} = nothing,
            scenario_weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
            objective::Union{Nothing, AbstractConservationObjective} = nothing
        )
        N = length(costs)
        N >= 1 ||
            throw(PlanSpecificationError("ConservationProblem requires at least one planning unit"))
        Nr, M = size(representation)
        Nr == N ||
            throw(PlanSpecificationError("representation has $Nr rows for $N planning units"))
        M >= 1 ||
            throw(PlanSpecificationError("ConservationProblem requires at least one feature"))

        c = Vector{Float64}(undef, N)
        for i in 1:N
            v = Float64(costs[i])
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("costs[$i] must be finite and nonnegative, got $(costs[i])"))
            c[i] = v
        end

        R = dropzeros!(SparseMatrixCSC{Float64, Int}(representation))
        for v in nonzeros(R)
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("representation entries must be finite and nonnegative, got $v"))
        end

        unames = unit_names === nothing ? [Symbol(:pu_, i) for i in 1:N] :
            Symbol[Symbol(u) for u in unit_names]
        length(unames) == N ||
            throw(PlanSpecificationError("unit_names has length $(length(unames)), expected $N"))
        allunique(unames) ||
            throw(PlanSpecificationError("unit_names must be distinct"))

        fnames = feature_names === nothing ? [Symbol(:f_, j) for j in 1:M] :
            Symbol[Symbol(f) for f in feature_names]
        length(fnames) == M ||
            throw(PlanSpecificationError("feature_names has length $(length(fnames)), expected $M"))
        allunique(fnames) ||
            throw(PlanSpecificationError("feature_names must be distinct"))

        st = if status === nothing
            fill(:available, N)
        else
            length(status) == N ||
                throw(PlanSpecificationError("status has length $(length(status)), expected $N"))
            out = Vector{Symbol}(undef, N)
            for i in 1:N
                s = Symbol(status[i])
                s in _VALID_STATUS ||
                    throw(ArgumentError("status[$i] must be one of $_VALID_STATUS, got :$s"))
                out[i] = s
            end
            out
        end

        fw = if feature_weights === nothing
            ones(Float64, M)
        else
            length(feature_weights) == M ||
                throw(PlanSpecificationError("feature_weights has length $(length(feature_weights)), expected $M"))
            out = Vector{Float64}(undef, M)
            for j in 1:M
                v = Float64(feature_weights[j])
                (isfinite(v) && v > 0.0) ||
                    throw(ArgumentError("feature_weights[$j] must be finite and positive, got $(feature_weights[j])"))
                out[j] = v
            end
            out
        end

        _validate_target_dim(targets, M)
        if targets isa ProbabilisticCoverageTarget
            for v in nonzeros(R)
                v <= 1.0 + 1.0e-12 ||
                    throw(
                    PlanSpecificationError(
                        "ProbabilisticCoverageTarget requires representation " *
                            "entries in [0, 1], got $v"
                    )
                )
            end
        end

        blm = Float64(boundary_penalty)
        (isfinite(blm) && blm >= 0.0) ||
            throw(ArgumentError("boundary_penalty must be finite and nonnegative, got $boundary_penalty"))
        B = boundary_matrix === nothing ? nothing :
            _validate_boundary_matrix(boundary_matrix, N)

        cp = Float64(connectivity_penalty)
        (isfinite(cp) && cp >= 0.0) ||
            throw(ArgumentError("connectivity_penalty must be finite and nonnegative, got $connectivity_penalty"))
        W = connectivity_matrix === nothing ? nothing :
            _validate_connectivity_matrix(connectivity_matrix, N)
        if signed_connectivity !== nothing
            size(signed_connectivity.positive_weights) == (N, N) ||
                throw(
                PlanSpecificationError(
                    "signed_connectivity size $(size(signed_connectivity.positive_weights)) " *
                        "must match n_units = $N"
                )
            )
            if cp == 0.0 &&
                    (signed_connectivity.positive_penalty > 0.0 || signed_connectivity.negative_penalty > 0.0)
                cp = 1.0
            end
        end

        if zones !== nothing
            size(zones.costs, 1) == N ||
                throw(PlanSpecificationError("zones has $(size(zones.costs, 1)) units, expected $N"))
            size(zones.contributions, 2) == M ||
                throw(PlanSpecificationError("zones has $(size(zones.contributions, 2)) features, expected $M"))
            for i in 1:N
                if zones.locked_zones[i] !== nothing && st[i] === :locked_out
                    throw(PlanSpecificationError("unit $(unames[i]) cannot be both locked_out and locked to zone $(zones.locked_zones[i])"))
                end
            end
        end

        scen_mats, s_names, s_weights = if scenarios === nothing
            (nothing, Symbol[], Float64[])
        else
            S = length(scenarios)
            S >= 1 ||
                throw(PlanSpecificationError("scenarios must be non-empty when provided"))
            mats = Vector{Matrix{Float64}}(undef, S)
            for (s, mat) in enumerate(scenarios)
                size(mat) == (N, M) ||
                    throw(PlanSpecificationError("scenarios[$s] has size $(size(mat)), expected ($N, $M)"))
                fm = Matrix{Float64}(mat)
                all(x -> isfinite(x) && x >= 0.0, fm) ||
                    throw(ArgumentError("scenarios[$s] entries must be finite and nonnegative"))
                mats[s] = fm
            end
            sn = scenario_names === nothing ? [Symbol(:scenario_, s) for s in 1:S] :
                Symbol[Symbol(x) for x in scenario_names]
            length(sn) == S ||
                throw(PlanSpecificationError("scenario_names has length $(length(sn)), expected $S"))
            allunique(sn) ||
                throw(PlanSpecificationError("scenario_names must be distinct"))
            sw = if scenario_weights === nothing
                fill(1.0 / S, S)
            else
                length(scenario_weights) == S ||
                    throw(PlanSpecificationError("scenario_weights has length $(length(scenario_weights)), expected $S"))
                w = Vector{Float64}(undef, S)
                for s in 1:S
                    v = Float64(scenario_weights[s])
                    (isfinite(v) && v >= 0.0) ||
                        throw(ArgumentError("scenario_weights[$s] must be finite and nonnegative, got $(scenario_weights[s])"))
                    w[s] = v
                end
                tot = sum(w)
                tot > 0.0 ||
                    throw(ArgumentError("scenario_weights must have positive sum"))
                isapprox(tot, 1.0; atol = 1.0e-8) ||
                    throw(ArgumentError("scenario_weights must sum to 1, got $tot"))
                w ./ tot
            end
            (mats, sn, sw)
        end

        return new(
            unames, c, st, fnames, R, fw, targets, B, blm, W, cp, signed_connectivity, zones,
            scen_mats, s_names, s_weights, objective
        )
    end
end

function ConservationProblem(zones::ZoneSpec; kwargs...)
    costs = vec(zones.costs[:, 1])
    rep = zones.contributions[:, :, 1]
    return ConservationProblem(costs, rep; zones = zones, kwargs...)
end

# ==============================================================================
# Accessors and target resolution
# ==============================================================================

"""
    n_units(prob::ConservationProblem) -> Int

Return the number of planning units `N` in `prob`.
"""
n_units(prob::ConservationProblem) = length(prob.costs)

"""
    n_features(prob::ConservationProblem) -> Int

Return the number of biodiversity features `M` in `prob`.
"""
n_features(prob::ConservationProblem) = length(prob.feature_names)

"""
    n_zones(prob::ConservationProblem) -> Int

Return the number of management zones in `prob` (`1` for a single-zone problem).
"""
function n_zones(prob::ConservationProblem)
    return prob.zones === nothing ? 1 : length(prob.zones.zone_names)
end

"""
    n_scenarios(prob::ConservationProblem) -> Int

Return the number of uncertainty scenarios in `prob` (`0` if no scenario ensemble is attached).
"""
function n_scenarios(prob::ConservationProblem)
    return prob.scenarios === nothing ? 0 : length(prob.scenarios)
end

"""
    feature_totals(prob::ConservationProblem) -> Vector{Float64}

Return the total available representation of each feature across all planning units:
`sum(prob.representation[:, j])` for single-zone problems, or
`sum_i maximum_z prob.zones.contributions[i, j, z]` for multi-zone problems.
"""
function feature_totals(prob::ConservationProblem)
    M = n_features(prob)
    if prob.zones === nothing
        return Float64[sum(@view prob.representation[:, j]) for j in 1:M]
    end
    N = n_units(prob)
    Z = n_zones(prob)
    totals = zeros(Float64, M)
    C = prob.zones.contributions
    for j in 1:M
        s = 0.0
        for i in 1:N
            m = 0.0
            for z in 1:Z
                v = C[i, j, z]
                v > m && (m = v)
            end
            s += m
        end
        totals[j] = s
    end
    return totals
end

"""
    resolve_targets(prob::ConservationProblem) -> Vector{Float64}

Resolve `prob.targets` into a length-`M` numeric vector of target levels:
- [`RelativeTarget`](@ref): `τ_j * feature_totals(prob)[j]`.
- [`AbsoluteTarget`](@ref): `amounts[j]`.
- [`ProbabilisticCoverageTarget`](@ref): required persistence probabilities `T_j ∈ [0, 1]`.

Throws [`PlanSpecificationError`](@ref) if `prob.targets === nothing`.
"""
function resolve_targets(prob::ConservationProblem)
    prob.targets === nothing &&
        throw(PlanSpecificationError("problem has no targets; attach one with `with_targets`"))
    M = n_features(prob)
    t = prob.targets
    if t isa RelativeTarget
        fracs = t.uniform ? fill(t.fractions[1], M) : t.fractions
        totals = feature_totals(prob)
        return Float64[fracs[j] * totals[j] for j in 1:M]
    elseif t isa AbsoluteTarget
        return t.uniform ? fill(t.amounts[1], M) : copy(t.amounts)
    else
        # ProbabilisticCoverageTarget
        return t.uniform ? fill(t.thresholds[1], M) : copy(t.thresholds)
    end
end

# ==============================================================================
# Spatial matrix builders
# ==============================================================================

"""
    grid_boundary_matrix(nrow::Integer, ncol::Integer;
                         edge_length::Real = 1.0,
                         external_boundary::Bool = true) -> SparseMatrixCSC{Float64,Int}

Construct the exact Marxan / `prioritizr` boundary matrix for an `nrow × ncol` regular
rectangular grid of planning units indexed in column-major order
(`LinearIndices((nrow, ncol))`, matching `reshape(x, nrow, ncol)`).

Off-diagonal entry `B[i, k] = edge_length` when cells `i` and `k` share an orthogonal
edge (4-neighbourhood), and diagonal entry `B[i, i]` equals the external perimeter of
cell `i` (`(4 - degree(i)) * edge_length` when `external_boundary = true`, or `0.0`
otherwise).
"""
function grid_boundary_matrix(
        nrow::Integer, ncol::Integer;
        edge_length::Real = 1.0,
        external_boundary::Bool = true
    )
    (nrow >= 1 && ncol >= 1) ||
        throw(ArgumentError("grid dimensions must be positive, got ($nrow, $ncol)"))
    el = Float64(edge_length)
    (isfinite(el) && el > 0.0) ||
        throw(ArgumentError("edge_length must be finite and positive, got $edge_length"))
    N = Int(nrow) * Int(ncol)
    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    lin = LinearIndices((Int(nrow), Int(ncol)))
    for c in 1:Int(ncol), r in 1:Int(nrow)
        i = lin[r, c]
        deg = 0
        if r > 1
            k = lin[r - 1, c]
            push!(I_idx, i)
            push!(J_idx, k)
            push!(V_val, el)
            deg += 1
        end
        if r < nrow
            k = lin[r + 1, c]
            push!(I_idx, i)
            push!(J_idx, k)
            push!(V_val, el)
            deg += 1
        end
        if c > 1
            k = lin[r, c - 1]
            push!(I_idx, i)
            push!(J_idx, k)
            push!(V_val, el)
            deg += 1
        end
        if c < ncol
            k = lin[r, c + 1]
            push!(I_idx, i)
            push!(J_idx, k)
            push!(V_val, el)
            deg += 1
        end
        if external_boundary && deg < 4
            push!(I_idx, i)
            push!(J_idx, i)
            push!(V_val, (4 - deg) * el)
        end
    end
    return sparse(I_idx, J_idx, V_val, N, N)
end

"""
    river_connectivity_matrix(edges, n::Integer;
                              weights = nothing,
                              transitive::Bool = false,
                              decay::Real = 1.0) -> SparseMatrixCSC{Float64,Int}

Construct an asymmetric `n × n` directed connectivity matrix `W` from directed
upstream-to-downstream edges (pairs `u => d` or 2-tuples `(u, d)` or 3-tuples `(u, d, w)`),
where `W[u, d] > 0` indicates that planning unit `u` is upstream of planning unit `d`
(Hermoso et al. 2011).

When `transitive = true`, indirect upstream-to-downstream paths of hop length `k ≥ 1` are
included with attenuated weight `decay^(k - 1)` (requiring `0 < decay ≤ 1` and an acyclic
graph).
"""
function river_connectivity_matrix(
        edges::AbstractVector, n::Integer;
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        transitive::Bool = false,
        decay::Real = 1.0
    )
    N = Int(n)
    N >= 1 || throw(ArgumentError("n must be positive, got $n"))
    d_fac = Float64(decay)
    (isfinite(d_fac) && 0.0 < d_fac <= 1.0) ||
        throw(ArgumentError("decay must lie in (0, 1], got $decay"))
    if weights !== nothing && length(weights) != length(edges)
        throw(ArgumentError("length(weights) = $(length(weights)) must match length(edges) = $(length(edges))"))
    end
    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    adj = [Tuple{Int, Float64}[] for _ in 1:N]
    for (idx, e) in enumerate(edges)
        u, d, w = if e isa Pair
            (Int(first(e)), Int(last(e)), weights === nothing ? 1.0 : Float64(weights[idx]))
        elseif e isa Tuple && length(e) == 2
            (Int(e[1]), Int(e[2]), weights === nothing ? 1.0 : Float64(weights[idx]))
        elseif e isa Tuple && length(e) == 3
            (Int(e[1]), Int(e[2]), Float64(e[3]))
        else
            throw(ArgumentError("edge $idx must be a Pair `u => d` or 2/3-tuple, got $e"))
        end
        (1 <= u <= N && 1 <= d <= N) ||
            throw(ArgumentError("edge ($u, $d) out of range 1:$N"))
        u == d &&
            throw(ArgumentError("self-loop ($u, $u) is not allowed in a river network"))
        (isfinite(w) && w >= 0.0) ||
            throw(ArgumentError("edge weight must be finite and nonnegative, got $w"))
        push!(adj[u], (d, w))
        if !transitive && w > 0.0
            push!(I_idx, u)
            push!(J_idx, d)
            push!(V_val, w)
        end
    end
    if !transitive
        return sparse(I_idx, J_idx, V_val, N, N)
    end
    # Check acyclicity via Kahn's algorithm and propagate upstream reach weights.
    indeg = zeros(Int, N)
    for u in 1:N, (d, _) in adj[u]
        indeg[d] += 1
    end
    queue = [u for u in 1:N if indeg[u] == 0]
    visited = 0
    while !isempty(queue)
        u = popfirst!(queue)
        visited += 1
        for (d, _) in adj[u]
            indeg[d] -= 1
            indeg[d] == 0 && push!(queue, d)
        end
    end
    visited == N ||
        throw(PlanSpecificationError("transitive river_connectivity_matrix requires an acyclic graph"))
    W = zeros(Float64, N, N)
    for src in 1:N
        # BFS/DFS with shortest hop distance and cumulative decayed weight along shortest path.
        best_dist = fill(typemax(Int), N)
        best_weight = zeros(Float64, N)
        best_dist[src] = 0
        q = Int[src]
        while !isempty(q)
            u = popfirst!(q)
            du = best_dist[u]
            for (v, w_uv) in adj[u]
                w_uv <= 0.0 && continue
                cand = du == 0 ? w_uv : best_weight[u] * d_fac
                if du + 1 < best_dist[v]
                    best_dist[v] = du + 1
                    best_weight[v] = cand
                    push!(q, v)
                elseif du + 1 == best_dist[v] && cand > best_weight[v]
                    best_weight[v] = cand
                end
            end
        end
        for dst in 1:N
            if dst != src && best_weight[dst] > 0.0
                W[src, dst] = best_weight[dst]
            end
        end
    end
    return sparse(W)
end

# ==============================================================================
# Immutable problem modifiers
# ==============================================================================

function _rebuild_problem(
        prob::ConservationProblem;
        costs = prob.costs,
        representation = prob.representation,
        unit_names = prob.unit_names,
        feature_names = prob.feature_names,
        status = prob.status,
        feature_weights = prob.feature_weights,
        targets = prob.targets,
        boundary_matrix = prob.boundary_matrix,
        boundary_penalty = prob.boundary_penalty,
        connectivity_matrix = prob.connectivity_matrix,
        connectivity_penalty = prob.connectivity_penalty,
        signed_connectivity = prob.signed_connectivity,
        zones = prob.zones,
        scenarios = prob.scenarios,
        scenario_names = prob.scenarios === nothing ? nothing :
            prob.scenario_names,
        scenario_weights = prob.scenarios === nothing ? nothing :
            prob.scenario_weights,
        objective = prob.objective
    )
    return ConservationProblem(
        costs, representation;
        unit_names, feature_names, status, feature_weights,
        targets, boundary_matrix, boundary_penalty,
        connectivity_matrix, connectivity_penalty, signed_connectivity,
        zones, scenarios, scenario_names, scenario_weights,
        objective
    )
end

function _resolve_unit_indices(prob::ConservationProblem, units)
    N = n_units(prob)
    if units isa AbstractVector{Bool} || units isa BitVector
        length(units) == N ||
            throw(ArgumentError("boolean mask length $(length(units)) must match n_units = $N"))
        return findall(units)
    elseif units isa Integer
        i = Int(units)
        1 <= i <= N || throw(ArgumentError("unit index $i out of range 1:$N"))
        return Int[i]
    elseif units isa Symbol || units isa AbstractString
        s = Symbol(units)
        idx = findfirst(==(s), prob.unit_names)
        idx === nothing && throw(ArgumentError("unknown planning unit :$s"))
        return Int[idx]
    else
        idxs = Int[]
        name_map = Dict{Symbol, Int}(u => i for (i, u) in enumerate(prob.unit_names))
        for u in units
            if u isa Integer
                i = Int(u)
                1 <= i <= N || throw(ArgumentError("unit index $i out of range 1:$N"))
                push!(idxs, i)
            else
                s = Symbol(u)
                haskey(name_map, s) || throw(ArgumentError("unknown planning unit :$s"))
                push!(idxs, name_map[s])
            end
        end
        return unique!(idxs)
    end
end

"""
    lock_in(prob::ConservationProblem, units) -> ConservationProblem

Return a new [`ConservationProblem`](@ref) with the specified planning `units` (indices,
`Symbol` names, or boolean mask) set to `:locked_in`.
"""
function lock_in(prob::ConservationProblem, units)
    st = copy(prob.status)
    for i in _resolve_unit_indices(prob, units)
        st[i] = :locked_in
    end
    return _rebuild_problem(prob; status = st)
end

"""
    lock_out(prob::ConservationProblem, units) -> ConservationProblem

Return a new [`ConservationProblem`](@ref) with the specified planning `units` (indices,
`Symbol` names, or boolean mask) set to `:locked_out`. If `prob` has a [`ZoneSpec`](@ref),
any zone locks on those units are cleared.
"""
function lock_out(prob::ConservationProblem, units)
    st = copy(prob.status)
    idxs = _resolve_unit_indices(prob, units)
    for i in idxs
        st[i] = :locked_out
    end
    z = prob.zones
    if z !== nothing
        needs_clear = false
        for i in idxs
            if z.locked_zones[i] !== nothing
                needs_clear = true
                break
            end
        end
        if needs_clear
            lz = copy(z.locked_zones)
            for i in idxs
                lz[i] = nothing
            end
            z = ZoneSpec(
                z.zone_names, z.costs, z.contributions;
                zone_boundary = z.zone_boundary, locked_zones = lz
            )
        end
    end
    return _rebuild_problem(prob; status = st, zones = z)
end

"""
    with_targets(prob::ConservationProblem, targets::AbstractTarget) -> ConservationProblem

Return a new [`ConservationProblem`](@ref) with `targets` attached.
"""
function with_targets(prob::ConservationProblem, targets::AbstractTarget)
    return _rebuild_problem(prob; targets = targets)
end

"""
    with_boundary_penalty(prob::ConservationProblem, blm::Real;
                          boundary_matrix = prob.boundary_matrix) -> ConservationProblem

Return a new [`ConservationProblem`](@ref) with Boundary Length Modifier `blm ≥ 0` and
optional updated `boundary_matrix`.
"""
function with_boundary_penalty(
        prob::ConservationProblem, blm::Real;
        boundary_matrix = prob.boundary_matrix
    )
    return _rebuild_problem(prob; boundary_penalty = blm, boundary_matrix = boundary_matrix)
end

"""
    with_connectivity_penalty(prob::ConservationProblem, penalty::Real;
                              connectivity_matrix = prob.connectivity_matrix) -> ConservationProblem
    with_connectivity_penalty(prob::ConservationProblem,
                              signed::SignedConnectivityPenalty;
                              scale::Real = 1.0) -> ConservationProblem

Return a new [`ConservationProblem`](@ref) with either:
- an unsigned asymmetric connectivity penalty weight `penalty ≥ 0` and optional updated
  `connectivity_matrix`; or
- a [`SignedConnectivityPenalty`](@ref) combining beneficial dispersal/rescue corridors and
  antagonistic containment/spillover corridors (optionally scaled globally by `scale ≥ 0`).
"""
function with_connectivity_penalty(
        prob::ConservationProblem, penalty::Real;
        connectivity_matrix = prob.connectivity_matrix
    )
    sc = connectivity_matrix === prob.connectivity_matrix ? prob.signed_connectivity : nothing
    return _rebuild_problem(
        prob; connectivity_penalty = penalty,
        connectivity_matrix = connectivity_matrix,
        signed_connectivity = sc
    )
end

function with_connectivity_penalty(
        prob::ConservationProblem,
        signed::SignedConnectivityPenalty;
        scale::Real = 1.0
    )
    sf = Float64(scale)
    (isfinite(sf) && sf >= 0.0) ||
        throw(ArgumentError("scale must be finite and nonnegative, got $scale"))
    cp = (signed.positive_penalty > 0.0 || signed.negative_penalty > 0.0) ? sf : 0.0
    return _rebuild_problem(
        prob;
        connectivity_matrix = nothing,
        connectivity_penalty = cp,
        signed_connectivity = signed
    )
end

"""
    with_scenarios(prob::ConservationProblem, scenarios;
                   scenario_names = nothing,
                   scenario_weights = nothing) -> ConservationProblem

Return a new [`ConservationProblem`](@ref) with the scenario ensemble `scenarios`
(a vector of `N × M` representation matrices) attached.
"""
function with_scenarios(
        prob::ConservationProblem,
        scenarios::AbstractVector{<:AbstractMatrix{<:Real}};
        scenario_names::Union{Nothing, AbstractVector} = nothing,
        scenario_weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _rebuild_problem(
        prob; scenarios = scenarios, scenario_names = scenario_names,
        scenario_weights = scenario_weights
    )
end

"""
    with_zones(prob::ConservationProblem, zones::ZoneSpec) -> ConservationProblem

Return a new [`ConservationProblem`](@ref) with multi-zone specification `zones` attached.
"""
function with_zones(prob::ConservationProblem, zones::ZoneSpec)
    return _rebuild_problem(prob; zones = zones)
end

# ==============================================================================
# Exact structural evaluators (boundary length, connectivity, representation)
# ==============================================================================

"""
    boundary_length(prob::ConservationProblem, x) -> Float64
    boundary_length(B::AbstractMatrix{<:Real}, x::AbstractVector{<:Real}) -> Float64

Compute the exact reserve boundary length for selection vector `x ∈ [0, 1]^N` (or `N × Z`
multi-zone allocation matrix `X`):

- Single-zone:
  `B(x) = ∑_i p_i x_i - 2 ∑_{i < k} B[i, k] min(x_i, x_k)` (equal to
  `∑_i p_i x_i - 2 ∑_{i < k} B[i, k] x_i x_k` for binary `x ∈ {0, 1}^N`), where
  `p_i = ∑_k B[i, k]` is the total perimeter of planning unit `i`.
- Multi-zone with symmetric zone-boundary matrix `Z`:
  `B_zone(X) = ∑_{i, z} Z[z, z] p_i X[i, z] - 2 ∑_{i < k} B[i, k] ∑_{z₁, z₂} Z[z₁, z₂] min(X[i, z₁], X[k, z₂])`.

Returns `0.0` when `prob.boundary_matrix === nothing`.
"""
function boundary_length(B::SparseMatrixCSC{Float64, Int}, x::AbstractVector{<:Real})
    N = size(B, 1)
    length(x) == N ||
        throw(ArgumentError("selection length $(length(x)) must match boundary size $N"))
    perim = zeros(Float64, N)
    shared = 0.0
    rows = rowvals(B)
    vals = nonzeros(B)
    for k in 1:N
        xk = Float64(x[k])
        for idx in nzrange(B, k)
            i = rows[idx]
            bik = vals[idx]
            perim[i] += bik
            if i < k
                shared += bik * min(Float64(x[i]), xk)
            end
        end
    end
    total = 0.0
    for i in 1:N
        total += perim[i] * Float64(x[i])
    end
    return max(0.0, total - 2.0 * shared)
end

function boundary_length(B::AbstractMatrix{<:Real}, x::AbstractVector{<:Real})
    return boundary_length(SparseMatrixCSC{Float64, Int}(B), x)
end

function boundary_length(prob::ConservationProblem, x::AbstractVector{<:Real})
    prob.boundary_matrix === nothing && return 0.0
    return boundary_length(prob.boundary_matrix, x)
end

function boundary_length(prob::ConservationProblem, X::AbstractMatrix{<:Real})
    prob.boundary_matrix === nothing && return 0.0
    B = prob.boundary_matrix
    N = n_units(prob)
    Z = n_zones(prob)
    size(X) == (N, Z) ||
        throw(ArgumentError("zone allocation has size $(size(X)), expected ($N, $Z)"))
    ZB = prob.zones === nothing ? ones(Float64, 1, 1) : prob.zones.zone_boundary
    perim = zeros(Float64, N)
    rows = rowvals(B)
    vals = nonzeros(B)
    for k in 1:N
        for idx in nzrange(B, k)
            perim[rows[idx]] += vals[idx]
        end
    end
    total = 0.0
    for i in 1:N, z in 1:Z
        total += ZB[z, z] * perim[i] * Float64(X[i, z])
    end
    shared = 0.0
    for k in 1:N
        for idx in nzrange(B, k)
            i = rows[idx]
            i < k || continue
            bik = vals[idx]
            for z1 in 1:Z, z2 in 1:Z
                zweight = ZB[z1, z2]
                zweight == 0.0 && continue
                shared += bik * zweight * min(Float64(X[i, z1]), Float64(X[k, z2]))
            end
        end
    end
    return max(0.0, total - 2.0 * shared)
end

"""
    connectivity_penalty_value(prob::ConservationProblem, x) -> Float64
    connectivity_penalty_value(W::AbstractMatrix{<:Real}, x::AbstractVector{<:Real}) -> Float64

Compute the exact asymmetric connectivity penalty (Hermoso et al. 2011; `prioritizr`)
for selection vector `x ∈ [0, 1]^N`:

```math
C_{\\mathrm{asym}}(x) = \\sum_{i \\ne k} W_{ik} \\max(0, x_k - x_i)
= \\sum_{k=1}^{N} \\Bigl(\\sum_{i \\ne k} W_{ik}\\Bigr) x_k
- \\sum_{i \\ne k} W_{ik} \\min(x_i, x_k),
```

which equals `∑_{i ≠ k} W_{ik} x_k (1 - x_i)` on binary `x ∈ {0, 1}^N`: protecting a
downstream reach `k` without protecting its upstream source `i` incurs penalty `W[i, k]`,
whereas protecting upstream without downstream incurs zero penalty.

For a multi-zone allocation matrix `X`, connectivity acts on total unit protection
`x_i = ∑_z X[i, z]`. Returns `0.0` when `prob.connectivity_matrix === nothing`.
"""
function connectivity_penalty_value(
        W::SparseMatrixCSC{Float64, Int},
        x::AbstractVector{<:Real}
    )
    N = size(W, 1)
    length(x) == N ||
        throw(ArgumentError("selection length $(length(x)) must match connectivity size $N"))
    rows = rowvals(W)
    vals = nonzeros(W)
    total = 0.0
    for k in 1:N
        xk = Float64(x[k])
        for idx in nzrange(W, k)
            i = rows[idx]
            i == k && continue
            total += vals[idx] * (xk - min(Float64(x[i]), xk))
        end
    end
    return max(0.0, total)
end

function connectivity_penalty_value(W::AbstractMatrix{<:Real}, x::AbstractVector{<:Real})
    return connectivity_penalty_value(SparseMatrixCSC{Float64, Int}(W), x)
end

"""
    signed_connectivity_components(scp::SignedConnectivityPenalty,
                                   x::AbstractVector{<:Real}) -> NamedTuple

Decompose a [`SignedConnectivityPenalty`](@ref) evaluated on selection vector `x ∈ [0, 1]^N`
into its beneficial-corridor (`positive`, `weighted_positive`) and containment/spillover
(`negative`, `weighted_negative`) components, plus `total = weighted_positive + weighted_negative`.
"""
function signed_connectivity_components(
        scp::SignedConnectivityPenalty,
        x::AbstractVector{<:Real}
    )
    Wp = scp.positive_weights
    Wn = scp.negative_weights
    N = size(Wp, 1)
    length(x) == N ||
        throw(ArgumentError("selection length $(length(x)) must match signed connectivity size $N"))

    pos = 0.0
    if scp.asymmetric_positive
        rows = rowvals(Wp)
        vals = nonzeros(Wp)
        for k in 1:N
            xk = Float64(x[k])
            for idx in nzrange(Wp, k)
                i = rows[idx]
                i == k && continue
                pos += vals[idx] * (xk - min(Float64(x[i]), xk))
            end
        end
    else
        rows = rowvals(Wp)
        vals = nonzeros(Wp)
        for k in 1:N
            xk = Float64(x[k])
            for idx in nzrange(Wp, k)
                i = rows[idx]
                i == k && continue
                xi = Float64(x[i])
                pos += vals[idx] * abs(xi - xk)
            end
        end
    end
    pos = max(0.0, pos)

    neg = 0.0
    rows_n = rowvals(Wn)
    vals_n = nonzeros(Wn)
    for k in 1:N
        xk = Float64(x[k])
        for idx in nzrange(Wn, k)
            i = rows_n[idx]
            i == k && continue
            neg += vals_n[idx] * min(Float64(x[i]), xk)
        end
    end
    neg = max(0.0, neg)

    wpos = scp.positive_penalty * pos
    wneg = scp.negative_penalty * neg
    return (;
        positive = pos,
        negative = neg,
        weighted_positive = wpos,
        weighted_negative = wneg,
        total = wpos + wneg,
    )
end

function connectivity_penalty_value(
        scp::SignedConnectivityPenalty,
        x::AbstractVector{<:Real}
    )
    return signed_connectivity_components(scp, x).total
end

function connectivity_penalty_value(prob::ConservationProblem, x::AbstractVector{<:Real})
    if prob.signed_connectivity !== nothing
        return connectivity_penalty_value(prob.signed_connectivity, x)
    end
    prob.connectivity_matrix === nothing && return 0.0
    return connectivity_penalty_value(prob.connectivity_matrix, x)
end

function connectivity_penalty_value(prob::ConservationProblem, X::AbstractMatrix{<:Real})
    if prob.signed_connectivity !== nothing
        return connectivity_penalty_value(prob.signed_connectivity, vec(sum(X; dims = 2)))
    end
    prob.connectivity_matrix === nothing && return 0.0
    return connectivity_penalty_value(prob.connectivity_matrix, vec(sum(X; dims = 2)))
end

"""
    persistence_probability(prob::ConservationProblem, x::AbstractVector{<:Real}) -> Vector{Float64}

Compute exact probabilistic species persistence `P_j(x) = 1 - ∏_i (1 - p_{ij})^{x_i}`
for every feature `j` given SDM occurrence probabilities `p_{ij} = prob.representation[i, j]`
and selection vector `x ∈ [0, 1]^N`.
"""
function persistence_probability(prob::ConservationProblem, x::AbstractVector{<:Real})
    N = n_units(prob)
    M = n_features(prob)
    length(x) == N ||
        throw(ArgumentError("selection length $(length(x)) must match n_units = $N"))
    R = prob.representation
    rows = rowvals(R)
    vals = nonzeros(R)
    out = zeros(Float64, M)
    for j in 1:M
        log_fail = 0.0
        certain = false
        for idx in nzrange(R, j)
            i = rows[idx]
            xi = Float64(x[i])
            xi <= 0.0 && continue
            p = clamp(vals[idx], 0.0, 1.0)
            if p >= 1.0 - 1.0e-15 && xi >= 1.0 - 1.0e-12
                certain = true
                break
            elseif p > 0.0
                log_fail += xi * log1p(-min(p, 1.0 - 1.0e-15))
            end
        end
        out[j] = certain ? 1.0 : clamp(1.0 - exp(log_fail), 0.0, 1.0)
    end
    return out
end

"""
    feature_representation(prob::ConservationProblem, x) -> Vector{Float64}

Evaluate the representation achieved for every feature under selection vector `x` (or
multi-zone allocation matrix `X`).

For problems with a [`ProbabilisticCoverageTarget`](@ref) (single-zone), returns exact
persistence probabilities [`persistence_probability`](@ref)`(prob, x)`. Otherwise returns
linear feature representation `R' * x` (single-zone) or `∑_{i, z} R[i, j, z] X[i, z]`
(multi-zone).
"""
function feature_representation(prob::ConservationProblem, x::AbstractVector{<:Real})
    N = n_units(prob)
    length(x) == N ||
        throw(ArgumentError("selection length $(length(x)) must match n_units = $N"))
    if prob.targets isa ProbabilisticCoverageTarget
        return persistence_probability(prob, x)
    end
    return Vector{Float64}(transpose(prob.representation) * Float64.(x))
end

function feature_representation(prob::ConservationProblem, X::AbstractMatrix{<:Real})
    N = n_units(prob)
    M = n_features(prob)
    Z = n_zones(prob)
    size(X) == (N, Z) ||
        throw(ArgumentError("zone allocation has size $(size(X)), expected ($N, $Z)"))
    if prob.zones === nothing
        return feature_representation(prob, vec(X))
    end
    C = prob.zones.contributions
    out = zeros(Float64, M)
    for z in 1:Z, j in 1:M
        s = 0.0
        for i in 1:N
            s += C[i, j, z] * Float64(X[i, z])
        end
        out[j] += s
    end
    return out
end

function _plan_cost(prob::ConservationProblem, x::AbstractVector{<:Real})
    return dot(prob.costs, Float64.(x))
end

function _plan_cost(prob::ConservationProblem, X::AbstractMatrix{<:Real})
    if prob.zones === nothing
        return dot(prob.costs, vec(Float64.(X)))
    end
    return dot(prob.zones.costs, Float64.(X))
end

function _targets_met(
        prob::ConservationProblem, rep::AbstractVector{Float64};
        tol::Float64 = 1.0e-7
    )
    prob.targets === nothing && return Bool[]
    T = resolve_targets(prob)
    return Bool[rep[j] + tol * max(1.0, abs(T[j])) >= T[j] for j in eachindex(T)]
end
