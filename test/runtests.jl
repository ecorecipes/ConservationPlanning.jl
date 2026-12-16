using Test
using ConservationPlanning
using LinearAlgebra
using Random
using SparseArrays
using Statistics
using Tables

@testset "ConservationPlanning" begin
    # Must run BEFORE loading weak-dependency packages so MissingConservationExtensionError
    # stubs are actually exercised.
    include("test_extension_stubs.jl")

    using BiodiversityMetrics: BiodiversityMetrics
    using DecisionAnalysis: DecisionAnalysis
    using Graphs: Graphs
    using HiGHS: HiGHS
    using JSON: JSON
    using ResilienceCore: ResilienceCore

    include("test_problem.jl")
    include("test_programs.jl")
    include("test_scenarios.jl")
    include("test_dynamic_planning.jl")
    include("test_heuristics.jl")
    include("test_evaluation.jl")
    include("test_conception_planning.jl")
    include("test_p2_gaps.jl")
    include("test_extensions.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
