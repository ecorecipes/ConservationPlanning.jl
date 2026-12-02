using JET
using ConservationPlanning
using Test

@testset "JET static analysis" begin
    JET.test_package(ConservationPlanning; target_modules = (ConservationPlanning,), toplevel_logger = nothing)
end
