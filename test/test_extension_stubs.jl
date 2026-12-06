@testset "weak-dependency extension stubs before loading" begin
    prob = ConservationProblem([1.0, 2.0], [1.0 0.0; 0.0 1.0]; targets = RelativeTarget(0.5))

    for (fn, pkg) in (
            (boundary_matrix_from_graph, :Graphs),
            (upstream_connectivity_matrix, :Graphs),
            (connected_reserve_components, :Graphs),
            (shortest_corridor_weights, :Graphs),
            (portfolio_decision_problem, :DecisionAnalysis),
            (parcel_survey_voi, :DecisionAnalysis),
            (optimality_coarsening_bound, :ResilienceCore),
            (biodiversity_planning_suite, :BiodiversityMetrics),
        )
        err = try
            fn(prob)
            nothing
        catch e
            e
        end
        @test err isa MissingConservationExtensionError
        @test err isa ConservationPlanningError
        @test err.package === pkg
        msg = sprint(showerror, err)
        @test occursin(string(pkg), msg)
    end
end
