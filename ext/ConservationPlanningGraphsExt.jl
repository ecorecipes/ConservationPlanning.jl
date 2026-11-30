module ConservationPlanningGraphsExt

using ConservationPlanning: ConservationPlanning, ConservationSolution,
                            PlanSpecificationError, river_connectivity_matrix
using Graphs: Graphs
using SparseArrays: SparseMatrixCSC, sparse

function _edge_weight_value(edge_weights, u::Int, v::Int)
    edge_weights === nothing && return 1.0
    if edge_weights isa AbstractMatrix
        return Float64(edge_weights[u, v])
    elseif edge_weights isa Function
        return Float64(edge_weights(u, v))
    else
        throw(ArgumentError("edge_weights must be nothing, a matrix, or a callable (u, v) -> Real"))
    end
end

function ConservationPlanning.boundary_matrix_from_graph(g::Graphs.AbstractGraph;
                                                         edge_weights=nothing,
                                                         external_boundary=nothing)
    N = Graphs.nv(g)
    N >= 1 || throw(PlanSpecificationError("graph must have at least one vertex"))
    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    seen = Set{Tuple{Int,Int}}()
    for e in Graphs.edges(g)
        u = Int(Graphs.src(e))
        v = Int(Graphs.dst(e))
        u == v && continue
        a, b = u < v ? (u, v) : (v, u)
        (a, b) in seen && continue
        push!(seen, (a, b))
        w = _edge_weight_value(edge_weights, a, b)
        (isfinite(w) && w >= 0.0) ||
            throw(ArgumentError("edge weight ($a, $b) must be finite and nonnegative, got $w"))
        w == 0.0 && continue
        push!(I_idx, a)
        push!(J_idx, b)
        push!(V_val, w)
        push!(I_idx, b)
        push!(J_idx, a)
        push!(V_val, w)
    end
    if external_boundary !== nothing
        ext = if external_boundary isa Real
            fill(Float64(external_boundary), N)
        else
            length(external_boundary) == N ||
                throw(ArgumentError("external_boundary length $(length(external_boundary)) must match nv(g) = $N"))
            Float64.(external_boundary)
        end
        for i in 1:N
            v = ext[i]
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("external_boundary[$i] must be finite and nonnegative, got $v"))
            v > 0.0 && (push!(I_idx, i); push!(J_idx, i); push!(V_val, v))
        end
    end
    return sparse(I_idx, J_idx, V_val, N, N)
end

function ConservationPlanning.upstream_connectivity_matrix(dag::Graphs.AbstractGraph;
                                                           edge_weights=nothing,
                                                           transitive::Bool=true,
                                                           decay::Real=1.0)
    Graphs.is_directed(dag) ||
        throw(PlanSpecificationError("upstream_connectivity_matrix requires a directed graph"))
    Graphs.is_cyclic(dag) &&
        throw(PlanSpecificationError("upstream_connectivity_matrix requires an acyclic river network (DAG)"))
    N = Graphs.nv(dag)
    N >= 1 || throw(PlanSpecificationError("graph must have at least one vertex"))
    edges_vec = Tuple{Int,Int,Float64}[]
    for e in Graphs.edges(dag)
        u = Int(Graphs.src(e))
        v = Int(Graphs.dst(e))
        w = _edge_weight_value(edge_weights, u, v)
        push!(edges_vec, (u, v, w))
    end
    return river_connectivity_matrix(edges_vec, N; transitive, decay)
end

function ConservationPlanning.connected_reserve_components(g::Graphs.AbstractGraph,
                                                           plan::Union{ConservationSolution,
                                                                       AbstractVector{<:Real},
                                                                       BitVector})
    N = Graphs.nv(g)
    mask = plan isa ConservationSolution ? plan.selected : plan
    length(mask) == N ||
        throw(ArgumentError("plan length $(length(mask)) must match nv(g) = $N"))
    sel = Int[i for i in 1:N if mask[i] > 0.5]
    if isempty(sel)
        return (; n_components=0, components=Vector{Int}[], component_sizes=Int[],
                largest_component_fraction=0.0, isolated_units=Int[])
    end
    sg, vmap = Graphs.induced_subgraph(g, sel)
    raw = Graphs.is_directed(sg) ? Graphs.weakly_connected_components(sg) :
          Graphs.connected_components(sg)
    comps = Vector{Int}[sort!(Int[vmap[v] for v in c]) for c in raw]
    sort!(comps; by=c -> (-length(c), first(c)))
    sizes = Int[length(c) for c in comps]
    iso = Int[c[1] for c in comps if length(c) == 1]
    return (; n_components=length(comps), components=comps, component_sizes=sizes,
            largest_component_fraction=maximum(sizes) / length(sel),
            isolated_units=iso)
end

function ConservationPlanning.shortest_corridor_weights(g::Graphs.AbstractGraph;
                                                        edge_weights=nothing,
                                                        decay::Real=0.5,
                                                        max_distance::Union{Nothing,Real}=nothing)
    N = Graphs.nv(g)
    N >= 1 || throw(PlanSpecificationError("graph must have at least one vertex"))
    d_fac = Float64(decay)
    (isfinite(d_fac) && d_fac > 0.0) ||
        throw(ArgumentError("decay must be finite and positive, got $decay"))
    max_d = max_distance === nothing ? Inf : Float64(max_distance)
    max_d > 0.0 ||
        throw(ArgumentError("max_distance must be positive, got $max_distance"))

    I_idx = Int[]
    J_idx = Int[]
    V_val = Float64[]
    for i in 1:N
        st = edge_weights === nothing ? Graphs.dijkstra_shortest_paths(g, i) :
             Graphs.dijkstra_shortest_paths(g, i, edge_weights)
        dists = st.dists
        for k in 1:N
            k == i && continue
            dk = Float64(dists[k])
            (isfinite(dk) && 0.0 < dk <= max_d) || continue
            push!(I_idx, i)
            push!(J_idx, k)
            push!(V_val, exp(-d_fac * dk))
        end
    end
    return sparse(I_idx, J_idx, V_val, N, N)
end

end # module ConservationPlanningGraphsExt
