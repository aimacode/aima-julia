import Base: ==, length, in, eltype, union!;

using Random;

export Problem, InstrumentedProblem,
        actions, get_result, goal_test, path_cost, value,
        format_instrumented_results,
        Node, expand, child_node, solution, path, ==,
        SimpleProblemSolvingAgentProgram,
        GAState, mate, mutate,
        tree_search, graph_search,
        breadth_first_tree_search, depth_first_tree_search, depth_first_graph_search,
        breadth_first_search, best_first_graph_search, uniform_cost_search,
        recursive_dls, depth_limited_search, iterative_deepening_search,
        join_nodes, bidirectional_best_first_search, bidirectional_search,
        greedy_best_first_graph_search,
        Graph, make_undirected, connect_nodes, get_linked_nodes, get_nodes,
        UndirectedGraph, RandomGraph,
        GraphProblem,
        astar_search, recursive_best_first_search, sma_star_search,
        hill_climbing, exp_schedule, simulated_annealing,
        or_search, and_search, and_or_graph_search,
        OnlineDFSAgentProgram, update_state, execute,
        OnlineSearchProblem, LRTAStarAgentProgram, PlanRoute,
        learning_realtime_astar_cost,
        genetic_search, genetic_algorithm,
        NQueensProblem, conflict, conflicted,
        random_boggle, print_boggle, boggle_neighbors, int_sqrt,
        WordList, lookup, length, in,
        BoggleFinder, set_board, find, words, score,
        boggle_hill_climbing, mutate_boggle,
        execute_searcher, compare_searchers, beautify_node,
        path_states, heuristic, best_first_tree_search, greedy_best_first_tree_search,
        uniform_cost_tree_search, astar_tree_search, iterative_deepening_astar_search,
        EightPuzzle, NPuzzle, find_blank_square, check_solvability,
        DisjointSets, make_set!, union!, TravelingSalesman,
        PourProblem, directions4, directions8, PeakFindingProblem, GridProblem, passable,
        SlidingManipulatorsProblem, PolygonNavigationProblem, PolygonNavigationAgentProgram,
        GraphProblemStochastic, vacuum_world,
        stochastic_hill_climbing, first_choice_hill_climbing, random_restart_hill_climbing,
        local_beam_search, simulated_annealing_full,
        init_population, select_individuals, recombine, recombine_uniform, fitness_threshold,
        compare_graph_searchers;

#=

    Problem is a abstract problem that contains a initial state and goal state.

=#
mutable struct Problem <: AbstractProblem
    initial::String
    goal::Union{Nothing, String}

    function Problem(initial_state::String; goal_state::Union{Nothing, String}=nothing)
        return new(initial_state, goal_state);
    end
end

"""
    actions(ap::T, state::String) where {T <: AbstractProblem}

Return an array of possible actions that can be executed in the given state 'state'.
"""
function actions(ap::T, state::String) where {T <: AbstractProblem}
    println("actions() is not implemented yet for ", typeof(ap), "!");
    nothing;
end

"""
    get_result(ap::T, state::String, action::String) where {T <: AbstractProblem}

Return the resulting state from executing the given action 'action' in the given state 'state'.
"""
function get_result(ap::T, state::String, action::String) where {T <: AbstractProblem}
    println("get_result() is not implemented yet for ", typeof(ap), "!");
    nothing;
end

"""
    goal_test(ap::T, state::String) where {T <: AbstractProblem}

Return a boolean value representing whether the given state 'state' is a goal state in the given
problem 'ap'.
"""
function goal_test(ap::T, state::String) where {T <: AbstractProblem}
    return ap.goal == state;
end

"""
    path_cost(ap::T, cost::Float64, state1::String, action::String, state2::String) where {T <: AbstractProblem}
    path_cost(ap::T, cost::Float64, state1::AbstractVector, action::Int64, state2::AbstractVector) where {T <: AbstractProblem}

Return the cost of a solution path arriving at 'state2' from 'state1' with the given action 'action' and
cost 'cost' to arrive at 'state1'. The default path_cost() method costs 1 for every step in a path.
"""
function path_cost(ap::T, cost::Float64, state1::String, action::String, state2::String) where {T <: AbstractProblem}
    return cost + 1;
end

function path_cost(ap::T, cost::Float64, state1::AbstractVector, action::Int64, state2::AbstractVector) where {T <: AbstractProblem}
    return cost + 1;
end

"""
    value(ap::T, state::String) where {T <: AbstractProblem}

Return a value for the given state 'state' in the given problem 'ap'.

This value is used in optimization problems such as hill climbing or simulated annealing.
"""
function value(ap::T, state::String) where {T <: AbstractProblem}
    println("value() is not implemented yet for ", typeof(ap), "!");
    nothing;
end

#=

    InstrumentedProblem is a AbstractProblem implementation that wraps another AbstractProblem

    implementation and tracks the number of function calls made. This problem is used in

    compare_searchers() and execute_searcher().

=#
mutable struct InstrumentedProblem <: AbstractProblem
    problem::AbstractProblem
    actions::Int64
    results::Int64
    goal_tests::Int64
    found   # can be any DataType, but check for Nothing DataType later

    function InstrumentedProblem(ap::T) where {T <: AbstractProblem}
        return new(ap, Int64(0), Int64(0), Int64(0), nothing);
    end
end

function actions(ap::InstrumentedProblem, state::AbstractVector)
    ap.actions = ap.actions + 1;
    return actions(ap.problem, state);
end

function actions(ap::InstrumentedProblem, state::String)
    ap.actions = ap.actions + 1;
    return actions(ap.problem, state);
end

function get_result(ap::InstrumentedProblem, state::String, action::String)
    ap.results = ap.results + 1;
    return get_result(ap.problem, state, action);
end

function get_result(ap::InstrumentedProblem, state::AbstractVector, action::Int64)
    ap.results = ap.results + 1;
    return get_result(ap.problem, state, action);
end

function goal_test(ap::InstrumentedProblem, state::String)
    ap.goal_tests = ap.goal_tests + 1;
    local result::Bool = goal_test(ap.problem, state);
    if (result)
        ap.found = state;
    end
    return result;
end

function goal_test(ap::InstrumentedProblem, state::AbstractVector)
    ap.goal_tests = ap.goal_tests + 1;
    local result::Bool = goal_test(ap.problem, state);
    if (result)
        ap.found = state;
    end
    return result;
end

function path_cost(ap::InstrumentedProblem, cost::Float64, state1::String, action::String, state2::String)
    return path_cost(ap.problem, cost, state1, action, state2);
end

function path_cost(ap::InstrumentedProblem, cost::Float64, state1::AbstractVector, action::Int64, state2::AbstractVector)
    return path_cost(ap.problem, cost, state1, action, state2);
end

function value(ap::InstrumentedProblem, state::String)
    return value(ap.problem, state);
end

function value(ap::InstrumentedProblem, state::AbstractVector)
    return value(ap.problem, state);
end

function format_instrumented_results(ap::InstrumentedProblem)
    return @sprintf("<%4d/%4d/%4d/%s>", ap.actions, ap.goal_tests, ap.results, string(ap.found));
end

# A node should not exist without a state.
mutable struct Node{T}
    state::T
    path_cost::Float64
    depth::UInt32
    action::Any
    parent::Union{Nothing, Node}
    f::Float64

    function Node{T}(state::T; parent::Union{Nothing, Node}=nothing, action::Any=nothing, path_cost::Float64=0.0, f::Union{Nothing, Float64}=nothing) where T
        nn = new(state, path_cost, UInt32(0), action, parent);
        if (typeof(parent) <: Node)
            nn.depth = UInt32(parent.depth + 1);
        end
        if (typeof(f) <: Float64)
            nn.f = f;
        end
        return nn;
    end
end

"""
    expand(n::Node, ap::T) where {T <: AbstractProblem}

Return an array of nodes reachable by 1 step from the given node 'n' in the problem 'ap'.
"""
function expand(n::Node, ap::T) where {T <: AbstractProblem}
    return collect(child_node(n, ap, act) for act in actions(ap, n.state));
end

"""
    child_node(n::Node, ap::T, action::String) where {T <: AbstractProblem}

Return a child node for the given node 'n' in problem 'ap' after executing the action 'action' (Fig. 3.10).
"""
function child_node(n::Node, ap::T, action::String) where {T <: AbstractProblem}
    local next_node = get_result(ap, n.state, action);
    return Node{typeof(next_node)}(next_node, parent=n, action=action, path_cost=path_cost(ap, n.path_cost, n.state, action, next_node));
end

function child_node(n::Node, ap::T, action::Int64) where {T <: AbstractProblem}
    local next_node = get_result(ap, n.state, action);
    return Node{typeof(next_node)}(next_node, parent=n, action=action, path_cost=path_cost(ap, n.path_cost, n.state, action, next_node));
end

function child_node(n::Node, ap::T, action::Tuple) where {T <: AbstractProblem}
    local next_node = get_result(ap, n.state, action);
    return Node{typeof(next_node)}(next_node, parent=n, action=action, path_cost=path_cost(ap, n.path_cost, n.state, action, next_node));
end

function child_node(n::Node, ap::T, action) where {T <: AbstractProblem}
    local next_node = get_result(ap, n.state, action);
    return Node{typeof(next_node)}(next_node, parent=n, action=action, path_cost=path_cost(ap, n.path_cost, n.state, action, next_node));
end

"""
    solution(n::Node)

Return an array of actions to get from the root node of node 'n' to the given node 'n'.
"""
function solution(n::Node)
    local path_sequence = path(n);
    return [node.action for node in path_sequence[2:length(path_sequence)]];
end

"""
    path(n::Node)

Return the path between the root node of node 'n' to the given node 'n' as an array of nodes.
"""
function path(n::Node)
    local node = n;
    local path_back = [];
    while true
        push!(path_back, node);
        if (!(node.parent === nothing))
            node = node.parent;
        else
            # The root node does not have a parent node.
            break;
        end
    end
    path_back = reverse(path_back);
    return path_back;
end

function ==(n1::Node, n2::Node)
    return (n1.state == n2.state);
end

#=

    SimpleProblemSolvingAgentProgram is a simple problem-solving agent (Fig. 3.1): when its

    action sequence is empty, it formulates a goal and a problem from its state, and searches

    for a new sequence. The steps of the agent are the functions 'update_state(state, percept)',

    'formulate_goal(state)', 'formulate_problem(state, goal)' and 'search(problem)', the last

    returning an array of actions (empty on failure).

=#
mutable struct SimpleProblemSolvingAgentProgram <: AgentProgram
    state::Any
    goal::Any
    seq::Array{Any, 1}
    problem::Any
    update_state::Function
    formulate_goal::Function
    formulate_problem::Function
    search::Function

    function SimpleProblemSolvingAgentProgram(;initial_state=nothing,
                                            update_state::Function=((state, percept) -> percept),
                                            formulate_goal::Function=(state -> nothing),
                                            formulate_problem::Function=((state, goal) -> GraphProblem(state, goal, romania)),
                                            search::Function=breadth_first_search_solution)
        return new(initial_state, nothing, Array{Any, 1}(), nothing, update_state, formulate_goal, formulate_problem, search);
    end
end

"""
    breadth_first_search_solution(problem)

Return the actions of the solution of the problem found by breadth-first search, or an empty
array if there is none.
"""
function breadth_first_search_solution(problem::T) where {T <: AbstractProblem}
    local node = breadth_first_search(problem);
    return (node === nothing) ? [] : solution(node);
end

function execute(spsap::SimpleProblemSolvingAgentProgram, percept)
    spsap.state = spsap.update_state(spsap.state, percept);
    if (length(spsap.seq) == 0)
        spsap.goal = spsap.formulate_goal(spsap.state);
        spsap.problem = spsap.formulate_problem(spsap.state, spsap.goal);
        spsap.seq = collect(Any, spsap.search(spsap.problem));
        if (length(spsap.seq) == 0)
            return nothing;
        end
    end
    return popfirst!(spsap.seq);
end

execute(spsap::SimpleProblemSolvingAgentProgram, percept::Tuple{Any, Any}) = invoke(execute, Tuple{SimpleProblemSolvingAgentProgram, Any}, spsap, percept);

struct GAState
    genes::Array{Any, 1}

    function GAState(genes::Array{Any, 1})
        return new(Array{Any,1}(deepcopy(genes)));
    end
end

function mate(ga_state::T, other::T) where {T <: GAState}
    local c = rand(RandomDeviceInstance, range(1, stop=length(ga_state.genes)));
    local new_ga_state = deepcopy(ga_state[1:c]);
    for element in other.genes[(c + 1):length(other.genes)]
        push!(new_ga_state, element);
    end
    return new_ga_state;
end

function mutate(ga_state::T) where {T <: GAState}
    println("mutate() is not implemented yet for ", typeof(ga_state), "!");
    nothing;
end

"""
    tree_search{T1 <: AbstractProblem, T2 <: Queue}(problem::T1, frontier::T2)

Search the given problem by using the general tree search algorithm (Fig. 3.7) and return the node solution.
"""
function tree_search(problem::T1, frontier::T2) where {T1 <: AbstractProblem, T2 <: Queue}
    push!(frontier, Node{typeof(problem.initial)}(problem.initial));
    while (length(frontier) != 0)
        local node = pop!(frontier);
        if (goal_test(problem, node.state))
            return node;
        end
        extend!(frontier, expand(node, problem));
    end
    return nothing;
end

function tree_search(problem::InstrumentedProblem, frontier::T) where {T <: Queue}
    push!(frontier, Node{typeof(problem.problem.initial)}(problem.problem.initial));
    while (length(frontier) != 0)
        local node = pop!(frontier);
        if (goal_test(problem, node.state))
            return node;
        end
        extend!(frontier, expand(node, problem));
    end
    return nothing;
end

"""
    graph_search{T1 <: AbstractProblem, T2 <: Queue}(problem::T1, frontier::T2)

Search the given problem by using the general graph search algorithm (Fig. 3.7) and return the node solution.

The uniform cost algorithm (Fig. 3.14) should be used when the frontier is a priority queue.
"""
function graph_search(problem::T1, frontier::T2) where {T1 <: AbstractProblem, T2 <: Queue}
    local explored::Set;
    if (typeof(problem.initial) <: Tuple)
        explored = Set{NTuple}();
    else
        explored = Set{typeof(problem.initial)}();
    end
    push!(frontier, Node{typeof(problem.initial)}(problem.initial));
    while (length(frontier) != 0)
        local node = pop!(frontier);
        if (goal_test(problem, node.state))
            return node;
        end
        push!(explored, node.state);
        extend!(frontier, collect(child_node for child_node in expand(node, problem)
                                if (!(child_node.state in explored) && !(child_node in frontier))));
    end
    return nothing;
end

function graph_search(problem::InstrumentedProblem, frontier::T) where {T <: Queue}
    local explored::Set;
    if (typeof(problem.problem.initial) <: Tuple)
        explored = Set{NTuple}();
    else
        explored = Set{typeof(problem.problem.initial)}();
    end
    push!(frontier, Node{typeof(problem.problem.initial)}(problem.problem.initial));
    while (length(frontier) != 0)
        local node = pop!(frontier);
        if (goal_test(problem, node.state))
            return node;
        end
        push!(explored, node.state);
        extend!(frontier, collect(child_node for child_node in expand(node, problem)
                                if (!(child_node.state in explored) && !(child_node in frontier))));
    end
    return nothing;
end

"""
    breadth_first_tree_search(problem::T) where {T <: AbstractProblem}

Search the shallowest nodes in the search tree first.
"""
function breadth_first_tree_search(problem::T) where {T <: AbstractProblem}
    return tree_search(problem, FIFOQueue());
end

"""
    depth_first_tree_search(problem::T) where {T <: AbstractProblem}

Search the deepest nodes in the search tree first.
"""
function depth_first_tree_search(problem::T) where {T <: AbstractProblem}
    return tree_search(problem, Stack());
end

"""
    depth_first_graph_search(problem::T) where {T <: AbstractProblem}

Search the deepest nodes in the search tree first.
"""
function depth_first_graph_search(problem::T) where {T <: AbstractProblem}
    return graph_search(problem, Stack());
end

"""
    breadth_first_search(problem::T) where {T <: AbstractProblem}
    breadth_first_search(problem::InstrumentedProblem)

Return a solution by using the breadth-first search algorithm (Fig. 3.11)
on the given problem 'problem'. Otherwise, return 'nothing' on failure.
"""
function breadth_first_search(problem::T) where {T <: AbstractProblem}
    local node = Node{typeof(problem.initial)}(problem.initial);
    if (goal_test(problem, node.state))
        return node;
    end
    local frontier = FIFOQueue();
    push!(frontier, node);
    local explored = Set{Any}();
    while (length(frontier) != 0)
        node = pop!(frontier);
        push!(explored, node.state);
        for child_node in expand(node, problem)
            if (!(child_node.state in explored) && !(child_node in frontier))
                if (goal_test(problem, child_node.state))
                    return child_node;
                end
                push!(frontier, child_node);
            end
        end
    end
    return nothing;
end

function breadth_first_search(problem::InstrumentedProblem)
    local node = Node{typeof(problem.problem.initial)}(problem.problem.initial);
    if (goal_test(problem, node.state))
        return node;
    end
    local frontier = FIFOQueue();
    push!(frontier, node);
    local explored = Set{String}();
    while (length(frontier) != 0)
        node = pop!(frontier);
        push!(explored, node.state);
        for child_node in expand(node, problem)
            if (!(child_node.state in explored) && !(child_node in frontier))
                if (goal_test(problem, child_node.state))
                    return child_node;
                end
                push!(frontier, child_node);
            end
        end
    end
    return nothing;
end

"""
    best_first_graph_search(problem::T, f::Function) where {T <: AbstractProblem}

Search the nodes in the given problem 'problem' by visiting the nodes with the lowest
scores returned by f(). If f() is a heuristics estimate function to the goal state, then
this function becomes greedy best first search. If f() is a function that gets the node's
depth, then this function becomes breadth-first search.

Returns a solution if found, otherwise returns 'nothing' on failure.

This function uses f as a Function, because using f as an MemoizedFunction exhibits unusual
behavior when relying on MemoizedFunction by producing unexpected results.
"""
function best_first_graph_search(problem::T, f::Function) where {T <: AbstractProblem}
    local node = Node{typeof(problem.initial)}(problem.initial);
    if (goal_test(problem, node.state))
        return node;
    end
    local frontier = PQueue();
    push!(frontier, node, f);
    local explored = Set{Any}();
    while (length(frontier) != 0)
        node = pop!(frontier);
        if (goal_test(problem, node.state))
            return node;
        end
        push!(explored, node.state);
        for child_node in expand(node, problem)
            if (!(child_node.state in explored) &&
                !(child_node in collect(getindex(x, 2) for x in frontier.array)))
                push!(frontier, child_node, f);
            elseif (child_node in [getindex(x, 2) for x in frontier.array])
                # Recall that Nodes can share the same state and different values for other fields.
                local existing_node = pop!(collect(getindex(x, 2)
                                                    for x in frontier.array
                                                    if (getindex(x, 2) == child_node)));
                if (f(child_node) < f(existing_node))
                    delete!(frontier, existing_node);
                    push!(frontier, child_node, f);
                end
            end
        end
    end
    return nothing;
end


"""
    uniform_cost_search(problem::T) where {T <: AbstractProblem}

Search the given problem by using the uniform cost algorithm (Fig. 3.14) and return the node solution.

solution() can be used on the node solution to reconstruct the path taken to the solution.
"""
function uniform_cost_search(problem::T) where {T <: AbstractProblem}
    return best_first_graph_search(problem, (function(n::Node)return n.path_cost;end));
end

function recursive_dls(node::Node, problem::T, limit::Int64) where {T <: AbstractProblem}
    if (goal_test(problem, node.state))
        return node;
    elseif (node.depth == limit)
        return "cutoff";
    else
        local cutoff_occurred = false;
        for child_node in expand(node, problem)
            local result = recursive_dls(child_node, problem, limit);
            if (result == "cutoff")
                cutoff_occurred = true;
            elseif (!(typeof(result) <: Nothing))
                return result;
            end
        end
        return if_(cutoff_occurred, "cutoff", nothing);
    end
end;

"""
    depth_limited_search(problem::T; limit::Int64) where {T <: AbstractProblem}

Search the given problem by using the depth limited tree search algorithm (Fig. 3.17)
and return the node solution if a solution was found. Otherwise, this function returns 'nothing'.

solution() can be used on the node solution to reconstruct the path taken to the solution.
"""
function depth_limited_search(problem::T; limit::Int64=50) where {T <: AbstractProblem}
    return recursive_dls(Node{typeof(problem.initial)}(problem.initial), problem, limit);
end

function depth_limited_search(problem::InstrumentedProblem; limit::Int64=50)
    return recursive_dls(Node{typeof(problem.problem.initial)}(problem.problem.initial), problem, limit);
end

"""
    iterative_deepening_search(problem::T) where {T <: AbstractProblem}

Search the given problem by using the iterative deepening search algorithm (Fig. 3.18)
and return the node solution if a solution was found. Otherwise, this function returns 'nothing'.

solution() can be used on the node solution to reconstruct the path taken to the solution.
"""
function iterative_deepening_search(problem::T) where {T <: AbstractProblem}
    for depth in 1:typemax(Int64)
        local result = depth_limited_search(problem, limit=depth)
        if (result != "cutoff")
            return result;
        end
    end
    return nothing;
end

"""
    join_nodes(dir::String, child::Node, other::Node)

Join the path of 'child', found in the direction 'dir' ("F" or "B"), with the path of 'other',
found in the other direction, at their common state, and return the goal node of the joined
path from the start state to a goal state. The actions of the backward half are taken to be
the states they lead to (as in GraphProblem) and its step costs to be the same in both
directions.
"""
function join_nodes(dir::String, child::Node, other::Node)
    local forward::Node = if_((dir == "F"), child, other);
    local backward::Node = if_((dir == "F"), other, child);
    local node::Node = forward;
    while (!(backward.parent === nothing))
        local next_state = backward.parent.state;
        node = Node{typeof(next_state)}(next_state, parent=node, action=next_state,
                                        path_cost=node.path_cost + (backward.path_cost - backward.parent.path_cost));
        backward = backward.parent;
    end
    return node;
end

function bibf_proceed(dir::String, problem::T, frontier::PQueue, f::Function, reached::Dict, reached_2::Dict, solution::Union{Nothing, Node}) where {T <: AbstractProblem}
    local node::Node = pop!(frontier);
    for child in expand(node, problem)
        local s = child.state;
        if (!haskey(reached, s) || (child.path_cost < reached[s].path_cost))
            reached[s] = child;
            push!(frontier, child, f);
            if (haskey(reached_2, s))
                local solution_2::Node = join_nodes(dir, child, reached_2[s]);
                if ((solution === nothing) || (solution_2.path_cost < solution.path_cost))
                    solution = solution_2;
                end
            end
        end
    end
    return solution;
end

"""
    bidirectional_best_first_search(problem_F, f_F, problem_B, f_B; terminated::Union{Nothing, Function}=nothing)

Search forward from the initial state of 'problem_F' and backward from the initial state of
'problem_B' (a goal state of 'problem_F', with the actions reversed) by the bidirectional
best-first search algorithm (Fig. 3.14), with the two frontiers ordered by the evaluation
functions 'f_F' and 'f_B', and return the goal node of the best solution found, or 'nothing'.

The book leaves TERMINATED unspecified: the call terminated(solution, frontier_F, frontier_B)
decides when to stop. By default the search stops when a frontier is empty, or when the cost
of the solution is not greater than the evaluation of the top of either frontier, which is
correct when f_F and f_B never overestimate the cost of a solution through a node.
"""
function bidirectional_best_first_search(problem_F::T1, f_F::Function, problem_B::T2, f_B::Function; terminated::Union{Nothing, Function}=nothing) where {T1 <: AbstractProblem, T2 <: AbstractProblem}
    local is_terminated::Function;
    if (terminated === nothing)
        is_terminated = (function(solution, frontier_F::PQueue, frontier_B::PQueue)
                            return (isempty(frontier_F) || isempty(frontier_B) ||
                                    (!(solution === nothing) &&
                                    (solution.path_cost <= max(frontier_F.array[1][1], frontier_B.array[1][1]))));
                        end);
    else
        is_terminated = terminated;
    end
    local node_F = Node{typeof(problem_F.initial)}(problem_F.initial);
    local node_B = Node{typeof(problem_B.initial)}(problem_B.initial);
    local frontier_F::PQueue = PQueue();
    push!(frontier_F, node_F, f_F);
    local frontier_B::PQueue = PQueue();
    push!(frontier_B, node_B, f_B);
    local reached_F::Dict = Dict{Any, Node}(node_F.state=>node_F);
    local reached_B::Dict = Dict{Any, Node}(node_B.state=>node_B);
    local solution::Union{Nothing, Node} = nothing;
    if (node_F.state == node_B.state)
        solution = node_F;
    end
    while (!is_terminated(solution, frontier_F, frontier_B))
        if (frontier_F.array[1][1] < frontier_B.array[1][1])
            solution = bibf_proceed("F", problem_F, frontier_F, f_F, reached_F, reached_B, solution);
        else
            solution = bibf_proceed("B", problem_B, frontier_B, f_B, reached_B, reached_F, solution);
        end
    end
    return solution;
end

const greedy_best_first_graph_search = best_first_graph_search;

#=

    Graph is a graph that consists of nodes (vertices) and edges (links).

    The Graph constructor uses the keyword 'directed' to specify if the graph

    is directed or undirected.


    For an example Graph instance:

        Graph(dict=Dict([("A", Dict([("B", 1), ("C", 2)]))]))

    The example Graph is a directed graph with 3 vertices ("A", "B", and "C")

    and link "A"=>"B" (length 1) and "A"=>"C" (length 2).

=#
struct Graph{N}
    dict::Dict{N, Any}
    locations::Dict{N, Tuple{Any, Any}}
    directed::Bool

    function Graph{N}(;dict::Union{Nothing, Dict{N, }}=nothing, locations::Union{Nothing, Dict{N, Tuple{Any, Any}}}=nothing, directed::Bool=true) where N
        local ng::Graph;
        if ((typeof(dict) <: Nothing) && (typeof(locations) <: Nothing))
            ng = new(Dict{Any, Any}(), Dict{Any, Tuple{Any, Any}}(), Bool(directed));
        elseif (typeof(locations) <: Nothing)
            ng = new(Dict{eltype(dict.keys), Any}(dict), Dict{Any, Tuple{Any, Any}}(), Bool(directed));
        else
            ng = new(Dict{eltype(dict.keys), Any}(dict), Dict{eltype(locations.keys), Tuple{Any, Any}}(locations), Bool(directed));
        end
        if (!ng.directed)
            make_undirected(ng);
        end
        return ng;
    end

    function Graph{N}(graph::Graph{N}) where N
        return new(Dict{Any, Any}(graph.dict), Dict{String, Tuple{Any, Any}}(graph.locations), Bool(graph.directed));
    end
end

eltype(::Type{<:Graph{T}}) where {T} = T

function make_undirected(graph::Graph)
    for location_A in keys(graph.dict)
        for (location_B, d) in graph.dict[location_A]
            connect_nodes(graph, location_B, location_A, distance=d);
        end
    end
end

"""
    connect_nodes(graph::Graph{N}, A::N, B::N; distance::Int64=Int64(1)) where N

Add a link between Node 'A' to Node 'B'. If the graph is undirected, then add
the inverse link from Node 'B' to Node 'A'.
"""
function connect_nodes(graph::Graph{N}, A::N, B::N; distance::Int64=Int64(1)) where N
    get!(graph.dict, A, Dict{String, Int64}())[B]=distance;
    if (!graph.directed)
        get!(graph.dict, B, Dict{String, Int64}())[A]=distance;
    end
    nothing;
end

"""
    get_linked_nodes(graph::Graph{N}, a::N; b::Union{Nothing, N}=nothing) where N

Return a dictionary of nodes and their distances if the 'b' keyword is not given.
Otherwise, return the distance between 'a' and 'b'.
"""
function get_linked_nodes(graph::Graph{N}, a::N; b::Union{Nothing, N}=nothing) where N
    local linked = get!(graph.dict, a, Dict{Any, Any}());
    if (typeof(b) <: Nothing)
        return linked;
    else
        return get(linked, b, nothing);
    end
end

function get_nodes(graph::Graph)
    return collect(keys(graph.dict));
end

"""
    UndirectedGraph(dict::Dict{T, }, locations::Dict{T, Tuple{Any, Any}}) where T
    UndirectedGraph()

Return an undirected graph from the given dictionary of links 'dict' and dictionary 
of locations 'locations' if given.
"""
function UndirectedGraph(dict::Dict{T, }, locations::Dict{T, Tuple{Any, Any}}) where T
    return Graph{eltype(dict.keys)}(dict=dict, locations=locations, directed=false);
end

function UndirectedGraph()
    return Graph{Any}(directed=false);
end

"""
    RandomGraph()

Return a random graph with the specified nodes and number of links.
"""
function RandomGraph(;nodes::UnitRange=1:10,
                    min_links::Int64=2,
                    width::Int64=400,
                    height::Int64=300,
                    curvature::Function=(function()
                                            return (0.4*rand(RandomDeviceInstance)) + 1.1;
                                        end))
    local g = UndirectedGraph();
    for node in nodes
        g.locations[node] = Tuple((rand(RandomDeviceInstance, 1:width), rand(RandomDeviceInstance, 1:height)));
    end
    for i in 1:min_link
        for node in nodes
            if (get_linked_nodes(g, node) < min_links)
                local here = g.locations[node];
                local neighbor = argmin(nodes, (function(n, ; graph::Graph=g, current_node::Node=node, current_location::Tuple=here)
                                                    if (n == current_node || get_linked_nodes(graph, current_node, n) != nothing)
                                                        return Inf;
                                                    end
                                                    return distance(g.locations[n], current_location);
                                                end));
                local d = distance(g.locations[neighbor], here) * curvature();
                connect(g, node, neighbor, Int64(floor(d)));
            end
        end
    end
    return g;
end

#=

    GraphProblem is the problem of searching a graph from one node to another node.

=#
struct GraphProblem <: AbstractProblem
    initial::String
    goal::String
    graph::Graph
    h::MemoizedFunction


    function GraphProblem(initial_state::String, goal_state::String, graph::Graph)
        return new(initial_state, goal_state, Graph{eltype(graph)}(graph), MemoizedFunction(initial_to_goal_distance));
    end
end

function actions(gp::GraphProblem, loc::String)
    # sorted, so the order does not depend on how a Dict hashes its keys
    return sort(collect(keys(get_linked_nodes(gp.graph,loc))));
end

function get_result(gp::GraphProblem, state::String, action::String)
    return action;
end

function path_cost(gp::GraphProblem, current_cost::Float64, location_A::String, action::String, location_B::String)
    local AB_distance::Float64;
    if (haskey(gp.graph.dict, location_A) && haskey(gp.graph.dict[location_A], location_B))
        AB_distance= Float64(get_linked_nodes(gp.graph,location_A, b=location_B));
    else
        AB_distance = Float64(Inf);
    end
    return current_cost + AB_distance;
end

"""
    initial_to_goal_distance(gp::GraphProblem, n::Node)

Compute the straight line distance between the initial state and goal state.
"""
function initial_to_goal_distance(gp::GraphProblem, n::Node)
    local locations = gp.graph.locations;
    if (isempty(locations))
        return Inf;
    else
        return Float64(floor(distance(locations[n.state], locations[gp.goal])));
    end
end

function initial_to_goal_distance(gp::InstrumentedProblem, n::Node)
    local locations = gp.problem.graph.locations;
    if (isempty(locations))
        return Inf;
    else
        return Float64(floor(distance(locations[n.state], locations[gp.problem.goal])));
    end
end

"""
    bidirectional_search(problem::GraphProblem)

Apply the bidirectional best-first search (Fig. 3.14) with f(n) = g(n) in both directions,
i.e., bidirectional uniform-cost search, to the given graph problem, searching backward on
the graph with its links reversed. The search stops when the two frontiers are exhausted
or when the sum of the path costs at their tops is not less than the cost of the solution.
Return the goal node of an optimal solution, or 'nothing' if there is none.
"""
function bidirectional_search(problem::GraphProblem)
    local reversed_graph = Graph{eltype(problem.graph)}(directed=true);
    for (location_A, links) in problem.graph.dict
        for (location_B, d) in links
            connect_nodes(reversed_graph, location_B, location_A, distance=d);
        end
    end
    local problem_B::GraphProblem = GraphProblem(problem.goal, problem.initial, reversed_graph);
    local g::Function = (function(n::Node)return n.path_cost;end);
    return bidirectional_best_first_search(problem, g, problem_B, g,
                                            terminated=(function(solution, frontier_F::PQueue, frontier_B::PQueue)
                                                            return (isempty(frontier_F) || isempty(frontier_B) ||
                                                                    (!(solution === nothing) &&
                                                                    (solution.path_cost <= frontier_F.array[1][1] + frontier_B.array[1][1])));
                                                        end));
end

"""
    astar_search(problem::GraphProblem; h::Union{Nothing, Function}=nothing)

Apply the A* search (best-first graph search with f(n)=g(n)+h(n)) to the given problem 'problem'.
If the 'h' keyword is not used, this function uses the function problem.h.

This function uses mh as a Function, because using mh as an MemoizedFunction exhibits unusual
behavior when relying on MemoizedFunction by producing unexpected results.
"""
function astar_search(problem::GraphProblem; h::Union{Nothing, Function}=nothing)
    local mh::Function;
    if (!(typeof(h) <: Nothing))
        mh = h;
    else
        mh = problem.h.f;
    end
    return best_first_graph_search(problem,
                                    (function(node::Node; h::Function=mh, prob::GraphProblem=problem)
                                        return node.path_cost + h(prob, node);
                                    end));
end

"""
    astar_search(problem::T; h::Function=heuristic) where {T <: AbstractProblem}

Apply the A* search (Fig. 3.14 with f = g + h) to any problem, with the heuristic h(problem, node).
"""
function astar_search(problem::T; h::Function=heuristic) where {T <: AbstractProblem}
    return best_first_graph_search(problem, (function(node::Node)
                                                return node.path_cost + h(problem, node);
                                            end));
end

"""
    RBFS(problem::T1, node::T2, flmt::Float64, h::MemoizedFunction) where {T1 <: AbstractProblem, T2 <: Node}

Recursively calls RBFS() with a new 'flmt' value and returns its solution to recursive_best_first_search().
"""
function RBFS(problem::T1, node::T2, flmt::Float64, h::MemoizedFunction) where {T1 <: AbstractProblem, T2 <: Node}
    if (goal_test(problem, node.state))
        return node, 0.0;
    end
    local successors = expand(node, problem);
    if (length(successors) == 0)
        return nothing, Inf;
    end
    for successor in successors
        successor.f = max(successor.path_cost + eval_memoized_function(h, problem, successor), node.f);
    end
    while (true)
        sort!(successors, lt=(function(n1::Node, n2::Node)return isless(n1.f, n2.f);end));
        local best::Node = successors[1];
        # an infinite f-value means that every successor failed: with the infinite f-limit of the
        # root the test best.f > f_limit of Fig. 3.26 would never hold
        if ((best.f > flmt) || (best.f == Inf))
            return nothing, best.f;
        end
        local alternative::Float64;
        if (length(successors) > 1)
            # the second best f-value, the best among the alternatives to 'best'
            alternative = successors[2].f;
        else
            alternative = Inf;
        end
        result, best.f = RBFS(problem, best, min(flmt, alternative), h);
        if (!(result === nothing))
            return result, best.f;
        end
    end
end

"""
    recursive_best_first_search(problem::T; h::Union{Nothing, MemoizedFunction}) where {T <: AbstractProblem}

Search the given problem by using the recursive best first search algorithm (Fig. 3.26)
and return the node solution.

solution() can be used on the node solution to reconstruct the path taken to the solution.
"""
function recursive_best_first_search(problem::T; h::Union{Nothing, MemoizedFunction}=nothing) where {T <: AbstractProblem}
    local mh::MemoizedFunction; #memoized h(n) function
    if (!(typeof(h) <: Nothing))
        mh = h;
    else
        mh = problem.h;
    end

    local node = Node{typeof(problem.initial)}(problem.initial);
    node.f = eval_memoized_function(mh, problem, node);
    result, bestf = RBFS(problem, node, Inf, mh);
    return result;
end

function recursive_best_first_search(problem::InstrumentedProblem; h::Union{Nothing, MemoizedFunction}=nothing)
    local mh::MemoizedFunction; #memoized h(n) function
    if (!(typeof(h) <: Nothing))
        mh = h;
    else
        mh = problem.problem.h;
    end

    local node = Node{typeof(problem.problem.initial)}(problem.problem.initial);
    node.f = eval_memoized_function(mh, problem, node);
    result, bestf = RBFS(problem, node, Inf, mh);
    return result;
end

"""
    sma_star_search(problem::T, memory::Int64; h::Union{Nothing, Function}=nothing) where {T <: AbstractProblem}

Search the given problem by the simplified memory-bounded A* algorithm (Section 3.5.5) and
return the goal node of the best solution reachable within 'memory' nodes, or 'nothing' if
no solution fits in it. The search proceeds like A* until the search tree holds 'memory'
nodes, then it drops the worst leaf (the highest f, the oldest among ties) and backs its
f-value up to the parent, which regenerates the forgotten subtree only when every other
path looks worse. A node is ranked by the f of the next successor it would generate, and
it is backed up as soon as all its successors were generated, counting the forgotten ones.
It expands the newest best leaf, so a leaf is never chosen for expansion and deletion at once.

The heuristic h(problem, node) defaults to problem.h, as in astar_search().
"""
function sma_star_search(problem::T, memory::Int64; h::Union{Nothing, Function}=nothing) where {T <: AbstractProblem}
    local mh::Function = if_((h === nothing), (function(p, n)return p.h.f(p, n);end), h);
    local clock::Int64 = 0;
    # Bookkeeping of the nodes in the tree, keyed by the node itself (not by its state).
    local children = IdDict{Node, Vector{Node}}();      # successors currently in memory
    local pending = IdDict{Node, Vector{Any}}();        # actions not tried yet
    local forgotten = IdDict{Node, Vector{Pair{Any, Float64}}}();     # action => backed-up f of a dropped successor
    local times = IdDict{Node, Int64}();

    local make = (function(node::Node, parent_f::Float64, remembered::Union{Nothing, Float64})
                    children[node] = Vector{Node}();
                    pending[node] = reverse(collect(actions(problem, node.state)));
                    forgotten[node] = Vector{Pair{Any, Float64}}();
                    clock = clock + 1;
                    times[node] = clock;
                    if (goal_test(problem, node.state))
                        node.f = max(parent_f, node.path_cost + mh(problem, node));
                    elseif ((node.depth >= memory - 1) || isempty(pending[node]))
                        node.f = Inf;   # it cannot lead to a solution that fits in memory
                    else
                        node.f = max(parent_f, node.path_cost + mh(problem, node), something(remembered, 0.0));
                    end
                    return node;
                end);
    local complete = (function(node::Node)    # all the successors of node are in memory
                        return isempty(pending[node]) && isempty(forgotten[node]);
                    end);
    local backup = (function(node::Union{Nothing, Node})   # once all its successors are generated, a node is worth the best
                        while (!(node === nothing) && isempty(pending[node]))
                            local f::Float64 = minimum(vcat(Float64[c.f for c in children[node]],
                                                            Float64[last(p) for p in forgotten[node]]), init=Inf);
                            if (f == node.f)
                                break;
                            end
                            node.f = f;
                            node = node.parent;
                        end
                        nothing;
                    end);
    local priority = (function(node::Node)    # the f of the next successor node would generate
                        if (!isempty(pending[node]) || goal_test(problem, node.state))
                            return node.f;
                        end
                        return minimum(last(p) for p in forgotten[node]);
                    end);

    local root::Node = make(Node{typeof(problem.initial)}(problem.initial), 0.0, nothing);
    local tree::Vector{Node} = Node[root];
    while (true)
        local n::Union{Nothing, Node} = nothing;
        for x in tree
            if (!complete(x) || goal_test(problem, x.state))
                # the lowest priority, the newest among ties
                if ((n === nothing) || (priority(x), -times[x]) < (priority(n), -times[n]))
                    n = x;
                end
            end
        end
        if ((n === nothing) || (priority(n) == Inf))
            return nothing;
        end
        if (goal_test(problem, n.state))
            return n;
        end
        if (length(tree) >= memory)
            local worst::Union{Nothing, Node} = nothing;
            for x in tree
                if (isempty(children[x]) && !(x === root) && !(x === n))
                    # the highest f, the oldest among ties
                    if ((worst === nothing) || (x.f, -times[x]) > (worst.f, -times[worst]))
                        worst = x;
                    end
                end
            end
            if (worst === nothing)  # the tree is one path that fills the memory
                n.f = Inf;
                empty!(pending[n]);
                empty!(forgotten[n]);
                backup(n.parent);
                continue;
            end
            # Nodes compare by state, so remove this very node, not an equal one.
            filter!(x -> !(x === worst), tree);
            local parent::Node = worst.parent;
            filter!(c -> !(c === worst), children[parent]);
            push!(forgotten[parent], Pair{Any, Float64}(worst.action, worst.f));
            backup(parent);
        end
        local action;
        local remembered::Union{Nothing, Float64} = nothing;
        if (!isempty(pending[n]))
            action = pop!(pending[n]);
        else
            local i::Int64 = argmin([last(p) for p in forgotten[n]]);
            action, remembered = first(forgotten[n][i]), last(forgotten[n][i]);
            deleteat!(forgotten[n], i);
        end
        local s::Node = make(child_node(n, problem, action), n.f, remembered);
        push!(children[n], s);
        push!(tree, s);
        backup(n);
    end
end

"""
    hill_climbing(problem::T; rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}

Return a state that is a local maximum for the given problem 'problem' by using
the hill-climbing search algorithm (Fig. 4.2) on the initial state of the problem, the ties
among the best neighbors broken at random by 'rng'.
"""
function hill_climbing(problem::T; rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}
    local current_node = Node{typeof(problem.initial)}(problem.initial);
    while (true)
        local neighbors = expand(current_node, problem);
        if (length(neighbors) == 0)
            break;
        end
        local neighbor = argmax_random_tie(neighbors,
                                            (function(n::Node,; p::AbstractProblem=problem)
                                                return value(p, n.state);
                                            end), rng=rng);
        if (value(problem, neighbor.state) <= value(problem, current_node.state))
            break;
        end
        current_node = neighbor;
    end
    return current_node.state;
end

"""
    exp_schedule(;kvar::Int64=20, delta::Float64=0.005, lmt::Int64=100)

Return a scheduled time for simulated annealing.
"""
function exp_schedule(;kvar::Int64=20, delta::Float64=0.005, lmt::Int64=100)
    return (function(t::Real; k=kvar, d=delta, limit=lmt)
                return if_((t < limit), (k * exp(-d * t)), 0);
            end);
end

"""
    simulated_annealing(problem::T; schedule::Function=exp_schedule()) where {T <: AbstractProblem}

Return the solution node by applying the simulated annealing algorithm (Fig. 4.5) on the given
problem 'problem' and schedule function 'schedule'. If a solution node can't be found,
this function returns 'nothing' on failure.
"""
function simulated_annealing(problem::T; schedule::Function=exp_schedule(), rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}
    local current_node = Node{typeof(problem.initial)}(problem.initial);
    for t in 0:(typemax(Int64) - 1)
        local temperature::Float64 = schedule(t);
        if (temperature == 0)
            return current_node;
        end
        local neighbors = expand(current_node, problem);
        if (length(neighbors) == 0)
            return current_node;
        end
        local next_node = rand(rng, neighbors);
        delta_e = value(problem, next_node.state) - value(problem, current_node.state);
        if ((delta_e > 0) || (exp(delta_e/temperature) > rand(rng)))
            current_node = next_node;
        end
    end
    return nothing;
end

#=

    and_search() and or_search() are used by and_or_graph_search().

=#
function or_search(problem::T, state::AbstractVector, path::AbstractVector) where {T <: AbstractProblem}
    if (goal_test(problem, state))
        return [];
    end
    if (state in path)
        return nothing;
    end
    for action in actions(problem, state)
        local plan = and_search(problem, get_result(problem, state, action), vcat(path, [state,]));
        if (plan != nothing)
            return [action, plan];
        end
    end
    return nothing;
end

function or_search(problem::T, state::String, path::AbstractVector) where {T <: AbstractProblem}
    if (goal_test(problem, state))
        return [];
    end
    if (state in path)
        return nothing;
    end
    for action in actions(problem, state)
        local plan = and_search(problem, get_result(problem, state, action), vcat(path, [state,]));
        if (plan != nothing)
            return [action, plan];
        end
    end
    return nothing;
end

function and_search(problem::T, states::AbstractVector, path::AbstractVector) where {T <: AbstractProblem}
    local plan = Dict{Any, Any}();
    for state in states
        plan[state] = or_search(problem, state, path);
        if (plan[state] == nothing)
            return nothing;
        end
    end
    return plan;
end

"""
    and_or_graph_search(problem::T) where {T <: AbstractProblem}

Return a conditional plan by using the algorithm for searching and-or graphs (Fig. 4.11)
on the given problem 'problem'. This function returns 'nothing' on failure.
"""
function and_or_graph_search(problem::T) where {T <: AbstractProblem}
    return or_search(problem, problem.initial, []);
end

#=

    OnlineDFSAgentProgram is a online depth first search agent (Fig. 4.21)

    implementation of AgentProgram.

=#
mutable struct OnlineDFSAgentProgram <: AgentProgram
    result::Dict
    untried::Dict
    unbacktracked::Dict
    state::Union{Nothing, String}
    action::Union{Nothing, String}
    problem::AbstractProblem

    function OnlineDFSAgentProgram(problem::T) where {T <: AbstractProblem}
        return new(Dict(), Dict(), Dict(), nothing, nothing, problem);
    end
end

function update_state(odfsap::OnlineDFSAgentProgram, percept::String)
    return percept;
end

function execute(odfsap::OnlineDFSAgentProgram, percept::String)
    local s_prime::String = update_state(odfsap, percept);
    if (goal_test(odfsap.problem, s_prime))
        odfsap.action = nothing;
    else
        if (!(s_prime in keys(odfsap.untried)))
            odfsap.untried[s_prime] = actions(odfsap.problem, s_prime);
        end
        if (!(odfsap.state === nothing))
            if (haskey(odfsap.result, (odfsap.state, odfsap.action)))
                if (s_prime != odfsap.result[(odfsap.state, odfsap.action)])
                    odfsap.result[(odfsap.state, odfsap.action)] = s_prime;
                    pushfirst!(get!(odfsap.unbacktracked, s_prime, []), odfsap.state);
                end
            else
                odfsap.result[(odfsap.state, odfsap.action)] = s_prime;
                pushfirst!(get!(odfsap.unbacktracked, s_prime, []), odfsap.state);
            end
        end
        if (length(odfsap.untried[s_prime]) == 0)
            if (length(get(odfsap.unbacktracked, s_prime, [])) == 0)
                odfsap.action = nothing;
            else
                # the action b such that result[s', b] = POP(unbacktracked[s'])
                first_item = popfirst!(odfsap.unbacktracked[s_prime]);
                for (state, b) in keys(odfsap.result)
                    if (state == s_prime && odfsap.result[(state, b)] == first_item)
                        odfsap.action = b;
                        break;
                    end
                end
            end
        else
            odfsap.action = popfirst!(odfsap.untried[s_prime]);
        end
    end
    odfsap.state = s_prime;
    return odfsap.action;
end

#=

    OnlineSearchProblem is a AbstractProblem implementation of a online search problem

    that can be solved by a online search agent.

=#
struct OnlineSearchProblem <: AbstractProblem
    initial::String
    goal::String
    graph::Graph
    least_costs::Dict
    h::Function

    function OnlineSearchProblem(initial::String, goal::String, graph::Graph, least_costs::Dict)
        return new(initial, goal, graph, least_costs, online_search_least_cost);
    end
end

function actions(osp::OnlineSearchProblem, state::String)
    return sort(collect(keys(osp.graph.dict[state])));
end

function get_result(osp::OnlineSearchProblem, state::String, action::String)
    return osp.graph.dict[state][action];
end

function online_search_least_cost(osp::OnlineSearchProblem, state::String)
    return osp.least_costs[state];
end

function path_cost(osp::OnlineSearchProblem, state1::String, action::String, state2::String)
    return 1;
end

function goal_test(osp::OnlineSearchProblem, state::String)
    if (state == osp.goal)
        return true;
    else
        return false;
    end
end

#=

    PlanRoute is the problem of moving the hybrid wumpus agent (Fig. 7.20) in a 'dimrow' x 'dimrow'

    wumpus world from the position 'initial', a tuple (x, y, orientation), to one of the 'goals'

    ((x, y) squares or (x, y, orientation) positions) through the 'allowed' squares only.

=#
struct PlanRoute <: AbstractProblem
    initial::Tuple{Int64, Int64, String}
    goals::AbstractVector
    allowed::AbstractVector
    dimrow::Int64
end

function actions(problem::PlanRoute, state::Tuple{Int64, Int64, String})
    local x, y, orientation = state;
    # moving forward into a wall only bumps
    local bump = ((x == 1 && orientation == "LEFT") || (y == 1 && orientation == "DOWN") ||
                (x == problem.dimrow && orientation == "RIGHT") || (y == problem.dimrow && orientation == "UP"));
    return bump ? ["TurnLeft", "TurnRight"] : ["Forward", "TurnLeft", "TurnRight"];
end

function get_result(problem::PlanRoute, state::Tuple{Int64, Int64, String}, action::String)
    local x, y, orientation = state;
    if (action == "TurnLeft")
        return (x, y, Dict("UP"=>"LEFT", "LEFT"=>"DOWN", "DOWN"=>"RIGHT", "RIGHT"=>"UP")[orientation]);
    elseif (action == "TurnRight")
        return (x, y, Dict("UP"=>"RIGHT", "RIGHT"=>"DOWN", "DOWN"=>"LEFT", "LEFT"=>"UP")[orientation]);
    end
    local dx, dy = Dict("UP"=>(0, 1), "DOWN"=>(0, -1), "LEFT"=>(-1, 0), "RIGHT"=>(1, 0))[orientation];
    # the agent moves only into an allowed square
    return ((x + dx, y + dy) in problem.allowed) ? (x + dx, y + dy, orientation) : state;
end

function goal_test(problem::PlanRoute, state::Tuple{Int64, Int64, String})
    return any((length(g) == 3) ? (state == Tuple(g)) : ((state[1], state[2]) == Tuple(g)) for g in problem.goals);
end

path_cost(problem::PlanRoute, cost::Float64, state1::Tuple, action::String, state2::Tuple) = cost + 1;

# the Manhattan distance to the nearest goal
function heuristic(problem::PlanRoute, node::Node)
    return minimum(abs(g[1] - node.state[1]) + abs(g[2] - node.state[2]) for g in problem.goals);
end

#=

    LRTAStarAgentProgram is an AgentProgram implementation of LRTA*-Agent (Fig. 4.24).

    The 'result' field is not necessary as the given problem contains the results table.

=#
mutable struct LRTAStarAgentProgram <: AgentProgram
    H::Dict
    state::Union{Nothing, String}
    action::Union{Nothing, String}
    problem::AbstractProblem

    function LRTAStarAgentProgram(problem::T) where {T <: AbstractProblem}
        return new(Dict(), nothing, nothing, problem);
    end
end

function learning_realtime_astar_cost(lrtaap::LRTAStarAgentProgram, state::String, action::String, s_prime::String, H::Dict)
    if (haskey(lrtaap.H, s_prime))
        return path_cost(lrtaap.problem, state, action, s_prime) + lrtaap.H[s_prime];
    else
        return path_cost(lrtaap.problem, state, action, s_prime) + lrtaap.problem.h(lrtaap.problem, s_prime);
    end
end

"""
    execute(lrtaap::LRTAStarAgentProgram, s_prime::String)

Return an action given the percept 's_prime' and by using the LRTA*-Agent
program (Fig. 4.24). If the current state of the agent is at the goal
state, return 'nothing'.
"""
function execute(lrtaap::LRTAStarAgentProgram, s_prime::String)
    if (goal_test(lrtaap.problem, s_prime))
        lrtaap.action = nothing;
        return nothing;
    else
        if (!haskey(lrtaap.H, s_prime))
            lrtaap.H[s_prime] = lrtaap.problem.h(lrtaap.problem, s_prime);
        end
        if (!(lrtaap.state === nothing))
            lrtaap.H[lrtaap.state] = reduce(min, learning_realtime_astar_cost(lrtaap,
                                                                        lrtaap.state,
                                                                        b,
                                                                        get_result(lrtaap.problem, lrtaap.state, b),
                                                                        lrtaap.H)
                                        for b in actions(lrtaap.problem, lrtaap.state));
        end
        lrtaap.action = argmin(actions(lrtaap.problem, s_prime),
                                (function(b::String)
                                    return learning_realtime_astar_cost(lrtaap,
                                                                        s_prime,
                                                                        b,
                                                                        get_result(lrtaap.problem, s_prime, b),
                                                                        lrtaap.H);
                                end));
        lrtaap.state = s_prime;
        return lrtaap.action;
    end
end

"""
    genetic_search(problem::T; ngen::Int64=1000, pmut::Float64=0.1, n::Int64=20, gene_pool::AbstractVector=[0, 1], rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}

Apply genetic_algorithm() to a population of at most 'n' successors of the initial state of the
problem, whose states are arrays of genes from 'gene_pool', with the fitness value(problem, state).
"""
function genetic_search(problem::T; ngen::Int64=1000, pmut::Float64=0.1, n::Int64=20,
                        gene_pool::AbstractVector=[0, 1], rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}
    local s = problem.initial;
    local states = [get_result(problem, s, action) for action in actions(problem, s)];
    shuffle!(rng, states);
    if (length(states) < n)
        n = length(states);
    end
    return genetic_algorithm(states[1:n], (x -> value(problem, x)), gene_pool=gene_pool, ngen=ngen, pmut=pmut, rng=rng);
end

function genetic_algorithm(population::T, fitness::Function; ngen::Int64=1000, pmut::Float64=0.1) where {T <: AbstractVector}
    for i in 1:ngen
        local new_population = Array{Any, 1}();
        for j in 1:length(population)
            local fitnesses = map(fitness, population);
            p1, p2 = weighted_sample_with_replacement(population, fitnesses, 2);
            local child = mate(p1, p2);
            if (rand(RandomDeviceInstance) < pmut)
                mutate(child);
            end
            push!(new_population, child);
        end
        population = new_population;
    end
    return argmax(population, fitness);
end

# Simplified road map of Romania example (Fig. 3.2)
romania = UndirectedGraph(Dict(
                            Pair("A", Dict("Z"=>75, "S"=>140, "T"=>118)),
                            Pair("B", Dict("U"=>85, "P"=>101, "G"=>90, "F"=>211)),
                            Pair("C", Dict("D"=>120, "R"=>146, "P"=>138)),
                            Pair("D", Dict("M"=>75)),
                            Pair("E", Dict("H"=>86)),
                            Pair("F", Dict("S"=>99)),
                            Pair("H", Dict("U"=>98)),
                            Pair("I", Dict("V"=>92, "N"=>87)),
                            Pair("L", Dict("T"=>111, "M"=>70)),
                            Pair("O", Dict("Z"=>71, "S"=>151)),
                            Pair("P", Dict("R"=>97)),
                            Pair("R", Dict("S"=>80)),
                            Pair("U", Dict("V"=>142)),
                                ),
                            Dict{String, Tuple{Any, Any}}(
                                "A"=>( 91, 492), "B"=>(400, 327), "C"=>(253, 288), "D"=>(165, 299),
                                "E"=>(562, 293), "F"=>(305, 449), "G"=>(375, 270), "H"=>(534, 350),
                                "I"=>(473, 506), "L"=>(165, 379), "M"=>(168, 339), "N"=>(406, 537),
                                "O"=>(131, 571), "P"=>(320, 368), "R"=>(233, 410), "S"=>(207, 457),
                                "T"=>( 94, 410), "U"=>(456, 350), "V"=>(509, 444), "Z"=>(108, 531),
                                )
                            );

# One-dimensional state space example (Fig. 4.23)
one_dim_state_space = Graph{String}(dict=Dict{String, Dict{String, String}}([Pair("State_1", Dict([Pair("Right", "State_2")])),
                                        Pair("State_2", Dict([Pair("Right", "State_3"),
                                                            Pair("Left", "State_1")])),
                                        Pair("State_3", Dict([Pair("Right", "State_4"),
                                                            Pair("Left", "State_2")])),
                                        Pair("State_4", Dict([Pair("Right", "State_5"),
                                                            Pair("Left", "State_3")])),
                                        Pair("State_5", Dict([Pair("Right", "State_6"),
                                                            Pair("Left", "State_4")])),
                                        Pair("State_6", Dict([Pair("Left", "State_5")]))]));

one_dim_state_space_least_costs = Dict([Pair("State_1", 8),
                                        Pair("State_2", 9),
                                        Pair("State_3", 2),
                                        Pair("State_4", 2),
                                        Pair("State_5", 4),
                                        Pair("State_6", 3)]);

# Principal states and territories of Australia example (Fig. 6.1)
australia = UndirectedGraph(Dict(
                                Pair("T",   Dict()),
                                Pair("SA",  Dict("WA"=>1, "NT"=>1, "Q"=>1, "NSW"=>1, "V"=>1)),
                                Pair("NT",  Dict("WA"=>1, "Q"=>1)),
                                Pair("NSW", Dict("Q"=>1, "V"=>1)),
                            ),
                            Dict{String, Tuple{Any, Any}}("WA"=>(120, 24), "NT"=>(135, 20), "SA"=>(135, 30),
                                "Q"=>(145, 20), "NSW"=>(145, 32), "T"=>(145, 42), "V"=>(145, 37),
                                )
                            );

#=

    NQueensProblem is the problem of placing 'N' non-attacking queens on a 'N'x'N' chess board.

    Each state is represented as an 'N' element array where the value of 'r' at index 'c' implies

    that a queen occupies the position at row 'r' and column 'c'. The columns are values are filled

    from left to right.

=#
struct NQueensProblem <: AbstractProblem
    N::Int64
    initial::Array{Union{Nothing, Int64}, 1}

    function NQueensProblem(n::Int64)
        return new(n, fill(nothing, n));
    end
end

function actions(problem::NQueensProblem, state::AbstractVector)
    if (!(state[length(state)] === nothing))
        return Array{Any, 1}([]);
    else
        local col = utils.null_index(state);
        return collect(row for row in 1:problem.N if (!conflicted(problem, state, row, col)));
    end
end

function conflict(problem::NQueensProblem, row1::Int64, col1::Int64, row2::Int64, col2::Int64)
    return ((row1 == row2) ||
            (col1 == col2) ||
            (row1 - col1 == row2 - col2) ||
            (row1 + col1 == row2 + col2));
end

function conflict(problem::NQueensProblem, row1::Int64, col1::Int64, row2::Nothing, col2::Int64)
    error("conflict(): 'row2' is not initialized!");
end

function conflicted(problem::NQueensProblem, state::AbstractVector, row::Int64, col::Int64)
    return any(conflict(problem, row, col, state[i], i) for i in 1:(col-1));
end

function get_result(problem::NQueensProblem, state::AbstractVector, row::Int64)
    local col = utils.null_index(state);
    local new_result = deepcopy(state);
    new_result[col] = row;
    return new_result;
end

function goal_test(problem::NQueensProblem, state::AbstractVector)
    if ((state[length(state)] === nothing))
        return false;
    end
    return !any(conflicted(problem, state, state[col], col) for col in 1:length(state));
end

capital_case_alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

cubes16 = Array{String, 1}(["FORIXB", "MOQABJ", "GURILW", "SETUPL",
                            "CMPDAE", "ACITAO", "SLCRAE", "ROMASH",
                            "NODESW", "HEFIYE", "ONUDTK", "TEVIGN",
                            "ANEDVZ", "PINESH", "ABILYT", "GKYLEU"]);

function random_boggle(;n::Int64=4)
    local cubes = collect(cubes16[(i % 16) + 1] for i in 0:((n * n) - 1));
    shuffle!(RandomDeviceInstance, cubes);
    return map((function(array::String)
                    return rand(RandomDeviceInstance, collect(array));
                end), cubes);
end

boyan_best = collect("RSTCSDEIAEGNLRPEATESMSSID");

function print_boggle(board::Array{Char, 1})
    local nn::Int64 = length(board);
    local n::Int64 = int_sqrt(nn);
    local board_str::String = "";
    for i in 0:(nn - 1)
        if ((i % n == 0) && (i > 0))
            board_str = board_str * "\n";
        end
        if (board[i + 1] == 'Q')
            board_str = board_str * "Qu ";
        else
            board_str = board_str * String([board[i + 1]]) * "  ";
        end
    end
    print(board_str);
    nothing;
end

function boggle_neighbors(nn::Int64; cache::Dict=Dict{Any, Any}())
    if haskey(cache, nn)
        return cache[nn];
    end
    local n::Int64 = int_sqrt(nn)
    local neighbors::AbstractVector = Array{Any, 1}(undef, nn);
    for i in 0:(nn - 1)
        neighbors[i + 1] = Array{Int64, 1}([]);
        on_top::Bool = (i < n);
        on_bottom::Bool = (i >= (nn - n));
        on_left::Bool = (i % n == 0);
        on_right::Bool = ((i + 1) % n == 0);
        if (!on_top)
            push!(neighbors[i + 1], (i + 1) - n);
            if (!on_left)
                push!(neighbors[i + 1], (i + 1) - n - 1);
            end
            if (!on_right)
                push!(neighbors[i + 1], (i + 1) - n + 1);
            end
        end
        if (!on_bottom)
            push!(neighbors[i + 1], (i + 1) + n);
            if (!on_left)
                push!(neighbors[i + 1], (i + 1) + n - 1);
            end
            if (!on_right)
                push!(neighbors[i + 1], (i + 1) + n + 1);
            end
        end
        if (!on_left)
            push!(neighbors[i + 1], (i + 1) - 1);
        end
        if (!on_right)
            push!(neighbors[i + 1], (i + 1) + 1);
        end
    end
    cache[nn] = neighbors;
    return neighbors;
end

function int_sqrt(n::Number)
    return Int64(sqrt(n));
end

#=

    WordList contains an array of words.

=#
struct WordList
    words::Array{String, 1}
    bounds::Dict{Char, Tuple{Any, Any}}

    function WordList(filename::String; min_len::Int64=3)
        local wlba = read(filename);
        local wls = uppercase(String(wlba));
        local wlsa = sort(map(strip, split(wls, '\n')));
        local wlsa_filtered = collect(s for s in wlsa if (length(s) >= min_len));
        nwl::WordList = new(wlsa_filtered, Dict{Char, Tuple{Any, Any}}());
        for c in capital_case_alphabet
            fc::Char = c + 1;   #following character
            nwl.bounds[c] = (searchsorted(nwl.words, String([c]), 1, length(nwl.words), Base.Order.Forward).stop + 1,
                        searchsorted(nwl.words, String([fc]), 1, length(nwl.words), Base.Order.Forward).stop + 1);
        end
        return nwl;
    end
end

function lookup(wl::WordList, prefix::String; lo::Int64=1, hi::Union{Nothing, Int64}=nothing)
    local words = wl.words;
    if (typeof(hi) <: Nothing)
        hi = length(words);
    end
    local i::Int64 = searchsorted(words, prefix, lo, hi, Base.Order.Forward).start;

    #'i' is only larger than length of words when the returned index is not in WordList.
    if (i <= length(words) && startswith(words[i], prefix))
        return i, (words[i] == prefix);
    else
        return nothing, false;
    end
end

length(wl::WordList) = length(wl.words);

in(prefix::String, wl::WordList) = getindex(lookup(wl, prefix), 2);

#=

    BoggleFinder contains the words found on the Boggle board

    and the array of possible words for the Boggle board.

=#
mutable struct BoggleFinder
    wordlist::WordList
    scores::AbstractVector
    found::Dict
    board::AbstractVector
    neighbors::AbstractVector

    function BoggleFinder(;board::Union{Nothing, AbstractVector}=nothing, fn::Union{Nothing, String}=nothing)
        local wlfn::String;
        if (typeof(fn) <: Nothing)
            if (is_windows())
                wlfn = "..\\aima-data\\EN-text\\wordlist.txt";
            elseif (is_apple() || is_unix())
                wlfn = "../aima-data/EN-text/wordlist.txt";
            end
        else
            wlfn = fn;
        end
        nbf = new(WordList(wlfn),
                vcat([0, 0, 0, 0, 1, 2, 3, 5], fill(11, 100)),
                Dict{Any, Any}())
        if (!(typeof(board) <: Nothing))
            set_board(nbf, board=board);
        end
        return nbf;
    end
end

function set_board(bf::BoggleFinder; board::Union{Nothing, AbstractVector}=nothing)
    if (typeof(board) <: Nothing)
        board = random_boggle();
    end
    bf.board = board;
    bf.neighbors = boggle_neighbors(length(board));
    bf.found = Dict{Any, Any}();
    for i in 1:length(board)
        lo::Int64, hi::Int64 = bf.wordlist.bounds[board[i]];
        find(bf, lo, hi, i, [], "");
    end
    return bf;
end

function find(bf::BoggleFinder, lo::Int64, hi::Int64, i::Int64, visited::AbstractVector, prefix::String)
    if i in visited
        return nothing;
    end
    wordpos, is_word::Bool = lookup(bf.wordlist, prefix, lo=lo, hi=hi);
    if (!(typeof(wordpos) <: Nothing))
        if (is_word)
            bf.found[prefix] = true;
        end
        push!(visited, i);
        local c = bf.board[i];
        if (c == 'Q')
            c = "QU";
        else
            c = String([c]);
        end
        prefix = prefix * c;
        for j in bf.neighbors[i]
            find(bf, wordpos, hi, j, visited, prefix);
        end
        pop!(visited);
    end
    return nothing;
end

function words(bf::BoggleFinder)
    return collect(keys(bf.found));
end

function score(bf::BoggleFinder)
    return sum(collect(scores[len(w)] for w in words(bf)));
end

length(bf::BoggleFinder) = length(bf.found);

"""
    boggle_hill_climbing(;board::Union{Nothing, AbstractVector}=nothing, ntimes::Int64=100, verbose::Bool=true)

Solve the inverse Boggle by using hill climbing (initially use a random Boggle board and changing it).

Return the best Boggle board and its length.
"""
function boggle_hill_climbing(;board::Union{Nothing, AbstractVector}=nothing, ntimes::Int64=100, verbose::Bool=true)
    finder = BoggleFinder();
    if (typeof(board) <: Nothing)
        board = random_boggle();
    end
    local best_length::Int64 = length(set_board(finder, board=board));
    for t in 1:ntimes
        i, old_char = mutate_boggle(board);
        local new_length::Int64 = length(set_board(finder, board=board));
        if (new_length > best_length)
            best_length = new_length;
            if (verbose)
                println(best_length, " ", t, " ", board);
            end
        else
            board[i] = old_char;
        end
    end
    if (verbose)
        print_boggle(board);
    end
    return board, best_length;
end

function mutate_boggle(board::AbstractArray)
    local i::Int64 = rand(RandomDeviceInstance, 1:length(board));
    local old_char::Char = board[i];
    board[i] = rand(RandomDeviceInstance, collect(rand(RandomDeviceInstance, cubes16)));
    return i, old_char;
end

function execute_searcher(searcher::Function, problem::T) where {T <: AbstractProblem}
    local p = InstrumentedProblem(problem);
    searcher(p);
    return p;
end

function compare_searchers(problems::Array{T, 1},
                            header::Array{String, 1};
                            searchers::Array{Function, 1}=[breadth_first_tree_search,
                                                        breadth_first_search,
                                                        depth_first_graph_search,
                                                        iterative_deepening_search,
                                                        depth_limited_search,
                                                        recursive_best_first_search]) where {T <: AbstractProblem}
    local table = vcat(permutedims(hcat(header), [2, 1]), 
                        hcat(map(f -> string(nameof(f)), searchers), 
                            permutedims(reduce(hcat,
                                collect(
                                    collect(format_instrumented_results(execute_searcher(s, p)) for p in problems)
                                for s in searchers)),
                            [2,1])));
    return table;
end

function beautify_node(n::Node)
    return @sprintf("%s%s%s", "<Node ", string(n.state), ">");
end


"""
    path_states(n::Node)

Return the states along the path from the root node of node 'n' to 'n'.
"""
function path_states(n::Node)
    return [node.state for node in path(n)];
end

"""
    heuristic(problem::T, node::Node) where {T <: AbstractProblem}

Return the heuristic estimate h(n) of the cost from the given node 'node' to a goal of
the problem 'problem'. It is the default 'h' of astar_search(), astar_tree_search() and
iterative_deepening_astar_search(), and each problem with a heuristic defines its own method.
"""
function heuristic(gp::GraphProblem, node::Node)
    return initial_to_goal_distance(gp, node);
end

function heuristic(ip::InstrumentedProblem, node::Node)
    return heuristic(ip.problem, node);
end

"""
    heuristic(problem::NQueensProblem, node::Node)

Return the number of ordered pairs of queens that attack each other in the state of 'node'.
"""
function heuristic(problem::NQueensProblem, node::Node)
    local state = node.state;
    local num_conflicts::Int64 = 0;
    for c1 in 1:length(state), c2 in 1:length(state)
        if (c1 != c2 && !(state[c1] === nothing) && !(state[c2] === nothing))
            num_conflicts = num_conflicts + Int64(conflict(problem, state[c1], c1, state[c2], c2));
        end
    end
    return Float64(num_conflicts);
end

"""
    best_first_tree_search(problem::T, f::Function) where {T <: AbstractProblem}

Search the nodes with the lowest f scores first, without remembering the states already
reached. This is the tree-search counterpart of best_first_graph_search(): it is faster when
the state space is a tree, but it does not terminate on a graph with cycles unless f grows
along every path (as the path cost does).
"""
function best_first_tree_search(problem::T, f::Function) where {T <: AbstractProblem}
    local node = Node{typeof(problem.initial)}(problem.initial);
    local frontier = PQueue();
    push!(frontier, node, f);
    while (length(frontier) != 0)
        node = pop!(frontier);
        if (goal_test(problem, node.state))
            return node;
        end
        for child in expand(node, problem)
            push!(frontier, child, f);
        end
    end
    return nothing;
end

const greedy_best_first_tree_search = best_first_tree_search;

"""
    uniform_cost_tree_search(problem::T) where {T <: AbstractProblem}

Tree-search version of the uniform-cost search (Fig. 3.14).
"""
function uniform_cost_tree_search(problem::T) where {T <: AbstractProblem}
    return best_first_tree_search(problem, (n::Node -> n.path_cost));
end

"""
    astar_tree_search(problem::T; h::Function=heuristic) where {T <: AbstractProblem}

Tree-search version of the A* search (best-first tree search with f(n) = g(n) + h(n)),
with the heuristic h(problem, node).
"""
function astar_tree_search(problem::T; h::Function=heuristic) where {T <: AbstractProblem}
    return best_first_tree_search(problem, (n::Node -> n.path_cost + h(problem, n)));
end

"""
    iterative_deepening_astar_search(problem::T; h::Function=heuristic) where {T <: AbstractProblem}

Apply the iterative-deepening A* search (Section 3.5.3) to the given problem: repeatedly run a
depth-first search bounded by an f = g + h contour, raising the bound to the smallest f that
exceeded it, until a goal within the bound is found. Return the goal node, or 'nothing'.
"""
function iterative_deepening_astar_search(problem::T; h::Function=heuristic) where {T <: AbstractProblem}
    local f = (n::Node -> n.path_cost + h(problem, n));
    local contour;
    contour = function(node::Node, bound::Float64)
        local fn::Float64 = f(node);
        if (fn > bound)
            return fn;
        end
        if (goal_test(problem, node.state))
            return node;
        end
        local minimum::Float64 = Inf;
        local ancestors = path_states(node);
        for child in expand(node, problem)
            # avoid the cycles along the current path
            if (!(child.state in ancestors))
                local result = contour(child, bound);
                if (result isa Node)
                    return result;
                end
                minimum = min(minimum, result);
            end
        end
        return minimum;
    end
    local root = Node{typeof(problem.initial)}(problem.initial);
    local bound::Float64 = f(root);
    while (true)
        local result = contour(root, bound);
        if (result isa Node)
            return result;
        elseif (result == Inf)
            return nothing;
        end
        bound = result;
    end
end

#=

    EightPuzzle is the problem of sliding the tiles numbered from 1 to 8 on a 3x3 board where

    one of the squares is blank (Fig. 3.3). A state is a tuple of 9 integers, whose i-th element

    is the tile at the i-th square in row-major order (0 for the blank).

=#
abstract type AbstractSlidingPuzzle <: AbstractProblem end;

struct EightPuzzle <: AbstractSlidingPuzzle
    initial::NTuple{9, Int64}
    goal::NTuple{9, Int64}

    function EightPuzzle(initial::NTuple{9, Int64}; goal::NTuple{9, Int64}=(1, 2, 3, 4, 5, 6, 7, 8, 0))
        return new(initial, goal);
    end
end

EightPuzzle(initial::NTuple{9, Int64}, goal::NTuple{9, Int64}) = EightPuzzle(initial, goal=goal);

"""
    find_blank_square(problem, state::Tuple)

Return the index of the blank square in the given state.
"""
find_blank_square(problem::AbstractSlidingPuzzle, state::Tuple) = findfirst(isequal(0), state);

sliding_puzzle_size(problem::EightPuzzle) = 3;

function actions(problem::AbstractSlidingPuzzle, state::NTuple{N, Int64}) where N
    local n::Int64 = sliding_puzzle_size(problem);
    local i::Int64 = find_blank_square(problem, state) - 1;
    local possible_actions = ["UP", "DOWN", "LEFT", "RIGHT"];
    (i % n == 0) && filter!(a -> a != "LEFT", possible_actions);
    (i < n) && filter!(a -> a != "UP", possible_actions);
    (i % n == n - 1) && filter!(a -> a != "RIGHT", possible_actions);
    (i >= n * n - n) && filter!(a -> a != "DOWN", possible_actions);
    return possible_actions;
end

function get_result(problem::AbstractSlidingPuzzle, state::NTuple{N, Int64}, action::String) where N
    local n::Int64 = sliding_puzzle_size(problem);
    local blank::Int64 = find_blank_square(problem, state);
    local neighbor::Int64 = blank + Dict("UP"=>-n, "DOWN"=>n, "LEFT"=>-1, "RIGHT"=>1)[action];
    local new_state = collect(state);
    new_state[blank], new_state[neighbor] = new_state[neighbor], new_state[blank];
    return Tuple(new_state);
end

goal_test(problem::EightPuzzle, state::Tuple) = (state == problem.goal);

path_cost(problem::AbstractProblem, cost::Float64, state1::Tuple, action, state2::Tuple) = cost + 1.0;

function count_inversions(state::Tuple)
    local inversions::Int64 = 0;
    for i in 1:length(state), j in (i + 1):length(state)
        if (state[i] != 0 && state[j] != 0 && state[i] > state[j])
            inversions = inversions + 1;
        end
    end
    return inversions;
end

"""
    check_solvability(problem::EightPuzzle, state::Tuple)

Return whether the goal (1, ..., 8, 0) can be reached from the given state, i.e., whether the
number of inversions is even.
"""
check_solvability(problem::EightPuzzle, state::Tuple) = iseven(count_inversions(state));

"""
    heuristic(problem::EightPuzzle, node::Node)

Return the number of misplaced tiles, the blank excluded (h1 of section 3.6.1).
"""
# the blank is not a tile: counting it would overestimate, e.g., 2 for a state one move from the goal
heuristic(problem::EightPuzzle, node::Node) = Float64(sum(s != 0 && s != g for (s, g) in zip(node.state, problem.goal)));

#=

    NPuzzle generalizes the EightPuzzle to the tiles numbered from 1 to n^2 - 1 on a nxn board.

    Without an initial state the puzzle starts from the goal shuffled by 'shuffle' random moves.

=#
struct NPuzzle{N} <: AbstractSlidingPuzzle
    initial::NTuple{N, Int64}
    goal::NTuple{N, Int64}
    size::Int64

    function NPuzzle(;initial::Union{Nothing, Tuple}=nothing, goal::Union{Nothing, Tuple}=nothing,
                    size::Int64=3, shuffle::Int64=10, rng::AbstractRNG=RandomDeviceInstance)
        local N = size * size;
        local g = (goal === nothing) ? (Tuple(1:(N - 1))..., 0) : goal;
        local s = (initial === nothing) ? g : initial;
        local np = new{N}(s, g, size);
        for _ in 1:shuffle
            s = get_result(np, s, rand(rng, actions(np, s)));
        end
        np = new{N}(s, g, size);
        if (length(g) != N || length(s) != N)
            error("NPuzzle(): the states must have ", N, " squares!");
        end
        if (!check_solvability(np, s))
            error("NPuzzle(): the puzzle is not solvable from the given initial state!");
        end
        return np;
    end
end

sliding_puzzle_size(problem::NPuzzle) = problem.size;

goal_test(problem::NPuzzle, state::Tuple) = (state == problem.goal);

"""
    check_solvability(problem::NPuzzle, state::Tuple)

Return whether the puzzle is solvable from the given state: for an odd size the number of
inversions must be even, for an even size its parity must differ from the parity of the row
of the blank, counted from the top.
"""
function check_solvability(problem::NPuzzle, state::Tuple)
    local inversions = count_inversions(state);
    if (isodd(problem.size))
        return iseven(inversions);
    end
    local row = div(find_blank_square(problem, state) - 1, problem.size);
    return isodd(row + inversions);
end

heuristic(problem::NPuzzle, node::Node) = Float64(sum(s != 0 && s != g for (s, g) in zip(node.state, problem.goal)));

#=

    DisjointSets is a union-find structure with union by rank, used to build the minimum

    spanning tree of the TravelingSalesman heuristic.

=#
struct DisjointSets{T}
    parent::Dict{T, T}
    rank::Dict{T, Int64}

    DisjointSets{T}() where T = new(Dict{T, T}(), Dict{T, Int64}());
end

function make_set!(ds::DisjointSets, vertex)
    ds.parent[vertex] = vertex;
    ds.rank[vertex] = 0;
    nothing;
end

function find(ds::DisjointSets, vertex)
    return (ds.parent[vertex] == vertex) ? vertex : find(ds, ds.parent[vertex]);
end

function union!(ds::DisjointSets, u, v)
    local ru = find(ds, u);
    local rv = find(ds, v);
    if (ds.rank[ru] > ds.rank[rv])
        ds.parent[rv] = ru;
    elseif (ds.rank[ru] < ds.rank[rv])
        ds.parent[ru] = rv;
    else
        ds.parent[ru] = rv;
        ds.rank[rv] = ds.rank[rv] + 1;
    end
    return ds;
end

#=

    TravelingSalesman is the problem of finding the shortest tour that visits every city once

    and returns to the start (section 4.1). A state is the tuple of the cities visited so far.

=#
struct TravelingSalesman <: AbstractProblem
    initial::Tuple
    cities::Vector{Int64}
    distances::Dict{Tuple{Int64, Int64}, Float64}

    function TravelingSalesman(all_cities::Dict{Int64, <:Tuple}; initial::Tuple=(first(sort(collect(keys(all_cities)))),))
        local cities = sort(collect(keys(all_cities)));
        local d = Dict{Tuple{Int64, Int64}, Float64}((i, j)=>distance(Tuple(all_cities[i]), Tuple(all_cities[j]))
                                                    for i in cities for j in cities);
        return new(initial, cities, d);
    end
end

unvisited_cities(problem::TravelingSalesman, state::Tuple) = [c for c in problem.cities if !(c in state)];

function actions(problem::TravelingSalesman, state::Tuple)
    return (length(state) == length(problem.cities)) ? [first(state)] : unvisited_cities(problem, state);
end

get_result(problem::TravelingSalesman, state::Tuple, action::Int64) = (state..., action);

function goal_test(problem::TravelingSalesman, state::Tuple)
    return length(state) == length(problem.cities) + 1 && first(state) == last(state);
end

function path_cost(problem::TravelingSalesman, cost::Float64, state1::Tuple, action::Int64, state2::Tuple)
    return cost + problem.distances[(last(state1), last(state2))];
end

"""
    value(problem::TravelingSalesman, state::Tuple)

Return the length of the (possibly partial) tour 'state'.
"""
function value(problem::TravelingSalesman, state::Tuple)
    return sum((problem.distances[(state[i], state[i + 1])] for i in 1:(length(state) - 1)), init=0.0);
end

"""
    heuristic(problem::TravelingSalesman, node::Node)

Return the total edge weight of the minimum spanning tree (Kruskal) over the cities that
have not been visited yet, an admissible heuristic.
"""
function heuristic(problem::TravelingSalesman, node::Node)
    local unvisited = unvisited_cities(problem, node.state);
    local ds = DisjointSets{Int64}();
    for v in unvisited
        make_set!(ds, v);
    end
    local edges = [(u, v) for u in unvisited for v in unvisited if (u < v)];
    sort!(edges, by=(e -> problem.distances[e]));
    local forest::Float64 = 0.0;
    for (u, v) in edges
        if (find(ds, u) != find(ds, v))
            forest = forest + problem.distances[(u, v)];
            union!(ds, u, v);
        end
    end
    return forest;
end

#=

    PourProblem is the problem of pouring water between jugs to obtain some water level

    in one of them. A state is the tuple of the levels, 'capacities' the tuple of the capacities

    and 'goals' the levels to reach, e.g., PourProblem((0, 0), [4], (3, 5)).

=#
struct PourProblem <: AbstractProblem
    initial::Tuple
    goals::Vector{Int64}
    capacities::Tuple
end

function actions(problem::PourProblem, state::Tuple)
    local jugs = 1:length(state);
    return vcat(Any[("Fill", i) for i in jugs if (state[i] != problem.capacities[i])],
                Any[("Dump", i) for i in jugs if (state[i] != 0)],
                Any[("Pour", i, j) for i in jugs for j in jugs if (i != j)]);
end

function get_result(problem::PourProblem, state::Tuple, action::Tuple)
    local result = collect(state);
    local act, i, j = action[1], action[2], action[end];
    if (act == "Fill")
        result[i] = problem.capacities[i];
    elseif (act == "Dump")
        result[i] = 0;
    elseif (act == "Pour")
        local a, b = state[i], state[j];
        result[i], result[j] = (a + b <= problem.capacities[j]) ? (0, a + b) :
                                (a + b - problem.capacities[j], problem.capacities[j]);
    else
        error("get_result(): unknown action ", action, "!");
    end
    return Tuple(result);
end

goal_test(problem::PourProblem, state::Tuple) = any(level in problem.goals for level in state);

# The moves of PeakFindingProblem and GridProblem, in a fixed order.
const directions4 = [Pair("W", (-1, 0)), Pair("N", (0, 1)), Pair("E", (1, 0)), Pair("S", (0, -1))];
const directions8 = vcat(directions4, [Pair("NW", (-1, 1)), Pair("NE", (1, 1)), Pair("SE", (1, -1)), Pair("SW", (-1, -1))]);

direction_vector(directions::AbstractVector, action::String) = last(directions[findfirst(p -> first(p) == action, directions)]);

#=

    PeakFindingProblem is the problem of finding the highest peak in a grid of values, the state

    being the (row, column) index of a cell, for the local search algorithms of section 4.1.

=#
mutable struct PeakFindingProblem <: AbstractProblem
    initial::Tuple{Int64, Int64}
    grid::Matrix
    directions::Vector{Pair{String, Tuple{Int64, Int64}}}

    function PeakFindingProblem(initial::Tuple{Int64, Int64}, grid::AbstractMatrix; directions::AbstractVector=directions4)
        checkbounds(Bool, grid, initial...) || error("PeakFindingProblem(): the initial state ", initial, " is not on the grid!");
        return new(initial, Matrix(grid), directions);
    end
end

PeakFindingProblem(initial::Tuple{Int64, Int64}, grid::AbstractVector; directions::AbstractVector=directions4) =
    PeakFindingProblem(initial, permutedims(reduce(hcat, grid)), directions=directions);

function actions(problem::PeakFindingProblem, state::Tuple{Int64, Int64})
    local n, m = size(problem.grid);
    return [a for (a, d) in problem.directions
            if (1 <= state[1] + d[1] <= n && 1 <= state[2] + d[2] <= m)];
end

get_result(problem::PeakFindingProblem, state::Tuple{Int64, Int64}, action::String) =
    state .+ direction_vector(problem.directions, action);

value(problem::PeakFindingProblem, state::Tuple{Int64, Int64}) = problem.grid[state[1], state[2]];

goal_test(problem::PeakFindingProblem, state::Tuple{Int64, Int64}) = false;

#=

    GridProblem is the shortest-path problem on a 'width'x'height' grid of (x, y) cells, with

    1 <= x <= width and 1 <= y <= height, moving by unit steps between the cells that are not

    obstacles, 4-connected by default (directions8 for the 8-connected grid).

=#
struct GridProblem <: AbstractProblem
    initial::Tuple{Int64, Int64}
    goal::Tuple{Int64, Int64}
    width::Int64
    height::Int64
    obstacles::Set{Tuple{Int64, Int64}}
    directions::Vector{Pair{String, Tuple{Int64, Int64}}}

    function GridProblem(initial::Tuple{Int64, Int64}, goal::Tuple{Int64, Int64}, width::Int64, height::Int64;
                        obstacles=(), directions::AbstractVector=directions4)
        return new(initial, goal, width, height, Set{Tuple{Int64, Int64}}(obstacles), directions);
    end
end

"""
    passable(problem::GridProblem, cell::Tuple)

Return whether the cell is on the grid and is not an obstacle.
"""
function passable(problem::GridProblem, cell::Tuple)
    return 1 <= cell[1] <= problem.width && 1 <= cell[2] <= problem.height && !(cell in problem.obstacles);
end

actions(problem::GridProblem, state::Tuple{Int64, Int64}) =
    [a for (a, d) in problem.directions if passable(problem, state .+ d)];

get_result(problem::GridProblem, state::Tuple{Int64, Int64}, action::String) =
    state .+ direction_vector(problem.directions, action);

goal_test(problem::GridProblem, state::Tuple{Int64, Int64}) = (state == problem.goal);

heuristic(problem::GridProblem, node::Node) = Float64(sum(abs.(node.state .- problem.goal)));

#=

    SlidingManipulatorsProblem is the configuration space of two square blocks of side 2 of

    exercises 25.3 and 25.4: A slides along the x-axis and B along the y-axis, both between

    -'limit' and 'limit', and a configuration (x, y) gives the centres of A, at (x, 0), and of B,

    at (0, y). The blocks may touch but not overlap. The space is discretised with the given

    step, and hill climbing descends the potential, by default that of exercise 25.4:

    D(A, Goal)^2 + D(B, Goal)^2 + 1 / D(A, B)^2.

=#
struct SlidingManipulatorsProblem <: AbstractProblem
    initial::Tuple{Float64, Float64}
    goal::Tuple{Float64, Float64}
    step::Float64
    limit::Float64
    potential::Function

    function SlidingManipulatorsProblem(initial, goal; step::Real=0.5, potential::Union{Nothing, Function}=nothing, limit::Real=10)
        local g = (Float64(goal[1]), Float64(goal[2]));
        return new((Float64(initial[1]), Float64(initial[2])), g, Float64(step), Float64(limit),
                    (potential === nothing) ? (state -> sliding_manipulators_potential(g, state)) : potential);
    end
end

# the blocks do not overlap (touching is allowed)
sliding_manipulators_free(state) = (abs(state[1]) >= 2 || abs(state[2]) >= 2);

# the distance between the closest points of A and B
sliding_manipulators_distance(state) = hypot(max(0, abs(state[1]) - 2), max(0, abs(state[2]) - 2));

"""
    sliding_manipulators_potential(goal, state)

Return D(A, Goal)^2 + D(B, Goal)^2 + 1 / D(A, B)^2, infinite when the blocks touch.
"""
function sliding_manipulators_potential(goal, state)
    local d = sliding_manipulators_distance(state);
    return (state[1] - goal[1])^2 + (state[2] - goal[2])^2 + ((d > 0) ? 1 / d^2 : Inf);
end

# move A or B by one step, staying on the rods and in free space
function actions(problem::SlidingManipulatorsProblem, state::Tuple{Float64, Float64})
    local moves = [(problem.step, 0.0), (-problem.step, 0.0), (0.0, problem.step), (0.0, -problem.step)];
    return [m for m in moves if (all(abs(c) <= problem.limit for c in state .+ m) && sliding_manipulators_free(state .+ m))];
end

get_result(problem::SlidingManipulatorsProblem, state::Tuple{Float64, Float64}, action::Tuple{Float64, Float64}) = state .+ action;

goal_test(problem::SlidingManipulatorsProblem, state::Tuple{Float64, Float64}) = (state == problem.goal);

# hill climbing maximises, so the value is minus the potential
value(problem::SlidingManipulatorsProblem, state::Tuple{Float64, Float64}) = -problem.potential(state);

#=

    PolygonNavigationProblem is the shortest path between two points of a plane with convex

    polygonal obstacles (exercise 3.9): the states are the start, the goal and the vertices of

    the obstacles, and an action goes straight to a state that is visible from the current one.

=#
struct PolygonNavigationProblem <: AbstractProblem
    initial::Tuple{Float64, Float64}
    goal::Tuple{Float64, Float64}
    obstacles::Vector{PolygonObstacle}
    points::Vector{Tuple{Float64, Float64}}

    function PolygonNavigationProblem(initial, goal, obstacles::AbstractVector)
        local g = (Float64(goal[1]), Float64(goal[2]));
        return new((Float64(initial[1]), Float64(initial[2])), g, obstacles,
                    vcat([g], [v for o in obstacles for v in o.coordinates]));
    end
end

actions(problem::PolygonNavigationProblem, state::Tuple{Float64, Float64}) =
    [q for q in problem.points if (q != state && polygon_visible(problem.obstacles, state, q))];

get_result(problem::PolygonNavigationProblem, state::Tuple{Float64, Float64}, action::Tuple{Float64, Float64}) = action;

goal_test(problem::PolygonNavigationProblem, state::Tuple{Float64, Float64}) = (state == problem.goal);

path_cost(problem::PolygonNavigationProblem, cost::Float64, state1::Tuple{Float64, Float64}, action, state2::Tuple{Float64, Float64}) =
    cost + distance(state1, state2);

heuristic(problem::PolygonNavigationProblem, node::Node) = distance(node.state, problem.goal);

#=

    PolygonNavigationAgentProgram is a problem-solving agent for the PolygonWorld (exercise 4.12).

    It knows the obstacles and the goal but not its own position, which it finds by matching the

    percept (the visible vertices, relative to itself) with the map; it then follows the shortest

    path to the goal, and at the goal returns the zero vector. When it finds itself where it did

    not plan to be (a motion error), it recovers by one of three schemes: "back" goes back to where

    the failed move started and resumes the old plan, "route" heads for the closest point of the

    old route and resumes from there, and "replan" plans a new route to the goal. The agent writes

    its commentary in 'log'.

=#
mutable struct PolygonNavigationAgentProgram <: AgentProgram
    obstacles::Vector{PolygonObstacle}
    goal::Tuple{Float64, Float64}
    recovery::String
    tolerance::Float64
    vertices::Vector{Tuple{Float64, Float64}}
    state::Union{Nothing, Tuple{Float64, Float64}}
    route::Vector{Tuple{Float64, Float64}}          # the points still to visit
    expected::Union{Nothing, Tuple{Float64, Float64}}   # where the last move should have taken the agent
    previous::Union{Nothing, Tuple{Float64, Float64}}   # where the last move started
    log::Vector{String}

    function PolygonNavigationAgentProgram(obstacles::AbstractVector, goal; recovery::String="replan", tolerance::Float64=1e-6)
        return new(obstacles, (Float64(goal[1]), Float64(goal[2])), recovery, tolerance,
                    [v for o in obstacles for v in o.coordinates], nothing, [], nothing, nothing, String[]);
    end
end

"""
    update_state(program::PolygonNavigationAgentProgram, percept::AbstractVector)

Localise: return the position p such that the vertices visible from p, relative to p, are
exactly the percept (each location is assumed to have a different view).
"""
function update_state(program::PolygonNavigationAgentProgram, percept::AbstractVector)
    if (isempty(percept))
        return program.state;
    end
    local seen = sort(percept);
    for v in program.vertices
        local p = (v[1] - seen[1][1], v[2] - seen[1][2]);
        local view = sort([(w[1] - p[1], w[2] - p[2]) for w in program.vertices
                            if (polygon_visible(program.obstacles, p, w))]);
        if (length(view) == length(seen) && all(distance(a, b) < program.tolerance for (a, b) in zip(view, seen)))
            return p;
        end
    end
    return program.state;
end

# the points after start on the shortest path from start to goal
function polygon_path(program::PolygonNavigationAgentProgram, start, goal)
    local node = astar_search(PolygonNavigationProblem(start, goal, program.obstacles));
    return (node === nothing) ? Tuple{Float64, Float64}[] : [n.state for n in path(node)][2:end];
end

polygon_at(program::PolygonNavigationAgentProgram, p, q) = (q !== nothing && distance(p, q) < program.tolerance);

# rebuild the route after a motion error, by the chosen scheme
function recover(program::PolygonNavigationAgentProgram, position)
    local old = vcat([program.expected], program.route);
    if (program.recovery == "back")
        program.route = vcat(polygon_path(program, position, program.previous), old);
    elseif (program.recovery == "route")
        local closest = argmin([distance(position, q) for q in old]);
        program.route = vcat(polygon_path(program, position, old[closest]), old[(closest + 1):end]);
    else
        program.route = polygon_path(program, position, program.goal);
    end
    push!(program.log, string("motion error: at ", position, " instead of ", program.expected, ", ", program.recovery));
    nothing;
end

function execute(program::PolygonNavigationAgentProgram, percept::AbstractVector)
    program.state = update_state(program, percept);
    local position = program.state;
    if (polygon_at(program, position, program.goal))
        push!(program.log, "at the goal");
        program.route, program.expected = Tuple{Float64, Float64}[], nothing;
        return (0.0, 0.0);
    end
    if (program.expected !== nothing && !polygon_at(program, position, program.expected))
        recover(program, position);
    end
    if (isempty(program.route))
        push!(program.log, string("localised at ", position, ", planning"));
        program.route = polygon_path(program, position, program.goal);
    end
    program.previous, program.expected = position, popfirst!(program.route);
    return (program.expected[1] - position[1], program.expected[2] - position[2]);
end

#=

    GraphProblemStochastic is a GraphProblem whose actions are nondeterministic: the graph maps

    each state and action to the array of the states the action can lead to, e.g., the erratic

    vacuum world of Fig. 4.9 (vacuum_world).

=#
struct GraphProblemStochastic <: AbstractProblem
    initial::String
    goal::Vector{String}
    graph::Graph
end

actions(problem::GraphProblemStochastic, state::String) = sort(collect(keys(get_linked_nodes(problem.graph, state))));

get_result(problem::GraphProblemStochastic, state::String, action::String) = get_linked_nodes(problem.graph, state, b=action);

goal_test(problem::GraphProblemStochastic, state::String) = (state in problem.goal);

# The erratic vacuum world (Fig. 4.9)
vacuum_world = Graph{String}(dict=Dict{String, Any}(
                        "State_1"=>Dict("Suck"=>["State_7", "State_5"], "Right"=>["State_2"]),
                        "State_2"=>Dict("Suck"=>["State_8", "State_4"], "Left"=>["State_1"]),
                        "State_3"=>Dict("Suck"=>["State_7"], "Right"=>["State_4"]),
                        "State_4"=>Dict("Suck"=>["State_4", "State_2"], "Left"=>["State_3"]),
                        "State_5"=>Dict("Suck"=>["State_5", "State_1"], "Right"=>["State_6"]),
                        "State_6"=>Dict("Suck"=>["State_8"], "Left"=>["State_5"]),
                        "State_7"=>Dict("Suck"=>["State_7", "State_3"], "Right"=>["State_8"]),
                        "State_8"=>Dict("Suck"=>["State_8", "State_6"], "Left"=>["State_7"])));

#=

    The following hill-climbing variants and the local beam search are described in section 4.1

    without pseudocode: they take the random number generator 'rng' to be reproducible.

=#

"""
    stochastic_hill_climbing(problem::T; rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}

Hill climbing that moves to a random uphill neighbor instead of the steepest one (section 4.1.1).
"""
function stochastic_hill_climbing(problem::T; rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}
    local current = Node{typeof(problem.initial)}(problem.initial);
    while (true)
        local uphill = [n for n in expand(current, problem) if (value(problem, n.state) > value(problem, current.state))];
        if (isempty(uphill))
            break;
        end
        current = rand(rng, uphill);
    end
    return current.state;
end

"""
    first_choice_hill_climbing(problem::T; tries::Int64=100, rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}

Hill climbing that generates random successors until one is better than the current state,
giving up after 'tries' successors (section 4.1.1).
"""
function first_choice_hill_climbing(problem::T; tries::Int64=100, rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}
    local current = Node{typeof(problem.initial)}(problem.initial);
    while (true)
        local neighbors = expand(current, problem);
        if (isempty(neighbors))
            break;
        end
        local better = nothing;
        for _ in 1:tries
            local candidate = rand(rng, neighbors);
            if (value(problem, candidate.state) > value(problem, current.state))
                better = candidate;
                break;
            end
        end
        if (better === nothing)
            break;
        end
        current = better;
    end
    return current.state;
end

"""
    random_restart_hill_climbing(problem::T, new_state::Function; restarts::Int64=10) where {T <: AbstractProblem}

Run hill_climbing() from 'restarts' initial states given by the 0-argument function 'new_state'
and return the best state found (section 4.1.1). It sets problem.initial, so 'problem' must be mutable.
"""
function random_restart_hill_climbing(problem::T, new_state::Function; restarts::Int64=10) where {T <: AbstractProblem}
    local best = nothing;
    for _ in 1:restarts
        problem.initial = new_state();
        local state = hill_climbing(problem);
        if (best === nothing || value(problem, state) > value(problem, best))
            best = state;
        end
    end
    return best;
end

"""
    local_beam_search(problem::T; k::Int64=4, new_state::Union{Nothing, Function}=nothing, iterations::Int64=1000) where {T <: AbstractProblem}

Keep 'k' states and at each step replace them with the 'k' best successors of all of them, stopping
when none improves on the best current state (section 4.1.3). The initial states are given by the
0-argument function 'new_state', or are the initial state of the problem.
"""
function local_beam_search(problem::T; k::Int64=4, new_state::Union{Nothing, Function}=nothing, iterations::Int64=1000) where {T <: AbstractProblem}
    local current = [Node{typeof(problem.initial)}((new_state === nothing) ? problem.initial : new_state()) for _ in 1:k];
    for _ in 1:iterations
        local neighbors = reduce(vcat, [expand(n, problem) for n in current]);
        if (isempty(neighbors))
            break;
        end
        local best = sort(neighbors, by=(n -> value(problem, n.state)), rev=true)[1:min(k, length(neighbors))];
        if (value(problem, first(best).state) <= maximum(value(problem, n.state) for n in current))
            break;
        end
        current = best;
    end
    return argmax(current, (n -> value(problem, n.state))).state;
end

"""
    simulated_annealing_full(problem::T; schedule::Function=exp_schedule(), rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}

Apply simulated_annealing() (Fig. 4.5) and return all the states it visits.
"""
function simulated_annealing_full(problem::T; schedule::Function=exp_schedule(), rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractProblem}
    local states = [];
    local current = Node{typeof(problem.initial)}(problem.initial);
    for t in 0:(typemax(Int64) - 1)
        push!(states, current.state);
        local temperature::Float64 = schedule(t);
        if (temperature == 0)
            return states;
        end
        local neighbors = expand(current, problem);
        if (isempty(neighbors))
            return states;
        end
        local next_node = rand(rng, neighbors);
        local delta_e = value(problem, next_node.state) - value(problem, current.state);
        if (delta_e > 0 || exp(delta_e / temperature) > rand(rng))
            current = next_node;
        end
    end
    return states;
end

#=

    The genetic algorithm (Fig. 4.8) on individuals that are arrays of genes from 'gene_pool'.

=#

"""
    init_population(pop_number::Int64, gene_pool::AbstractVector, state_length::Int64; rng::AbstractRNG=RandomDeviceInstance)

Return 'pop_number' random individuals of 'state_length' genes from 'gene_pool'.
"""
function init_population(pop_number::Int64, gene_pool::AbstractVector, state_length::Int64; rng::AbstractRNG=RandomDeviceInstance)
    return [[rand(rng, gene_pool) for _ in 1:state_length] for _ in 1:pop_number];
end

"""
    select_individuals(r::Int64, population::AbstractVector, fitness::Function; rng::AbstractRNG=RandomDeviceInstance)

Select 'r' individuals of the population, each with probability proportional to its fitness.
"""
function select_individuals(r::Int64, population::AbstractVector, fitness::Function; rng::AbstractRNG=RandomDeviceInstance)
    local totals = cumsum([Float64(fitness(x)) for x in population]);
    if (last(totals) <= 0)
        return [rand(rng, population) for _ in 1:r];
    end
    return [population[min(searchsortedfirst(totals, rand(rng) * last(totals)), length(population))] for _ in 1:r];
end

"""
    recombine(x::AbstractVector, y::AbstractVector; rng::AbstractRNG=RandomDeviceInstance)

Single-point crossover: a random-length prefix of 'x' followed by the rest of 'y'.
"""
function recombine(x::AbstractVector, y::AbstractVector; rng::AbstractRNG=RandomDeviceInstance)
    local c = rand(rng, 0:(length(x) - 1));
    return vcat(x[1:c], y[(c + 1):end]);
end

"""
    recombine_uniform(x::AbstractVector, y::AbstractVector; rng::AbstractRNG=RandomDeviceInstance)

Uniform crossover: half of the genes, at random positions, from 'x' and the others from 'y'.
"""
function recombine_uniform(x::AbstractVector, y::AbstractVector; rng::AbstractRNG=RandomDeviceInstance)
    local n = length(x);
    local result = copy(x);
    for (i, ix) in enumerate(randperm(rng, n))
        result[ix] = (i - 1 < n / 2) ? x[ix] : y[ix];
    end
    return result;
end

"""
    mutate(x::AbstractVector, gene_pool::AbstractVector, pmut::Float64; rng::AbstractRNG=RandomDeviceInstance)

With probability 'pmut', replace a random gene of 'x' with a random gene of 'gene_pool'.
"""
function mutate(x::AbstractVector, gene_pool::AbstractVector, pmut::Float64; rng::AbstractRNG=RandomDeviceInstance)
    if (rand(rng) >= pmut)
        return x;
    end
    local result = copy(x);
    result[rand(rng, 1:length(x))] = rand(rng, gene_pool);
    return result;
end

"""
    fitness_threshold(fitness::Function, f_thres, population::AbstractVector)

Return the fittest individual if its fitness reaches 'f_thres', otherwise 'nothing'.
"""
function fitness_threshold(fitness::Function, f_thres, population::AbstractVector)
    if (f_thres === nothing)
        return nothing;
    end
    local fittest = argmax(population, fitness);
    return (fitness(fittest) >= f_thres) ? fittest : nothing;
end

"""
    genetic_algorithm(population::AbstractVector{<:AbstractVector}, fitness::Function; gene_pool::AbstractVector=[0, 1], f_thres=nothing, ngen::Int64=1000, pmut::Float64=0.1, rng::AbstractRNG=RandomDeviceInstance)

Apply the genetic algorithm (Fig. 4.8) to a population of arrays of genes, stopping when an
individual reaches the fitness 'f_thres' or after 'ngen' generations, and return the fittest individual.
"""
function genetic_algorithm(population::AbstractVector{<:AbstractVector}, fitness::Function; gene_pool::AbstractVector=[0, 1],
                            f_thres=nothing, ngen::Int64=1000, pmut::Float64=0.1, rng::AbstractRNG=RandomDeviceInstance)
    for _ in 1:ngen
        population = [mutate(recombine(select_individuals(2, population, fitness, rng=rng)..., rng=rng), gene_pool, pmut, rng=rng)
                        for _ in 1:length(population)];
        local fittest = fitness_threshold(fitness, f_thres, population);
        if (!(fittest === nothing))
            return fittest;
        end
    end
    return argmax(population, fitness);
end

"""
    compare_graph_searchers()

Return the table of compare_searchers() on the Romania and Australia graph problems.
"""
function compare_graph_searchers()
    return compare_searchers([GraphProblem("A", "B", romania), GraphProblem("O", "N", romania),
                            GraphProblem("Q", "WA", australia)],
                            ["Searcher", "Romania(A, B)", "Romania(O, N)", "Australia"]);
end
