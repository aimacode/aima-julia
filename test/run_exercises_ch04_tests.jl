using Test;

using Random;

using aima;

import aima: actions, get_result, goal_test, path_cost, value;

import aima.utils: AbstractProblem;

# Exercises of chapter 4 (Beyond Classical Search) of the 3rd edition.

Random.seed!(4);

@testset "ch04_ex1" begin
    # 4-Beyond-Classical-Search/ex_1
    # distinct values, with a local maximum 9 in (2, 1) and the global maximum 20 in (3, 3)
    local grid = [[1, 2, 3], [9, 4, 5], [8, 7, 20]];
    for start in [(1, 1), (1, 3), (2, 2), (3, 1)]
        local p = PeakFindingProblem(start, grid);
        @test local_beam_search(p, k=1) == hill_climbing(p);
    end
    @test hill_climbing(PeakFindingProblem((1, 1), grid)) == (2, 1);
    # at temperature 0 simulated annealing stops at once, and at a temperature near 0 it never goes downhill
    local p = PeakFindingProblem((1, 1), grid, directions=directions8);
    @test simulated_annealing(p, schedule=(t -> 0), rng=MersenneTwister(1)).state == (1, 1);
    local states = simulated_annealing_full(p, schedule=(t -> (t < 50) ? 1e-9 : 0), rng=MersenneTwister(1));
    @test issorted([value(p, s) for s in states]);
end

# A tour of the cities as a permutation, improved by swapping two cities.
struct TourProblem <: AbstractProblem
    initial::Vector{Int64}
    tsp::TravelingSalesman
end

actions(p::TourProblem, s::Vector{Int64}) = [(i, j) for i in 1:length(s) for j in (i + 1):length(s)];
function get_result(p::TourProblem, s::Vector{Int64}, a::Tuple)
    local t = copy(s);
    t[a[1]], t[a[2]] = t[a[2]], t[a[1]];
    return t;
end
path_cost(p::TourProblem, cost::Float64, s1::AbstractVector, a::Tuple, s2::AbstractVector) = cost + 1;
value(p::TourProblem, s::Vector{Int64}) = -aima.value(p.tsp, (s..., first(s)));

permutations_of(v::Vector) = length(v) <= 1 ? [v] : [vcat([x], q) for (i, x) in enumerate(v) for q in permutations_of(deleteat!(copy(v), i))];

@testset "ch04_ex3" begin
    # 4-Beyond-Classical-Search/ex_3
    local rng = MersenneTwister(3);
    for _ in 1:3
        local cities = Dict(i => (rand(rng, 0:100), rand(rng, 0:100)) for i in 1:7);
        local tsp = TravelingSalesman(cities, initial=(1,));
        local best = minimum(aima.value(tsp, (1, q..., 1)) for q in permutations_of(collect(2:7)));
        local p = TourProblem(shuffle(rng, collect(1:7)), tsp);
        local tour = hill_climbing(p);
        @test sort(tour) == collect(1:7);
        @test -value(p, tour) >= best - 1e-9;
        # no swap improves the tour where hill climbing stops
        @test all(value(p, get_result(p, tour, a)) <= value(p, tour) for a in actions(p, tour));
        @test astar_search(tsp).path_cost ≈ best;
    end
end

# The 8 queens with one queen in each column, moved within its column.
mutable struct CompleteQueens <: AbstractProblem
    initial::Vector{Int64}
end

actions(p::CompleteQueens, s::Vector{Int64}) = [(c, r) for c in 1:length(s) for r in 1:length(s) if (s[c] != r)];
function get_result(p::CompleteQueens, s::Vector{Int64}, a::Tuple)
    local t = copy(s);
    t[a[1]] = a[2];
    return t;
end
path_cost(p::CompleteQueens, cost::Float64, s1::AbstractVector, a::Tuple, s2::AbstractVector) = cost + 1;
attacking_pairs(s) = count(s[i] == s[j] || abs(s[i] - s[j]) == j - i for i in 1:length(s) for j in (i + 1):length(s));
value(p::CompleteQueens, s::Vector{Int64}) = -attacking_pairs(s);

@testset "ch04_ex4" begin
    # 4-Beyond-Classical-Search/ex_4
    local rng = MersenneTwister(4);
    for _ in 1:5
        local p = CompleteQueens(rand(rng, 1:8, 8));
        local s = hill_climbing(p);
        @test !any(value(p, get_result(p, s, a)) > value(p, s) for a in actions(p, s));
    end
    local p = CompleteQueens(rand(rng, 1:8, 8));
    local s = random_restart_hill_climbing(p, (() -> rand(rng, 1:8, 8)), restarts=200);
    @test attacking_pairs(s) == 0;
end

# Execute a conditional plan of the erratic vacuum world against every outcome of each action.
function plan_reaches_goal(problem, state, plan)
    goal_test(problem, state) && return true;
    (plan === nothing || length(plan) != 2) && return false;
    return all(plan_reaches_goal(problem, r, plan[2][r]) for r in get_result(problem, state, plan[1]));
end

# AND-OR search keeping a table of the states already solved, and of the states that failed
# without meeting a state on their path (the only failures that do not depend on the path).
function cached_and_or_search(problem)
    local solved = Dict{Any, Any}();
    local failed = Set{Any}();
    local or_search, and_search;
    or_search = function(state, path)
        goal_test(problem, state) && return [], true;
        haskey(solved, state) && return solved[state], true;
        state in failed && return nothing, true;
        state in path && return nothing, false;
        local acyclic = true;
        for action in actions(problem, state)
            local plan, ok = and_search(get_result(problem, state, action), vcat(path, [state]));
            if (!(plan === nothing))
                solved[state] = [action, plan];
                return solved[state], true;
            end
            acyclic = acyclic && ok;
        end
        acyclic && push!(failed, state);
        return nothing, acyclic;
    end
    and_search = function(states, path)
        local plan = Dict{Any, Any}();
        for s in states
            local p, ok = or_search(s, path);
            p === nothing && return nothing, ok;
            plan[s] = p;
        end
        return plan, true;
    end
    return first(or_search(problem.initial, [])), solved;
end

@testset "ch04_ex5" begin
    # 4-Beyond-Classical-Search/ex_5
    for i in 1:8
        local problem = GraphProblemStochastic("State_$i", ["State_7", "State_8"], aima.vacuum_world);
        local plan, solved = cached_and_or_search(problem);
        @test plan_reaches_goal(problem, problem.initial, plan);
        @test plan_reaches_goal(problem, problem.initial, and_or_graph_search(problem));
    end
end

# The sensorless vacuum world: a belief state is the sorted tuple of the physical states
# (location, dirt in A, dirt in B) it contains.
function vacuum_model(s::NTuple{3, Int64}, a::String)
    a == "Left" && return (1, s[2], s[3]);
    a == "Right" && return (2, s[2], s[3]);
    return (s[1] == 1) ? (1, 0, s[3]) : (2, s[2], 0);
end

struct SensorlessVacuum <: AbstractProblem
    initial::Tuple
end

actions(p::SensorlessVacuum, b::Tuple) = ["Left", "Right", "Suck"];
get_result(p::SensorlessVacuum, b::Tuple, a::String) = Tuple(sort(unique([vacuum_model(s, a) for s in b])));
goal_test(p::SensorlessVacuum, b::Tuple) = all(s[2] == 0 && s[3] == 0 for s in b);

@testset "ch04_ex7" begin
    # 4-Beyond-Classical-Search/ex_7
    local physical = [(l, a, b) for l in 1:2 for a in 0:1 for b in 0:1];
    # the cost of each physical state, from the belief state that contains only it
    local hstar = Dict(s => breadth_first_search(SensorlessVacuum((s,))).path_cost for s in physical);
    local h = ((p, n) -> maximum(hstar[s] for s in n.state));
    local p = SensorlessVacuum(Tuple(physical));
    local bfs = breadth_first_search(p);
    @test bfs.path_cost == 4;
    @test h(p, Node{Tuple}(p.initial)) <= bfs.path_cost;
    @test all(h(p, n) <= bfs.path_cost - n.path_cost for n in path(bfs));
    @test astar_search(p, h=h).path_cost == bfs.path_cost;
end

# The sensorless erratic vacuum world (Fig. 4.9): an action not available in a state leaves it unchanged.
struct SensorlessErratic <: AbstractProblem
    initial::Tuple
end

actions(p::SensorlessErratic, b::Tuple) = ["Left", "Right", "Suck"];
get_result(p::SensorlessErratic, b::Tuple, a::String) =
    Tuple(sort(unique(reduce(vcat, [get(aima.vacuum_world.dict[s], a, [s]) for s in b]))));
goal_test(p::SensorlessErratic, b::Tuple) = all(s in ("State_7", "State_8") for s in b);

function reachable_beliefs(p)
    local seen = Set{Any}([p.initial]);
    local queue = Any[p.initial];
    while (!isempty(queue))
        local b = popfirst!(queue);
        for a in actions(p, b)
            local c = get_result(p, b, a);
            if (!(c in seen))
                push!(seen, c);
                push!(queue, c);
            end
        end
    end
    return seen;
end

@testset "ch04_ex10" begin
    # 4-Beyond-Classical-Search/ex_10
    local p = SensorlessErratic(Tuple("State_$i" for i in 1:8));
    @test breadth_first_search(p) === nothing;
    @test !any(goal_test(p, b) for b in reachable_beliefs(p));
end

@testset "ch04_ex11" begin
    # 4-Beyond-Classical-Search/ex_11
    local p = SensorlessErratic(("State_1", "State_3", "State_5", "State_7"));
    @test breadth_first_search(p) === nothing;
    @test !any(goal_test(p, b) for b in reachable_beliefs(p));
end

# The unbounded grid, the state being the string "x,y"
struct InfiniteGrid <: AbstractProblem
    initial::String
    goal::String
end

const grid_moves = ["Right"=>(1, 0), "Up"=>(0, 1), "Left"=>(-1, 0), "Down"=>(0, -1)];
actions(p::InfiniteGrid, s::String) = [first(m) for m in grid_moves];
function get_result(p::InfiniteGrid, s::String, a::String)
    local x, y = parse.(Int64, split(s, ","));
    local d = last(grid_moves[findfirst(m -> first(m) == a, grid_moves)]);
    return string(x + d[1], ",", y + d[2]);
end
goal_test(p::InfiniteGrid, s::String) = (s == p.goal);

# Online iterative deepening: depth-first explorations of increasing depth, each one walking back
# along the moves it made, so the agent always starts again from the initial square.
function online_iterative_deepening(p::InfiniteGrid; max_depth::Int64=10)
    local opposite = Dict("Right"=>"Left", "Left"=>"Right", "Up"=>"Down", "Down"=>"Up");
    local steps = 0;
    local explore;
    explore = function(s, depth)
        goal_test(p, s) && return true;
        depth == 0 && return false;
        for a in actions(p, s)
            local t = get_result(p, s, a);
            steps = steps + 1;
            explore(t, depth - 1) && return true;
            # walk back
            steps = steps + 1;
            @assert get_result(p, t, opposite[a]) == s;
        end
        return false;
    end
    for depth in 0:max_depth
        explore(p.initial, depth) && return steps;
    end
    return nothing;
end

@testset "ch04_ex16" begin
    # 4-Beyond-Classical-Search/ex_16
    local p = InfiniteGrid("0,0", "1,-1");
    local program = OnlineDFSAgentProgram(p);
    local s = p.initial;
    for _ in 1:100
        local a = execute(program, s);
        a === nothing && break;
        s = get_result(p, s, a);
    end
    # online DFS goes right for ever
    @test s == "100,0";
    local steps = online_iterative_deepening(p);
    @test !(steps === nothing) && steps <= 2 * (4 + 4 * 4);
end

# The vacuum world in which a move may fail and leave the agent in place: the state is the string
# of the location and of the dirt in A and in B, e.g., "A10".
function slippery_vacuum_world()
    local dict = Dict{String, Any}();
    for loc in ("A", "B"), da in (1, 0), db in (1, 0)
        local s = string(loc, da, db);
        local sucked = string(loc, (loc == "A") ? 0 : da, (loc == "B") ? 0 : db);
        dict[s] = Dict("Suck"=>[sucked],
                        "Left"=>(loc == "B") ? [string("A", da, db), s] : [s],
                        "Right"=>(loc == "A") ? [string("B", da, db), s] : [s]);
    end
    return Graph{String}(dict=dict);
end

# A cyclic plan {state => action}: from every state it covers, each outcome is covered again or is
# a goal, and some outcome brings the agent strictly closer to a goal.
function strong_cyclic_plan(graph, goals)
    local alive = Set(keys(graph.dict));
    while (true)
        local dist = Dict(g=>0 for g in goals if (g in alive));
        local frontier = [g for g in goals if (g in alive)];
        local policy = Dict{String, String}();
        while (!isempty(frontier))
            local target = popfirst!(frontier);
            for s in setdiff(alive, keys(dist)), (a, outs) in sort(collect(graph.dict[s]))
                if (!haskey(dist, s) && target in outs && issubset(outs, alive))
                    dist[s], policy[s] = dist[target] + 1, a;
                    push!(frontier, s);
                end
            end
        end
        (Set(keys(dist)) == alive) && return policy;
        alive = Set(keys(dist));
    end
end

@testset "ch04_ex6" begin
    # 4-Beyond-Classical-Search/ex_6
    local graph = slippery_vacuum_world();
    local goals = ["A00", "B00"];
    local start = "A11";
    # no acyclic plan exists: a failed move could repeat forever
    @test and_or_graph_search(GraphProblemStochastic(start, goals, graph)) === nothing;
    local policy = strong_cyclic_plan(graph, goals);
    @test haskey(policy, start);
    local rng = MersenneTwister(6);
    for _ in 1:50
        local state, steps = start, 0;
        while (!(state in goals) && steps < 1000)
            state = rand(rng, graph.dict[state][policy[state]]);
            steps = steps + 1;
        end
        @test state in goals;
    end
    # every state the plan can reach is covered by the plan or is a goal
    local seen, frontier = Set([start]), [start];
    while (!isempty(frontier))
        local s = pop!(frontier);
        (s in goals) && continue;
        for t in graph.dict[s][policy[s]]
            @test haskey(policy, t) || t in goals;
            if (!(t in seen))
                push!(seen, t);
                push!(frontier, t);
            end
        end
    end
end

# An 11 x 11 grid with a U-shaped (nonconvex) obstacle opening away from the goal.
const u_wall = union(Set((4, y) for y in 2:8), Set((x, 2) for x in 1:4), Set((x, 8) for x in 1:4));
const grid_goal, grid_start = (9, 5), (2, 5);
const grid_directions = ["R"=>(1, 0), "L"=>(-1, 0), "U"=>(0, 1), "D"=>(0, -1)];

free_cell(c) = (0 <= c[1] < 11) && (0 <= c[2] < 11) && !(c in u_wall);

grid_neighbors(c) = Dict(d=>(c[1] + dx, c[2] + dy) for (d, (dx, dy)) in grid_directions if free_cell((c[1] + dx, c[2] + dy)));

struct GridLocalProblem <: AbstractProblem
    initial::Tuple{Int64, Int64}
end

actions(p::GridLocalProblem, s::Tuple{Int64, Int64}) = sort(collect(keys(grid_neighbors(s))));
get_result(p::GridLocalProblem, s::Tuple{Int64, Int64}, a::String) = grid_neighbors(s)[a];
path_cost(p::GridLocalProblem, c::Float64, s1::Tuple, a::String, s2::Tuple) = c + 1;
value(p::GridLocalProblem, s::Tuple{Int64, Int64}) = -sqrt((s[1] - grid_goal[1])^2 + (s[2] - grid_goal[2])^2);

cell_name(c) = string(c[1], ",", c[2]);

@testset "ch04_ex15" begin
    # 4-Beyond-Classical-Search/ex_15
    # hill climbing stops at the bottom of the U
    @test hill_climbing(GridLocalProblem(grid_start)) != grid_goal;
    # LRTA* with the Manhattan distance escapes from it
    local cells = [(x, y) for x in 0:10 for y in 0:10 if free_cell((x, y))];
    local graph = Graph{String}(dict=Dict{String, Any}(cell_name(c)=>Dict(d=>cell_name(n) for (d, n) in grid_neighbors(c)) for c in cells));
    local least_costs = Dict(cell_name(c)=>abs(c[1] - grid_goal[1]) + abs(c[2] - grid_goal[2]) for c in cells);
    local agent = LRTAStarAgentProgram(OnlineSearchProblem(cell_name(grid_start), cell_name(grid_goal), graph, least_costs));
    local state, steps = cell_name(grid_start), 0;
    local action = execute(agent, state);
    while (action !== nothing && steps < 500)
        state = graph.dict[state][action];
        action = execute(agent, state);
        steps = steps + 1;
    end
    @test state == cell_name(grid_goal);
end

# the world of exercise 3.9, with the goal in the top right corner
const polygon_world_obstacles = [[(2, 1), (4, 1), (4, 4), (2, 4)], [(5, 2), (7, 3), (6, 6)], [(1, 5), (3, 5), (3, 7), (1, 7)]];

const polygon_world_goal = (8.0, 7.0);

# run the agent until it has reached the goal 'episodes' times; return the world, the agent, its
# program and, per episode, the start and the distance travelled
function navigate(error::Float64, recovery::String, seed::Int64; episodes::Int64=20, max_steps::Int64=1000)
    local world = PolygonWorld(polygon_world_obstacles, polygon_world_goal, error=error, rng=MersenneTwister(seed));
    local program = PolygonNavigationAgentProgram(aima.polygon_obstacles(world), polygon_world_goal, recovery=recovery);
    local agent = Agent(program);
    add_object(world, agent);
    local runs, start, travelled = [], agent.location, 0.0;
    for _ in 1:max_steps
        world.goals_reached == episodes && break;
        local goals = world.goals_reached;
        aima.step(world);
        if (world.goals_reached > goals)
            push!(runs, (start, world.distance - travelled));
            start, travelled = agent.location, world.distance;
        end
    end
    return world, agent, program, runs;
end

@testset "ch04_ex12" begin
    # 4-Beyond-Classical-Search/ex_12
    local world, agent, program, runs = navigate(0.0, "replan", 12);
    @test world.goals_reached == 20 && length(runs) == 20;
    @test isapprox(agent.performance, 1000 * 20 - world.distance);
    for (start, travelled) in runs   # each run is a shortest path from where the agent landed
        local best = astar_search(PolygonNavigationProblem(start, polygon_world_goal, aima.polygon_obstacles(world))).path_cost;
        @test isapprox(travelled, best, atol=1e-6) && travelled >= aima.utils.distance(start, polygon_world_goal) - 1e-9;
    end
    # with motion errors every recovery scheme still reaches the goal every time
    local totals = Dict{String, Float64}();
    for recovery in ("back", "route", "replan")
        local runs_with_two_errors = 0;
        totals[recovery] = 0.0;
        for seed in 0:9
            local world, agent, program, runs = navigate(0.3, recovery, seed);
            @test world.goals_reached == 20;
            @test isapprox(agent.performance, 1000 * 20 - world.distance);
            totals[recovery] = totals[recovery] + world.distance;
            local episodes = split(join(program.log, " "), "at the goal");
            runs_with_two_errors = runs_with_two_errors + count(e -> length(findall("motion error", e)) >= 2, episodes);
        end
        @test runs_with_two_errors > 0;   # the agent overcomes two motion errors in a run
    end
    # going back to where the error happened costs more than replanning from where one is
    @test totals["replan"] < totals["back"];
end
