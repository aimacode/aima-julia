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

# A tour as a permutation, whose neighbors reverse a segment that keeps the first city (2-opt).
struct TwoOptTour <: AbstractProblem
    initial::Vector{Int64}
    tsp::TravelingSalesman
end

actions(p::TwoOptTour, s::Vector{Int64}) = [(i, j) for i in 2:length(s) for j in (i + 1):length(s)];
get_result(p::TwoOptTour, s::Vector{Int64}, a::Tuple) = vcat(s[1:(a[1] - 1)], reverse(s[a[1]:a[2]]), s[(a[2] + 1):end]);
path_cost(p::TwoOptTour, cost::Float64, s1::AbstractVector, a::Tuple, s2::AbstractVector) = cost + 1;
value(p::TwoOptTour, s::Vector{Int64}) = -aima.value(p.tsp, (s..., first(s)));

const answer_tsp_cities = [
    Dict(1=>(0.23796462709189137, 0.5442292252959519), 2=>(0.36995516654807925, 0.6039200385961945), 3=>(0.625720304108054, 0.06552885923981311),
        4=>(0.013167991554874137, 0.83746908209646), 5=>(0.25935401432800764, 0.23433096104669637), 6=>(0.9956448355104628, 0.47026350752244794),
        7=>(0.8364614512743888, 0.47635320869933495)),
    Dict(1=>(0.7953777363901549, 0.7710533444242457), 2=>(0.2936375589891831, 0.3999248364301772), 3=>(0.7572331227919857, 0.373923000357958),
        4=>(0.35061715748682687, 0.536956842403011), 5=>(0.07617061945251735, 0.2614725429393774), 6=>(0.9867893552508322, 0.2487353446641133),
        7=>(0.806722542500113, 0.005807666171849912)),
    Dict(1=>(0.05889783655064684, 0.20075055214988602), 2=>(0.44029332129081866, 0.5713271788858642), 3=>(0.41979170818884726, 0.6723452075327679),
        4=>(0.9906606717844875, 0.1260285590323753), 5=>(0.1624145537526681, 0.4821152789124664), 6=>(0.644515434616931, 0.7563054392595282),
        7=>(0.4996130806972451, 0.8830574894234556))];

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
    # the cities of the community answer, as aima-python draws them: the optimal tours, and the
    # tours of 2-opt hill climbing from the tour 1, 2, ..., 7, which are optimal (the genetic
    # algorithm of the answer draws its population with Python's generator, so it is not ported)
    local optima = Float64[];
    for cities in answer_tsp_cities
        local tsp = TravelingSalesman(cities, initial=(1,));
        local best = minimum(aima.value(tsp, (1, q..., 1)) for q in permutations_of(collect(2:7)));
        push!(optima, round(best, digits=4));
        local tour = hill_climbing(TwoOptTour(collect(1:7), tsp));
        @test sort(tour) == collect(1:7) && aima.value(tsp, (tour..., first(tour))) ≈ best;   # as in the community answer
    end
    @test optima == [2.7012, 2.6456, 2.7664];    # as in the community answer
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
    # every state has 56 neighbours, as in the community answer
    @test length(actions(p, p.initial)) == 56;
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

# the sensorless vacuum world counting the nodes it expands
mutable struct CountingBelief <: AbstractProblem
    initial::Tuple
    expanded::Int64
end

function actions(p::CountingBelief, b::Tuple)
    p.expanded = p.expanded + 1;
    return actions(SensorlessVacuum(b), b);
end
get_result(p::CountingBelief, b::Tuple, a::String) = get_result(SensorlessVacuum(b), b, a);
goal_test(p::CountingBelief, b::Tuple) = goal_test(SensorlessVacuum(b), b);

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
    # as in the community answer
    @test sort(collect(values(hstar))) == [0, 0, 1, 1, 2, 2, 3, 3];
    @test h(p, Node{Tuple}(p.initial)) == 3;
    local subsets = [Tuple(sort([physical[i] for i in 1:8 if ((mask >> (i - 1)) & 1 == 1)])) for mask in 1:255];
    @test count(h(p, Node{Tuple}(b)) == breadth_first_search(SensorlessVacuum(b)).path_cost for b in subsets) == 95;
    local expanded = Int64[];
    for heuristic in (h, ((q, n) -> 0.0))
        local counted = CountingBelief(p.initial, 0);
        astar_search(counted, h=heuristic);
        push!(expanded, counted.expanded);
    end
    @test expanded == [10, 10];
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
    # as in the community answer: only three belief states are reachable
    local left, right = Tuple("State_$i" for i in (1, 3, 5, 7)), Tuple("State_$i" for i in (2, 4, 6, 8));
    @test reachable_beliefs(p) == Set([p.initial, left, right]);
    @test get_result(p, p.initial, "Suck") == p.initial;
    @test get_result(p, left, "Suck") == left && get_result(p, right, "Suck") == right;
end

@testset "ch04_ex11" begin
    # 4-Beyond-Classical-Search/ex_11
    local p = SensorlessErratic(("State_1", "State_3", "State_5", "State_7"));
    @test breadth_first_search(p) === nothing;
    @test !any(goal_test(p, b) for b in reachable_beliefs(p));
    # two belief states, Suck leaves each unchanged, as in the community answer
    local left, right = p.initial, ("State_2", "State_4", "State_6", "State_8");
    @test reachable_beliefs(p) == Set([left, right]);
    @test get_result(p, left, "Suck") == left && get_result(p, right, "Suck") == right;
    @test get_result(p, left, "Right") == right && get_result(p, right, "Left") == left;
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

# the complete online agent of the community answer: depth-limited walks of growing limit from
# the start, goal-testing the observed successors and walking back on failure; return the squares
# it visits
function visited_by_deepening(p::InfiniteGrid, start::String)
    local visited = [start];
    local dls;
    dls = function(s, limit, path)
        for a in actions(p, s)
            if (goal_test(p, get_result(p, s, a)))
                push!(visited, get_result(p, s, a));
                return true;
            end
        end
        limit == 0 && return false;
        for a in actions(p, s)
            local t = get_result(p, s, a);
            if (!(t in path))
                push!(visited, t);
                dls(t, limit - 1, union(path, Set([t]))) && return true;
                push!(visited, s);
            end
        end
        return false;
    end
    for limit in 0:20
        (goal_test(p, start) || dls(start, limit, Set([start]))) && return visited;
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
    # online DFS only walks along the positive x axis, as in the community answer
    local seen, state, agent = Set{String}(), "0,0", OnlineDFSAgentProgram(InfiniteGrid("0,0", "1,-1"));
    for _ in 1:50
        push!(seen, state);
        state = get_result(p, state, execute(agent, state));
    end
    @test seen == Set("$x,0" for x in 0:49);
    # the complete agent of the answer, trying right, up, left, down and goal-testing the observed
    # successors, visits (0, 0), (1, 0), (1, -1), as in the community answer
    @test visited_by_deepening(InfiniteGrid("0,0", "1,-1"), "0,0") == ["0,0", "1,0", "1,-1"];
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
    # [Suck, L: Right, if State = 5 then L else Suck], as in the community answer
    @test policy[start] == "Suck" && policy["A01"] == "Right" && policy["B01"] == "Suck";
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

# The scene of the figure of the exercise, in the units of its drawing.
const figure_polygons = [
    [(1255.16, 585.992), (1073.1, 1214.09), (909.242, 585.992)],
    [(1592.2, 792.758), (1716.1, 221.57), (1979.44, 470.551)],
    [(1878.71, 672.465), (1878.71, 1491.73), (2402.12, 1491.73), (2402.12, 672.465)],
    [(281.148, 26.1602), (281.148, 422.141), (1532.79, 422.141), (1532.79, 26.1602)],
    [(221.973, 717.98), (656.637, 617.848), (893.313, 1136.71), (602.016, 1537.24), (146.875, 1127.61)],
    [(2677.48, 444.898), (2679.76, 133.121), (2424.87, 5.67969), (2179.1, 151.328), (2179.1, 442.621), (2461.29, 633.781)],
    [(2661.84, 1505.6), (2807.69, 1350.64), (2734.77, 584.961), (2470.41, 1387.1)],
    [(1590.6, 1537.33), (1809.38, 1309.44), (1280.67, 999.52), (1280.67, 1500.86)]];
const figure_start, figure_goal = (165.02, 204.059), (2880.02, 1479.07);

@testset "ch04_ex15_figure" begin
    # 4-Beyond-Classical-Search/ex_15
    local world = PolygonWorld(figure_polygons, figure_goal, width=3000, height=1600);
    local problem = PolygonNavigationProblem(figure_start, figure_goal, aima.polygon_obstacles(world));
    local state, route = figure_start, [figure_start];
    while (state != figure_goal)
        local best = argmin(q -> aima.utils.distance(q, figure_goal), actions(problem, state));
        @test aima.utils.distance(best, figure_goal) < aima.utils.distance(state, figure_goal);   # never stuck here
        state = best;
        push!(route, state);
    end
    # as in the community answer: pentagon left and top vertices, quadrilateral top-left corner,
    # top of the thin quadrilateral, G; about 3816 against 3344
    @test route == [figure_start, (146.875, 1127.61), (602.016, 1537.24), (1590.6, 1537.33), (2661.84, 1505.6), figure_goal];
    local len = sum(aima.utils.distance(a, b) for (a, b) in zip(route, route[2:end]));
    local shortest = astar_search(problem).path_cost;
    @test round(len) == 3816 && round(shortest) == 3344;
    @test round(len / shortest - 1, digits=2) == 0.14;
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
    # going back to where the error happened costs more than replanning from where one is, and
    # than following the rest of the old route; the distances per episode of the community answer
    # (11.63, 7.29 and 6.61) come from the motion errors drawn by Python's generator, so only
    # their order is checked here
    @test totals["replan"] < totals["back"] && totals["route"] < totals["back"];
end

@testset "ch04_ex13" begin
    # 4-Beyond-Classical-Search/ex_13
    local squares = [(x, y) for x in 1:3 for y in 1:3];
    local edges = [(a, b) for a in squares for b in squares if (a < b && abs(a[1] - b[1]) + abs(a[2] - b[2]) == 1)];
    @test length(edges) == 12;                                  # as in the community answer
    @test 2^length(edges) == 4096;                              # as in the community answer
    @test length(squares) * 2^length(edges) == 36864;           # as in the community answer
    @test length(squares) * 3^length(edges) == 4782969;         # as in the community answer
    # the moves out of (1, 1) that may be blocked by an internal wall
    local open_moves = [d for (_, d) in directions4 if ((1 + d[1], 1 + d[2]) in squares)];
    @test length(open_moves) == 2 && 2^length(open_moves) == 4; # as in the community answer
end

@testset "ch04_ex14" begin
    # 4-Beyond-Classical-Search/ex_14
    # as in the community answer: the depth-first contingency plan from (3, 3) to (1, 1) in the
    # 3 x 3 maze with unknown internal walls, trying Left, Down, Right, Up, over all 2^12 wall
    # configurations
    local cells = [(x, y) for x in 1:3 for y in 1:3];
    local edges = vcat([(c, (c[1] + 1, c[2])) for c in cells if (c[1] < 3)], [(c, (c[1], c[2] + 1)) for c in cells if (c[2] < 3)]);
    local moves = [(-1, 0), (0, -1), (1, 0), (0, 1)];
    function run_maze(walls)
        # the percept is the vector of the legal moves (vectors, not tuples of varying length, so
        # that the sets below do not compile a method for each length)
        legal(c) = [m for m in moves if ((c[1] + m[1], c[2] + m[2]) in cells && !(Set([c, (c[1] + m[1], c[2] + m[2])]) in walls))];
        local c, visited, route, percepts, n_moves = (3, 3), Set([(3, 3)]), [(3, 3)], [legal((3, 3))], 0;
        while (c != (1, 1))
            local new = [(c[1] + m[1], c[2] + m[2]) for m in legal(c) if !((c[1] + m[1], c[2] + m[2]) in visited)];
            if (!isempty(new))
                c = new[1];
                push!(visited, c);
                push!(route, c);
            else
                pop!(route);
                isempty(route) && break;
                c = route[end];
            end
            n_moves = n_moves + 1;
            push!(percepts, legal(c));
        end
        return percepts, n_moves;
    end
    local runs = [run_maze(Set(Set(e) for (e, wall) in zip(edges, bits) if wall)) for bits in Iterators.product(fill((false, true), 12)...)];
    local leaves = Set(first(r) for r in runs);
    local nodes = Set(q[1:i] for q in leaves for i in 0:length(q));
    @test length(Set(q[1] for q in leaves)) == 4;
    @test length(leaves) == 706 && length(nodes) == 2989;
    @test maximum(last(r) for r in runs) == 14;
end
