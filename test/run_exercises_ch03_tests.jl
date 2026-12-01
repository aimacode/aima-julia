using Test;

using Random;

using aima;

import aima: actions, get_result, goal_test, path_cost, heuristic;

import aima.utils: AbstractProblem, MemoizedFunction;

# Exercises of chapter 3 (Solving Problems by Searching) of the 3rd edition.

Random.seed!(3);

# A weighted directed graph on integer states, with an optional heuristic table, that counts
# the nodes it expands (the calls of actions()).
mutable struct WeightedDigraph <: AbstractProblem
    initial::Int64
    goal::Int64
    edges::Dict{Int64, Vector{Tuple{Int64, Float64}}}
    h::Dict{Int64, Float64}
    expanded::Vector{Int64}
end

WeightedDigraph(initial, goal, edges; h=Dict{Int64, Float64}()) =
    WeightedDigraph(initial, goal, Dict{Int64, Vector{Tuple{Int64, Float64}}}(edges), Dict{Int64, Float64}(h), Int64[]);

function actions(p::WeightedDigraph, s::Int64)
    push!(p.expanded, s);
    return [t for (t, c) in get(p.edges, s, Tuple{Int64, Float64}[])];
end
get_result(p::WeightedDigraph, s::Int64, a::Int64) = a;
goal_test(p::WeightedDigraph, s::Int64) = (s == p.goal);
path_cost(p::WeightedDigraph, cost::Float64, s1::Int64, a::Int64, s2::Int64) =
    cost + first(c for (t, c) in p.edges[s1] if (t == s2));
heuristic(p::WeightedDigraph, n::Node) = get(p.h, n.state, 0.0);

# Wraps an 8-puzzle and counts the nodes it expands.
mutable struct CountingPuzzle <: AbstractProblem
    puzzle::EightPuzzle
    initial::NTuple{9, Int64}
    expanded::Int64
end

CountingPuzzle(initial::NTuple{9, Int64}) = CountingPuzzle(EightPuzzle(initial), initial, 0);

function actions(p::CountingPuzzle, s::NTuple{9, Int64})
    p.expanded = p.expanded + 1;
    return actions(p.puzzle, s);
end
get_result(p::CountingPuzzle, s::NTuple{9, Int64}, a::String) = get_result(p.puzzle, s, a);
goal_test(p::CountingPuzzle, s::NTuple{9, Int64}) = goal_test(p.puzzle, s);

const puzzle_goal = (1, 2, 3, 4, 5, 6, 7, 8, 0);

# h2 of section 3.6: the sum of the Manhattan distances of the tiles from their goal squares
function manhattan(state::Tuple)
    local d = 0;
    for (i, t) in enumerate(state)
        if (t != 0)
            local j = findfirst(==(t), puzzle_goal);
            d = d + abs(div(i - 1, 3) - div(j - 1, 3)) + abs(rem(i - 1, 3) - rem(j - 1, 3));
        end
    end
    return Float64(d);
end
manhattan(p, n::Node) = manhattan(n.state);

misplaced(state::Tuple) = Float64(count(i -> state[i] != 0 && state[i] != puzzle_goal[i], 1:9));
misplaced(p, n::Node) = misplaced(n.state);

# Gaschnig's heuristic: the moves needed when any tile can be swapped with the blank
function gaschnig(state::Tuple)
    local s = collect(state);
    local moves = 0;
    while (s != collect(puzzle_goal))
        local blank = findfirst(==(0), s);
        if (puzzle_goal[blank] != 0)
            # move into the blank the tile that belongs there
            local tile = findfirst(==(puzzle_goal[blank]), s);
            s[blank], s[tile] = s[tile], 0;
        else
            # the blank is home: swap it with any misplaced tile
            local tile = findfirst(i -> s[i] != 0 && s[i] != puzzle_goal[i], 1:9);
            s[blank], s[tile] = s[tile], 0;
        end
        moves = moves + 1;
    end
    return Float64(moves);
end
gaschnig(p, n::Node) = gaschnig(n.state);

# The distance to the goal of every 8-puzzle state reachable from it, by breadth-first search
# backward from the goal (the moves are reversible).
function puzzle_distances()
    local p = EightPuzzle(puzzle_goal);
    local dist = Dict{NTuple{9, Int64}, Int64}(puzzle_goal => 0);
    local queue = [puzzle_goal];
    local i = 1;
    while (i <= length(queue))
        local s = queue[i];
        i = i + 1;
        for a in actions(p, s)
            local t = get_result(p, s, a);
            if (!haskey(dist, t))
                dist[t] = dist[s] + 1;
                push!(queue, t);
            end
        end
    end
    return dist;
end

const distances = puzzle_distances();

# Random solvable 8-puzzle states, made by random moves from the goal.
function random_puzzle(rng::AbstractRNG, moves::Int64)
    local p = EightPuzzle(puzzle_goal);
    local s = puzzle_goal;
    for _ in 1:moves
        s = get_result(p, s, rand(rng, actions(p, s)));
    end
    return s;
end

# Check that each step of the path of 'node' is the result of one of the actions of 'problem'.
legal_path(problem, node::Node) = all(any(get_result(problem, n.parent.state, a) == n.state for a in actions(problem, n.parent.state))
                                    for n in path(node)[2:end]);

# The sequence-rewriting puzzle: AC = E, AB = BC, BB = E and Ex = x.
struct Rewriting <: AbstractProblem
    initial::String
    goal::String
end

function actions(p::Rewriting, s::String)
    local result = Tuple{Int64, String, String}[];
    for i in 1:length(s)
        for (lhs, rhs) in (("AC", "E"), ("AB", "BC"), ("BB", "E"))
            if (i + 1 <= length(s) && s[i:(i + 1)] == lhs)
                push!(result, (i, lhs, rhs));
            end
        end
        if (s[i] == 'E' && i < length(s))
            push!(result, (i, s[i:(i + 1)], string(s[i + 1])));
        end
    end
    return result;
end
get_result(p::Rewriting, s::String, a::Tuple) = s[1:(a[1] - 1)] * a[3] * s[(a[1] + length(a[2])):end];
goal_test(p::Rewriting, s::String) = (s == p.goal);
path_cost(p::Rewriting, cost::Float64, s1::String, a::Tuple, s2::String) = cost + 1;

@testset "ch03_ex2" begin
    # 3-Solving-Problems-By-Searching/ex_2
    # the rewriting rules never lengthen a sequence, so the space is finite: from ABABAECCEC
    # breadth-first search exhausts it without producing E (the shortest sequence reached is CC)
    @test breadth_first_search(Rewriting("ABABAECCEC", "E")) === nothing;
    @test !(breadth_first_search(Rewriting("ABABAECCEC", "CC")) === nothing);
    # ABBC becomes AEC, AC and then E
    local p = Rewriting("ABBC", "E");
    local node = breadth_first_search(p);
    @test [n.state for n in path(node)] == ["ABBC", "AEC", "AC", "E"];
    @test legal_path(p, node);
    # already at the goal, or with no rule to apply
    @test breadth_first_search(Rewriting("E", "E")).state == "E";
    @test breadth_first_search(Rewriting("C", "E")) === nothing;
end

# A maze on the grid, formulated by unit moves (GridProblem) or by moves straight ahead that
# stop only where the agent can turn: at a junction, at a wall ahead, or at the goal.
struct TurningMaze <: AbstractProblem
    grid::GridProblem
    initial::Tuple{Int64, Int64}
    goal::Tuple{Int64, Int64}
end

open_neighbors(g::GridProblem, c) = count(d -> passable(g, c .+ d), [d for (_, d) in directions4]);

function actions(p::TurningMaze, s::Tuple{Int64, Int64})
    return [a for (a, d) in directions4 if passable(p.grid, s .+ d)];
end

function get_result(p::TurningMaze, s::Tuple{Int64, Int64}, a::String)
    local d = last(directions4[findfirst(x -> first(x) == a, directions4)]);
    local c = s .+ d;
    while (c != p.goal && open_neighbors(p.grid, c) <= 2 && passable(p.grid, c .+ d))
        c = c .+ d;
    end
    return c;
end
goal_test(p::TurningMaze, s::Tuple{Int64, Int64}) = (s == p.goal);
path_cost(p::TurningMaze, cost::Float64, s1::Tuple, a::String, s2::Tuple) = cost + sum(abs.(s2 .- s1));

function reachable(problem, start)
    local seen = Set([start]);
    local queue = [start];
    while (!isempty(queue))
        local s = popfirst!(queue);
        for a in actions(problem, s)
            local t = get_result(problem, s, a);
            if (!(t in seen))
                push!(seen, t);
                push!(queue, t);
            end
        end
    end
    return seen;
end

@testset "ch03_ex3" begin
    # 3-Solving-Problems-By-Searching/ex_3
    local walls = [(2, 1), (2, 2), (2, 3), (2, 4), (4, 2), (4, 3), (4, 4), (4, 5), (6, 1), (6, 2), (6, 3), (6, 4)];
    local grid = GridProblem((1, 1), (7, 1), 7, 5, obstacles=walls);
    local maze = TurningMaze(grid, (1, 1), (7, 1));
    local full = breadth_first_search(grid);
    local turning = uniform_cost_search(maze);
    @test full.path_cost == turning.path_cost == 6 + 4 * 4;
    @test length(reachable(maze, (1, 1))) < length(reachable(grid, (1, 1)));
end

# Two friends move at once to neighboring cities, the turn lasting as the longest move,
# until they are in the same city.
struct Friends <: AbstractProblem
    initial::Tuple{String, String}
    graph::Graph
end

actions(p::Friends, s::Tuple{String, String}) =
    [(i, j) for i in sort(collect(keys(get_linked_nodes(p.graph, s[1])))) for j in sort(collect(keys(get_linked_nodes(p.graph, s[2]))))];
get_result(p::Friends, s::Tuple{String, String}, a::Tuple) = a;
goal_test(p::Friends, s::Tuple{String, String}) = (s[1] == s[2]);
path_cost(p::Friends, cost::Float64, s1::Tuple{String, String}, a::Tuple, s2::Tuple{String, String}) =
    cost + max(get_linked_nodes(p.graph, s1[1], b=s2[1]), get_linked_nodes(p.graph, s1[2], b=s2[2]));
straight_line(p::Friends, s::Tuple) = aima.utils.distance(p.graph.locations[s[1]], p.graph.locations[s[2]]);

@testset "ch03_ex5" begin
    # 3-Solving-Problems-By-Searching/ex_5
    local p = Friends(("A", "B"), aima.romania);
    local ucs = uniform_cost_search(p);
    local astar = astar_search(p, h=((q, n) -> straight_line(q, n.state) / 2));
    @test goal_test(p, ucs.state) && goal_test(p, astar.state);
    @test astar.path_cost == ucs.path_cost;
    # 2 D(i, j) overestimates the cost of some state
    local overestimated = false;
    for s in [("A", "B"), ("A", "S"), ("T", "Z"), ("S", "R"), ("P", "B")]
        local cost = uniform_cost_search(Friends(s, aima.romania)).path_cost;
        @test straight_line(p, s) / 2 <= cost;
        overestimated = overestimated || (2 * straight_line(p, s) > cost);
    end
    @test overestimated;
end

@testset "ch03_ex6" begin
    # 3-Solving-Problems-By-Searching/ex_6
    local p = EightPuzzle(puzzle_goal);
    @test length(distances) == factorial(9) / 2;
    local rng = MersenneTwister(6);
    for _ in 1:500
        local s = Tuple(shuffle(rng, collect(0:8)));
        @test check_solvability(p, s) == haskey(distances, s);
    end
end

# The jugs puzzle and the four-color map
@testset "ch03_ex8" begin
    # 3-Solving-Problems-By-Searching/ex_8
    local p = PourProblem((0, 0, 0), [1], (12, 8, 3));
    local node = breadth_first_search(p);
    @test 1 in node.state && legal_path(p, node);
    local neighbors = "SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ";
    local coloring = backtracking_search(MapColoringCSP(["R", "G", "B", "Y"], neighbors));
    local graph = parse_neighbors(neighbors);
    @test all(coloring[a] != coloring[b] for a in keys(graph) for b in graph[a]);
end

# Missionaries and cannibals: (missionaries on the left bank, cannibals on the left bank, boat on the left).
struct MissionariesCannibals <: AbstractProblem
    initial::NTuple{3, Int64}
end

safe(m, c) = (m == 0 || m >= c) && (3 - m == 0 || 3 - m >= 3 - c);

function actions(p::MissionariesCannibals, s::NTuple{3, Int64})
    local m, c, b = s;
    local sign = (b == 1) ? -1 : 1;
    return [(dm, dc) for (dm, dc) in ((1, 0), (2, 0), (0, 1), (0, 2), (1, 1))
            if (0 <= m + sign * dm <= 3 && 0 <= c + sign * dc <= 3 && safe(m + sign * dm, c + sign * dc))];
end

function get_result(p::MissionariesCannibals, s::NTuple{3, Int64}, a::Tuple)
    local sign = (s[3] == 1) ? -1 : 1;
    return (s[1] + sign * a[1], s[2] + sign * a[2], 1 - s[3]);
end
goal_test(p::MissionariesCannibals, s::NTuple{3, Int64}) = (s == (0, 0, 0));

@testset "ch03_ex11" begin
    # 3-Solving-Problems-By-Searching/ex_11
    local p = MissionariesCannibals((3, 3, 1));
    local node = breadth_first_search(p);
    @test length(solution(node)) == 11;
    @test all(safe(n.state[1], n.state[2]) for n in path(node));
    @test legal_path(p, node);
    @test length(solution(uniform_cost_search(p))) == 11;
end

@testset "ch03_ex17" begin
    # 3-Solving-Problems-By-Searching/ex_17
    # depth-first search tries 2 first and reaches the goal 9 at once, while A* with h = 0
    # expands the cheap dead-end chain 3, ..., 8 before 2
    local edges = Dict(1=>[(3, 1.0), (2, 10.0)], 2=>[(9, 10.0)], 3=>[(4, 1.0)], 4=>[(5, 1.0)],
                        5=>[(6, 1.0)], 6=>[(7, 1.0)], 7=>[(8, 1.0)]);
    local dfs = WeightedDigraph(1, 9, edges);
    local astar = WeightedDigraph(1, 9, edges);
    @test depth_first_graph_search(dfs).state == 9;
    @test astar_search(astar).state == 9;
    @test length(dfs.expanded) < length(astar.expanded);
    # on the 8-puzzle, h = 0 and the Manhattan distance give the same cost
    local s = random_puzzle(MersenneTwister(17), 12);
    @test astar_search(EightPuzzle(s), h=((p, n) -> 0.0)).path_cost == astar_search(EightPuzzle(s), h=manhattan).path_cost == distances[s];
end

# The state space where k has the successors 2k and 2k + 1, recording the expanded states.
mutable struct BinarySpace <: AbstractProblem
    initial::Int64
    goal::Int64
    expanded::Vector{Int64}
end

function actions(p::BinarySpace, s::Int64)
    push!(p.expanded, s);
    return [2 * s, 2 * s + 1];
end
get_result(p::BinarySpace, s::Int64, a::Int64) = a;
goal_test(p::BinarySpace, s::Int64) = (s == p.goal);
path_cost(p::BinarySpace, cost::Float64, s1::Int64, a::Int64, s2::Int64) = cost + 1;

@testset "ch03_ex18" begin
    # 3-Solving-Problems-By-Searching/ex_18
    local bfs = BinarySpace(1, 11, Int64[]);
    @test [n.state for n in path(breadth_first_search(bfs))] == [1, 2, 5, 11];
    @test [n.state for n in path(depth_limited_search(BinarySpace(1, 11, Int64[]), limit=3))] == [1, 2, 5, 11];
    @test [n.state for n in path(iterative_deepening_search(BinarySpace(1, 11, Int64[])))] == [1, 2, 5, 11];
    # breadth-first search expands the states level by level, up to the parent of the goal
    local levels = reduce(vcat, [collect((2 ^ d):(2 ^ (d + 1) - 1)) for d in 0:3]);
    @test bfs.expanded == levels[1:findfirst(==(5), levels)];
    # the depth-limited search expands the states above the limit in depth-first order
    local dls = BinarySpace(1, 11, Int64[]);
    depth_limited_search(dls, limit=3);
    @test dls.expanded == [1, 2, 4, 5];
    # a limit too small cuts off the search
    @test depth_limited_search(BinarySpace(1, 11, Int64[]), limit=2) == "cutoff";
end

# Iterative deepening with a single board, changed in place by each move and restored after it.
function in_place_ids(initial::NTuple{9, Int64})
    local board = collect(initial);
    local moves = Dict("UP"=>-3, "DOWN"=>3, "LEFT"=>-1, "RIGHT"=>1);
    local p = EightPuzzle(initial);
    local dls;
    dls = function(depth::Int64)
        Tuple(board) == puzzle_goal && return true;
        depth == 0 && return false;
        local blank = findfirst(==(0), board);
        for a in actions(p, Tuple(board))
            local other = blank + moves[a];
            board[blank], board[other] = board[other], 0;
            local found = dls(depth - 1);
            board[other], board[blank] = board[blank], 0;
            found && return true;
        end
        return false;
    end
    for depth in 0:31
        dls(depth) && return depth;
    end
    return nothing;
end

@testset "ch03_ex20" begin
    # 3-Solving-Problems-By-Searching/ex_20
    local rng = MersenneTwister(20);
    for _ in 1:3
        local s = random_puzzle(rng, 8);
        local copying = iterative_deepening_search(EightPuzzle(s));
        @test length(solution(copying)) == in_place_ids(s) == distances[s];
    end
end

# Iterative lengthening search: depth-first searches bounded by the path cost, the bound
# raised each time to the smallest cost that exceeded it.
function iterative_lengthening_search(problem)
    local bound = 0.0;
    while (bound < Inf)
        local next_bound = Inf;
        local stack = Node[Node{typeof(problem.initial)}(problem.initial)];
        while (!isempty(stack))
            local node = pop!(stack);
            if (node.path_cost > bound)
                next_bound = min(next_bound, node.path_cost);
                continue;
            end
            goal_test(problem, node.state) && return node;
            local ancestors = Set(n.state for n in path(node));
            append!(stack, [c for c in expand(node, problem) if !(c.state in ancestors)]);
        end
        bound = next_bound;
    end
    return nothing;
end

@testset "ch03_ex21" begin
    # 3-Solving-Problems-By-Searching/ex_21
    local s = random_puzzle(MersenneTwister(21), 8);
    @test iterative_lengthening_search(EightPuzzle(s)).path_cost == uniform_cost_search(EightPuzzle(s)).path_cost;
    local rng = MersenneTwister(21);
    local cities = Dict(i => (rand(rng, 0:100), rand(rng, 0:100)) for i in 1:5);
    local tsp = TravelingSalesman(cities, initial=(1,));
    @test iterative_lengthening_search(tsp).path_cost ≈ uniform_cost_search(tsp).path_cost;
end

@testset "ch03_ex22" begin
    # 3-Solving-Problems-By-Searching/ex_22
    local n = 20;
    local chain = Dict(i => [(i + 1, 1.0)] for i in 1:(n - 1));
    local dfs = WeightedDigraph(1, n, chain);
    local ids = WeightedDigraph(1, n, chain);
    @test depth_first_graph_search(dfs).state == n;
    @test iterative_deepening_search(ids).state == n;
    # depth-first search expands each state once, iterative deepening expands 1, ..., n - 1 states
    @test length(dfs.expanded) == n - 1;
    @test length(ids.expanded) == div(n * (n - 1), 2);
end

# The n x n vacuum world as a search problem: (x, y, bit mask of the dirty squares).
struct GridVacuum <: AbstractProblem
    initial::NTuple{3, Int64}
    n::Int64
end

const vacuum_moves = ["Left"=>(-1, 0), "Right"=>(1, 0), "Up"=>(0, 1), "Down"=>(0, -1)];
dirt_bit(p::GridVacuum, x, y) = 1 << ((y - 1) * p.n + x - 1);

function actions(p::GridVacuum, s::NTuple{3, Int64})
    return vcat([a for (a, d) in vacuum_moves if (1 <= s[1] + d[1] <= p.n && 1 <= s[2] + d[2] <= p.n)], ["Suck"]);
end

function get_result(p::GridVacuum, s::NTuple{3, Int64}, a::String)
    a == "Suck" && return (s[1], s[2], s[3] & ~dirt_bit(p, s[1], s[2]));
    local d = last(vacuum_moves[findfirst(m -> first(m) == a, vacuum_moves)]);
    return (s[1] + d[1], s[2] + d[2], s[3]);
end
goal_test(p::GridVacuum, s::NTuple{3, Int64}) = (s[3] == 0);
# each dirty square needs a Suck
heuristic(p::GridVacuum, n::Node) = Float64(count_ones(n.state[3]));

@testset "ch03_ex24" begin
    # 3-Solving-Problems-By-Searching/ex_24
    local p0 = GridVacuum((2, 2, 0), 3);
    local p = GridVacuum((2, 2, dirt_bit(p0, 1, 3) | dirt_bit(p0, 2, 3) | dirt_bit(p0, 3, 3)), 3);
    local ucs = uniform_cost_search(p);
    local astar = astar_search(p);
    @test ucs.path_cost == astar.path_cost == 7;
    local s = p.initial;
    for a in solution(astar)
        s = get_result(p, s, a);
    end
    @test s[3] == 0;
    # with no dirt the start is the goal
    @test solution(astar_search(p0)) == [];
end

@testset "ch03_ex26" begin
    # 3-Solving-Problems-By-Searching/ex_26
    local rng = MersenneTwister(26);
    for _ in 1:4
        local s = random_puzzle(rng, 16);
        local rbfs = recursive_best_first_search(EightPuzzle(s), h=MemoizedFunction(manhattan));
        local astar = astar_search(EightPuzzle(s), h=manhattan);
        @test rbfs.path_cost == astar.path_cost == distances[s];
    end
end

# A GraphProblem that records the states it expands, and stops expanding after 'cap' of them.
struct RecordingGraphProblem <: AbstractProblem
    problem::GraphProblem
    initial::String
    expanded::Vector{String}
    cap::Int64
end

RecordingGraphProblem(problem::GraphProblem) = RecordingGraphProblem(problem, problem.initial, String[], typemax(Int64));

function actions(p::RecordingGraphProblem, s::String)
    length(p.expanded) >= p.cap && return String[];
    push!(p.expanded, s);
    return actions(p.problem, s);
end
get_result(p::RecordingGraphProblem, s::String, a::String) = a;
goal_test(p::RecordingGraphProblem, s::String) = (s == p.problem.goal);
path_cost(p::RecordingGraphProblem, cost::Float64, s1::String, a::String, s2::String) = path_cost(p.problem, cost, s1, a, s2);
heuristic(p::RecordingGraphProblem, n::Node) = heuristic(p.problem, n);

@testset "ch03_ex27" begin
    # 3-Solving-Problems-By-Searching/ex_27
    local lb = GraphProblem("L", "B", aima.romania);
    local recorded = RecordingGraphProblem(lb);
    local astar = astar_search(recorded);
    @test astar.path_cost == uniform_cost_search(lb).path_cost;
    @test [n.state for n in path(astar)] == ["L", "M", "D", "C", "P", "B"];
    # the straight-line distance is consistent, so the f-values of the expanded nodes do not decrease
    local f = [uniform_cost_search(GraphProblem("L", s, aima.romania)).path_cost + heuristic(lb, Node{String}(s))
                for s in recorded.expanded];
    @test issorted(f);
end

@testset "ch03_ex29" begin
    # 3-Solving-Problems-By-Searching/ex_29
    # h(1) = 4 is admissible (the cost from 1 is 4), but inconsistent: c(1, 3) + h(3) = 1
    local edges = Dict(0=>[(1, 1.0), (2, 2.0)], 1=>[(3, 1.0)], 2=>[(3, 1.0)], 3=>[(4, 3.0)]);
    local h = Dict(0=>0.0, 1=>4.0, 2=>1.0, 3=>0.0, 4=>0.0);
    local p = WeightedDigraph(0, 4, edges, h=h);
    local optimal = uniform_cost_search(p).path_cost;
    @test optimal == 5.0;
    @test all(h[s] <= uniform_cost_search(WeightedDigraph(s, 4, edges)).path_cost for s in 0:4);
    @test astar_search(p).path_cost > optimal;
end

@testset "ch03_ex31" begin
    # 3-Solving-Problems-By-Searching/ex_31
    local ab = GraphProblem("A", "B", aima.romania);
    weighted(w) = best_first_graph_search(ab, (n -> (2 - w) * n.path_cost + w * heuristic(ab, n)));
    @test solution(weighted(0)) == solution(uniform_cost_search(ab));
    @test solution(weighted(1)) == solution(astar_search(ab));
    @test solution(weighted(2)) == solution(greedy_best_first_graph_search(ab, (n -> heuristic(ab, n))));
    @test weighted(0).path_cost <= weighted(2).path_cost;
end

# The unbounded grid, recording the expanded states.
struct OpenGrid <: AbstractProblem
    initial::Tuple{Int64, Int64}
    goal::Tuple{Int64, Int64}
    expanded::Vector{Tuple{Int64, Int64}}
end

function actions(p::OpenGrid, s::Tuple{Int64, Int64})
    push!(p.expanded, s);
    return [a for (a, d) in directions4];
end
get_result(p::OpenGrid, s::Tuple{Int64, Int64}, a::String) = s .+ last(directions4[findfirst(x -> first(x) == a, directions4)]);
goal_test(p::OpenGrid, s::Tuple{Int64, Int64}) = (s == p.goal);
heuristic(p::OpenGrid, n::Node) = Float64(sum(abs.(n.state .- p.goal)));

@testset "ch03_ex32" begin
    # 3-Solving-Problems-By-Searching/ex_32
    local p = OpenGrid((0, 0), (4, 3), Tuple{Int64, Int64}[]);
    local astar = astar_search(p);
    @test astar.path_cost == 7 == breadth_first_search(OpenGrid((0, 0), (4, 3), Tuple{Int64, Int64}[])).path_cost;
    @test all(0 <= x <= 4 && 0 <= y <= 3 for (x, y) in p.expanded);
end

@testset "ch03_ex35" begin
    # 3-Solving-Problems-By-Searching/ex_35
    greedy(p) = greedy_best_first_graph_search(p, (n -> heuristic(p, n)));
    local iasi_fagaras = GraphProblem("I", "F", aima.romania);
    local fagaras_iasi = GraphProblem("F", "I", aima.romania);
    # the graph search does not go back to Iasi, so in both directions it finds the optimal route
    @test greedy(iasi_fagaras).path_cost == uniform_cost_search(iasi_fagaras).path_cost;
    @test greedy(fagaras_iasi).path_cost == uniform_cost_search(fagaras_iasi).path_cost;
    # from Iasi, Neamt is closer to Fagaras but is a dead end, and the tree search oscillates
    # between Iasi and Neamt (stopped here after 20 expansions)
    local capped = RecordingGraphProblem(iasi_fagaras, "I", String[], 20);
    @test greedy_best_first_tree_search(capped, (n -> heuristic(iasi_fagaras, n))) === nothing;
    @test capped.expanded == repeat(["I", "N"], 10);
    # from Fagaras the tree search reaches Iasi along the optimal route
    local tree = greedy_best_first_tree_search(RecordingGraphProblem(fagaras_iasi), (n -> heuristic(fagaras_iasi, n)));
    @test tree.path_cost == uniform_cost_search(fagaras_iasi).path_cost;
end

@testset "ch03_ex36" begin
    # 3-Solving-Problems-By-Searching/ex_36
    twice(p, n::Node) = 2 * manhattan(n.state);
    # the largest overestimate of the true cost
    local c = maximum(2 * manhattan(s) - d for (s, d) in distances);
    @test c > 0;
    local rng = MersenneTwister(36);
    local suboptimal = false;
    for _ in 1:30
        local s = random_puzzle(rng, 100);
        local cost = astar_tree_search(EightPuzzle(s), h=twice).path_cost;
        @test distances[s] <= cost <= distances[s] + c;
        suboptimal = suboptimal || (cost > distances[s]);
    end
    @test suboptimal;
end

@testset "ch03_ex37" begin
    # 3-Solving-Problems-By-Searching/ex_37
    local g = aima.romania;
    for goal in ("B", "A")
        local h = (s -> heuristic(GraphProblem(s, goal, g), Node{String}(s)));
        # consistent on every link, and admissible
        @test all(h(a) <= d + h(b) for a in get_nodes(g) for (b, d) in get_linked_nodes(g, a));
        @test all(h(s) <= uniform_cost_search(GraphProblem(s, goal, g)).path_cost for s in get_nodes(g));
    end
    # the true cost in Sibiu and 0 elsewhere is admissible, but not consistent on the link to Rimnicu
    local hstar = Dict(s => uniform_cost_search(GraphProblem(s, "B", g)).path_cost for s in get_nodes(g));
    local h2 = (s -> (s == "S") ? hstar["S"] : 0.0);
    @test all(h2(s) <= hstar[s] for s in get_nodes(g));
    @test h2("S") > get_linked_nodes(g, "S", b="R") + h2("R");
end

# all the permutations of a vector
permutations_of(v::Vector) = length(v) <= 1 ? [v] : [vcat([x], p) for (i, x) in enumerate(v) for p in permutations_of(deleteat!(copy(v), i))];

@testset "ch03_ex38" begin
    # 3-Solving-Problems-By-Searching/ex_38
    local rng = MersenneTwister(38);
    for _ in 1:3
        local cities = Dict(i => (rand(rng, 0:100), rand(rng, 0:100)) for i in 1:6);
        local tsp = TravelingSalesman(cities, initial=(1,));
        local best = minimum(value(tsp, (1, perm..., 1)) for perm in permutations_of(collect(2:6)));
        local astar = astar_search(tsp);
        @test astar.path_cost ≈ best;
        # the minimum spanning tree of the unvisited cities never exceeds the cost to complete the tour
        @test all(heuristic(tsp, n) <= astar.path_cost - n.path_cost + 1e-9 for n in path(astar));
    end
end

@testset "ch03_ex39" begin
    # 3-Solving-Problems-By-Searching/ex_39
    local rng = MersenneTwister(39);
    local states = collect(keys(distances));
    for s in rand(rng, states, 300)
        @test misplaced(s) <= gaschnig(s) <= distances[s];
    end
    @test gaschnig(puzzle_goal) == 0;
end

@testset "ch03_ex40" begin
    # 3-Solving-Problems-By-Searching/ex_40
    local rng = MersenneTwister(40);
    for _ in 1:3
        local s = random_puzzle(rng, 14);
        local expanded = Dict{String, Int64}();
        for (name, h) in (("misplaced", misplaced), ("manhattan", manhattan), ("gaschnig", gaschnig),
                            ("max", ((p, n) -> max(manhattan(p, n), gaschnig(p, n)))))
            local p = CountingPuzzle(s);
            @test astar_search(p, h=h).path_cost == distances[s];
            expanded[name] = p.expanded;
        end
        # the Manhattan distance dominates the misplaced tiles
        @test expanded["manhattan"] <= expanded["misplaced"];
        @test expanded["max"] <= expanded["gaschnig"];
    end
end

# The cost of a shallowest solution, by breadth-first search, of a problem with unit step costs.
bfs_cost(p) = (node = breadth_first_search(p); (node === nothing) ? nothing : Float64(length(solution(node))));

# Coloring the nine 3x3 sub-squares one at a time, row by row, so that adjacent sub-squares differ:
# the state is the string of the colors so far.
struct SubSquareColoring <: AbstractProblem
    initial::String
end

function actions(p::SubSquareColoring, s::String)
    local k = length(s);
    (k == 9) && return String[];
    return [c for c in ["R", "B"] if !((k % 3 != 0) && string(s[k]) == c) && !((k >= 3) && string(s[k - 2]) == c)];
end
get_result(p::SubSquareColoring, s::String, a::String) = s * a;
goal_test(p::SubSquareColoring, s::String) = (length(s) == 9);

@testset "ch03_ex4" begin
    # 3-Solving-Problems-By-Searching/ex_4
    local p = SubSquareColoring("");
    # all the complete colorings, by expanding the whole search tree
    local solutions, frontier = String[], [""];
    while (!isempty(frontier))
        local s = popfirst!(frontier);
        goal_test(p, s) && push!(solutions, s);
        append!(frontier, [get_result(p, s, a) for a in actions(p, s)]);
    end
    @test length(solutions) == 2;
    for s in solutions
        @test all(s[i] != s[i + 1] for i in 1:8 if (i % 3 != 0));
        @test all(s[i] != s[i + 3] for i in 1:6);
    end
    @test breadth_first_tree_search(p).state in solutions;
end

# The shortest path among polygonal obstacles: the states are the start, the goal and the vertices
# of the polygons, and a vertex is a successor when the segment to it does not cross a polygon.
const visibility_polygons = [[(2, 1), (4, 1), (4, 4), (2, 4)],
                            [(5, 2), (7, 3), (6, 6)],
                            [(1, 5), (3, 5), (3, 7), (1, 7)]];

function strictly_inside(p, polygon)
    local crosses = [(x2 - x1) * (p[2] - y1) - (y2 - y1) * (p[1] - x1)
                    for ((x1, y1), (x2, y2)) in zip(polygon, vcat(polygon[2:end], polygon[1:1]))];
    return all(c > 1e-9 for c in crosses) || all(c < -1e-9 for c in crosses);
end

visible(p, q) = !any(any(strictly_inside((p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2])), poly) for poly in visibility_polygons)
                    for t in (1:399) ./ 400);

euclidean(p, q) = sqrt((p[1] - q[1])^2 + (p[2] - q[2])^2);

struct VisibilityProblem <: AbstractProblem
    initial::Tuple{Int64, Int64}
    goal::Tuple{Int64, Int64}
    vertices::Vector{Tuple{Int64, Int64}}
end

VisibilityProblem(initial, goal) = VisibilityProblem(initial, goal, vcat([initial, goal], reduce(vcat, visibility_polygons)));

actions(p::VisibilityProblem, s::Tuple{Int64, Int64}) = [v for v in p.vertices if (v != s && visible(s, v))];
get_result(p::VisibilityProblem, s::Tuple{Int64, Int64}, a::Tuple) = a;
goal_test(p::VisibilityProblem, s::Tuple{Int64, Int64}) = (s == p.goal);
path_cost(p::VisibilityProblem, c::Float64, s1::Tuple, a::Tuple, s2::Tuple) = c + euclidean(s1, s2);

@testset "ch03_ex9" begin
    # 3-Solving-Problems-By-Searching/ex_9
    local p = VisibilityProblem((0, 0), (8, 7));
    local astar = astar_search(p, h=((q, n) -> euclidean(n.state, q.goal)));
    local ucs = uniform_cost_search(p);
    @test astar.path_cost ≈ ucs.path_cost;
    @test astar.path_cost > euclidean((0, 0), (8, 7));
    local states = [n.state for n in path(astar)];
    @test all(visible(states[k], states[k + 1]) for k in 1:(length(states) - 1));
end

# n vehicles on an n x n grid, starting on the bottom row and ending reversed on the top row; at each
# step each vehicle moves to an adjacent square or stays, and one of them may hop over an adjacent
# vehicle that stays put. The state is the tuple of the positions (x, y), with y = 1 at the bottom.
struct VehiclesProblem <: AbstractProblem
    initial::Tuple
    goal::Tuple
    n::Int64
end

VehiclesProblem(n::Int64) = VehiclesProblem(Tuple((i, 1) for i in 1:n), Tuple((n - i + 1, n) for i in 1:n), n);

function actions(p::VehiclesProblem, s::Tuple)
    local steps = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)];
    local inside(q) = (1 <= q[1] <= p.n) && (1 <= q[2] <= p.n);
    local result = Tuple[];
    for moves in Iterators.product(fill(steps, p.n)...)
        for hop in 0:p.n
            local new, ok = Tuple{Int64, Int64}[], true;
            for (i, ((x, y), (dx, dy))) in enumerate(zip(s, moves))
                if (hop == i)
                    # vehicle i hops over an adjacent vehicle that stays put
                    local jumped = (x + dx, y + dy);
                    local k = findfirst(==(jumped), s);
                    if ((dx, dy) == (0, 0) || k === nothing || moves[k] != (0, 0))
                        ok = false;
                        break;
                    end
                    dx, dy = 2 * dx, 2 * dy;
                end
                push!(new, (x + dx, y + dy));
            end
            if (ok && all(inside, new) && length(unique(new)) == p.n)
                push!(result, Tuple(new));
            end
        end
    end
    return unique(result);
end
get_result(p::VehiclesProblem, s::Tuple, a::Tuple) = a;
goal_test(p::VehiclesProblem, s::Tuple) = (s == p.goal);
path_cost(p::VehiclesProblem, c::Float64, s1::Tuple, a::Tuple, s2::Tuple) = c + 1;

@testset "ch03_ex33" begin
    # 3-Solving-Problems-By-Searching/ex_33
    for n in (2, 3)
        local p = VehiclesProblem(n);
        # a vehicle covers at most two squares per step (when hopping), so the plain Manhattan
        # distance is not admissible, half of it rounded up is
        local h = (q, node) -> Float64(maximum(cld(abs(x - gx) + abs(y - gy), 2) for ((x, y), (gx, gy)) in zip(node.state, q.goal)));
        @test astar_search(p, h=h).path_cost == bfs_cost(p);
    end
end

# Knights on a 5 x 5 board, each moving to its own goal square; at each step any of them makes a
# knight move or stays, and no two share a square.
const knight_moves = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)];

struct KnightsProblem <: AbstractProblem
    initial::Tuple
    goal::Tuple
    size::Int64
end

knight_successors(p::KnightsProblem, q) = [(q[1] + dx, q[2] + dy) for (dx, dy) in knight_moves
                                            if (0 <= q[1] + dx < p.size && 0 <= q[2] + dy < p.size)];

actions(p::KnightsProblem, s::Tuple) = [Tuple(new) for new in Iterators.product((vcat([q], knight_successors(p, q)) for q in s)...)
                                        if (Tuple(new) != s && allunique(new))];
get_result(p::KnightsProblem, s::Tuple, a::Tuple) = a;
goal_test(p::KnightsProblem, s::Tuple) = (s == p.goal);
path_cost(p::KnightsProblem, c::Float64, s1::Tuple, a::Tuple, s2::Tuple) = c + 1;

# the knight-move distances of all the squares to 'target', by breadth-first search
function knight_distances(target, size::Int64)
    local dist, frontier = Dict(target => 0), [target];
    while (!isempty(frontier))
        local q = popfirst!(frontier);
        for (dx, dy) in knight_moves
            local r = (q[1] + dx, q[2] + dy);
            if (0 <= r[1] < size && 0 <= r[2] < size && !haskey(dist, r))
                dist[r] = dist[q] + 1;
                push!(frontier, r);
            end
        end
    end
    return dist;
end

@testset "ch03_ex34" begin
    # 3-Solving-Problems-By-Searching/ex_34
    for (start, goal) in [(((0, 0), (1, 0)), ((4, 4), (3, 4))), (((0, 0), (4, 4)), ((4, 4), (0, 0)))]
        local p = KnightsProblem(start, goal, 5);
        local tables = [knight_distances(g, 5) for g in goal];
        # the largest of the distances of the knights to their goals is admissible
        local h = (q, node) -> Float64(maximum(t[s] for (t, s) in zip(tables, node.state)));
        @test astar_search(p, h=h).path_cost == bfs_cost(p);
    end
end
