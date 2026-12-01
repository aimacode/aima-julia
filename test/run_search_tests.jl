using Test;

using Random;

using aima;

#The following search tests are from the aima-python doctest

@test depth_first_tree_search(NQueensProblem(8)) == Node{Array{Int64, 1}}([8, 4, 1, 3, 6, 2, 7, 5]);

#Specify wordlist path for travis-ci testing.
filename = "./aima-data/EN-text/wordlist.txt";

@test length(BoggleFinder(board=collect("SARTELNID"), fn=filename)) == 206;

ab = GraphProblem("A", "B", aima.romania);

@test solution(breadth_first_tree_search(ab)) == ["S", "F", "B"];

@test solution(breadth_first_search(ab)) == ["S", "F", "B"];

@test solution(uniform_cost_search(ab)) == ["S", "R", "P", "B"];

@test solution(depth_first_graph_search(ab)) == ["T", "L", "M", "D", "C", "P", "B"];

@test solution(iterative_deepening_search(ab)) == ["S", "F", "B"];

# depth-limited search (limit 50) returns some path to B within the limit, which one depends on the order of the actions
let dls_solution = solution(depth_limited_search(ab))
    @test length(dls_solution) <= 50 && last(dls_solution) == "B";
end

@test solution(astar_search(ab)) == ["S", "R", "P", "B"];

@test solution(recursive_best_first_search(ab)) == ["S", "R", "P", "B"];

# [Figure 3.14] bidirectional best-first search: the optimal path, joined where the two halves meet
let bs = bidirectional_search(ab)
    @test solution(bs) == ["S", "R", "P", "B"];
    @test bs.path_cost == 418.0;
    @test [n.state for n in path(bs)] == ["A", "S", "R", "P", "B"];
end

@test bidirectional_search(GraphProblem("A", "A", aima.romania)).path_cost == 0.0;

@test bidirectional_search(GraphProblem("O", "N", aima.romania)).path_cost ==
        astar_search(GraphProblem("O", "N", aima.romania)).path_cost;

# with f = g + h, the default TERMINATED is correct for an admissible h
let p_F = GraphProblem("A", "B", aima.romania), p_B = GraphProblem("B", "A", aima.romania)
    local bs = bidirectional_best_first_search(p_F, (n -> n.path_cost + p_F.h.f(p_F, n)),
                                                p_B, (n -> n.path_cost + p_B.h.f(p_B, n)));
    @test bs.path_cost == 418.0 && last(path(bs)).state == "B";
end

# a graph with two components has no solution
let g = UndirectedGraph(Dict("X"=>Dict("Y"=>1), "Z"=>Dict("W"=>2)), Dict{String, Tuple{Any, Any}}())
    @test bidirectional_search(GraphProblem("X", "W", g)) === nothing;
end

# [Section 3.5.5] SMA*: with enough memory it finds what A* finds
@test solution(sma_star_search(ab, 100)) == ["S", "R", "P", "B"];

# 8 nodes still hold the optimal path, 5 nodes long
@test sma_star_search(ab, 8).path_cost == 418.0;

# 4 nodes hold only the path through Fagaras, the best one that fits
@test solution(sma_star_search(ab, 4)) == ["S", "F", "B"];

# 3 nodes hold no path to Bucharest
@test sma_star_search(ab, 3) === nothing;

@test compare_searchers([GraphProblem("A", "B", aima.romania),
                        GraphProblem("O", "N", aima.romania),
                        GraphProblem("Q", "WA", aima.australia)],
                        ["Searcher", "Romania(A, B)", "Romania(O, N)", "Australia"]) == 
    ["Searcher"                     "Romania(A, B)"         "Romania(O, N)"         "Australia";
    "breadth_first_tree_search"     "<  15/  16/  39/B>"    "< 755/ 756/2101/N>"    "<   9/  10/  32/WA>";
    "breadth_first_search"          "<   5/   9/  13/B>"    "<  19/  20/  45/N>"    "<   3/   6/   9/WA>";
    "depth_first_graph_search"      "<  10/  11/  24/B>"    "<  14/  15/  35/N>"    "<   2/   3/   8/WA>";
    "iterative_deepening_search"    "<   9/  24/  26/B>"    "< 430/1185/1184/N>"    "<   4/  13/  12/WA>";
    "depth_limited_search"          "<  53/  62/ 181/B>"    "< 392/1041/1151/N>"    "<  51/  57/ 153/WA>";
    "recursive_best_first_search"   "<   5/   6/  15/B>"    "<5667/5668/15882/N>"   "<  10/  11/  38/WA>"];

# Initialize LRTAStarAgentProgram with an OnlineSearchProblem.

lrtastar_program = OnlineSearchProblem("State_3", "State_5", aima.one_dim_state_space, aima.one_dim_state_space_least_costs);
lrtastar_agentprogram = LRTAStarAgentProgram(lrtastar_program);

@test execute(lrtastar_agentprogram, "State_3") == "Right";

@test execute(lrtastar_agentprogram, "State_4") == "Left";

@test execute(lrtastar_agentprogram, "State_3") == "Right";

@test execute(lrtastar_agentprogram, "State_4") == "Right";

@test execute(lrtastar_agentprogram, "State_5") == nothing;

lrtastar_agentprogram = LRTAStarAgentProgram(lrtastar_program);

@test execute(lrtastar_agentprogram, "State_4") == "Left";

lrtastar_agentprogram = LRTAStarAgentProgram(lrtastar_program);

@test execute(lrtastar_agentprogram, "State_5") == nothing;


# The following tests are ported from the aima-python tests of search.py, with 1-based indices

eight_puzzle = EightPuzzle((1, 2, 3, 4, 5, 7, 8, 6, 0));
eight_puzzle2 = EightPuzzle((1, 0, 6, 8, 7, 5, 4, 2, 3), (0, 1, 2, 3, 4, 5, 6, 7, 8));

@test solution(astar_search(EightPuzzle((1, 2, 3, 4, 5, 6, 0, 7, 8)))) == ["RIGHT", "RIGHT"];
@test astar_search(eight_puzzle).path_cost == 12.0;
@test solution(astar_search(NQueensProblem(8))) == solution(astar_tree_search(NQueensProblem(8)));
@test goal_test(NQueensProblem(8), last(path(astar_search(NQueensProblem(8)))).state);

# tree-search variants: on Romania the cost-bounded tree search still finds the optimal path
@test solution(uniform_cost_tree_search(ab)) == ["S", "R", "P", "B"];
@test solution(astar_tree_search(ab)) == ["S", "R", "P", "B"];
@test astar_tree_search(ab).path_cost == 418.0;
@test greedy_best_first_tree_search === best_first_tree_search;

# [Section 3.5.3] IDA* is optimal, so it returns a solution of the same cost as A*
@test solution(iterative_deepening_astar_search(ab)) == ["S", "R", "P", "B"];
@test iterative_deepening_astar_search(eight_puzzle).path_cost == astar_search(eight_puzzle).path_cost;
@test solution(iterative_deepening_astar_search(EightPuzzle((1, 2, 3, 4, 5, 6, 0, 7, 8)))) == ["RIGHT", "RIGHT"];

let node = astar_search(ab)
    @test path_states(node) == [n.state for n in path(node)];
    @test first(path_states(node)) == "A" && last(path_states(node)) == "B";
end

@test find_blank_square(eight_puzzle, (0, 1, 2, 3, 4, 5, 6, 7, 8)) == 1;
@test find_blank_square(eight_puzzle, (6, 3, 5, 1, 8, 4, 2, 0, 7)) == 8;
@test find_blank_square(eight_puzzle, (3, 4, 1, 7, 6, 0, 2, 8, 5)) == 6;
@test find_blank_square(eight_puzzle, (1, 2, 3, 4, 5, 6, 7, 8, 0)) == 9;

@test actions(eight_puzzle, (0, 1, 2, 3, 4, 5, 6, 7, 8)) == ["DOWN", "RIGHT"];
@test actions(eight_puzzle, (6, 3, 5, 1, 8, 4, 2, 0, 7)) == ["UP", "LEFT", "RIGHT"];
@test actions(eight_puzzle, (3, 4, 1, 7, 6, 0, 2, 8, 5)) == ["UP", "DOWN", "LEFT"];
@test actions(eight_puzzle, (4, 8, 1, 6, 0, 2, 3, 5, 7)) == ["UP", "DOWN", "LEFT", "RIGHT"];
@test actions(eight_puzzle, (1, 0, 6, 8, 7, 5, 4, 2, 3)) == ["DOWN", "LEFT", "RIGHT"];
@test actions(eight_puzzle, (1, 2, 3, 4, 5, 6, 7, 8, 0)) == ["UP", "LEFT"];

@test get_result(eight_puzzle, (0, 1, 2, 3, 4, 5, 6, 7, 8), "DOWN") == (3, 1, 2, 0, 4, 5, 6, 7, 8);
@test get_result(eight_puzzle, (6, 3, 5, 1, 8, 4, 2, 0, 7), "LEFT") == (6, 3, 5, 1, 8, 4, 0, 2, 7);
@test get_result(eight_puzzle, (3, 4, 1, 7, 6, 0, 2, 8, 5), "UP") == (3, 4, 0, 7, 6, 1, 2, 8, 5);
@test get_result(eight_puzzle, (1, 8, 4, 7, 2, 6, 3, 0, 5), "RIGHT") == (1, 8, 4, 7, 2, 6, 3, 5, 0);
@test get_result(eight_puzzle, (1, 2, 3, 4, 5, 6, 7, 8, 0), "UP") == (1, 2, 3, 4, 5, 0, 7, 8, 6);

@test !goal_test(eight_puzzle, (0, 1, 2, 3, 4, 5, 6, 7, 8));
@test goal_test(eight_puzzle, (1, 2, 3, 4, 5, 6, 7, 8, 0));
@test !goal_test(eight_puzzle2, (1, 2, 3, 4, 5, 6, 7, 8, 0));
@test goal_test(eight_puzzle2, (0, 1, 2, 3, 4, 5, 6, 7, 8));

@test check_solvability(eight_puzzle, (0, 1, 2, 3, 4, 5, 6, 7, 8));
@test check_solvability(eight_puzzle, (6, 3, 5, 1, 8, 4, 2, 0, 7));
@test check_solvability(eight_puzzle, (1, 0, 6, 8, 7, 5, 4, 2, 3));
@test !check_solvability(eight_puzzle, (1, 2, 3, 4, 5, 6, 8, 7, 0));
@test !check_solvability(eight_puzzle, (1, 0, 3, 2, 4, 5, 6, 7, 8));
@test !check_solvability(eight_puzzle, (7, 0, 2, 8, 5, 3, 6, 4, 1));

# NPuzzle generalizes EightPuzzle, and a shuffled instance is always solvable
@test solution(astar_search(NPuzzle(initial=(1, 2, 3, 4, 5, 6, 0, 7, 8), size=3, shuffle=0))) == ["RIGHT", "RIGHT"];
@test !(astar_search(NPuzzle(size=3, shuffle=15, rng=MersenneTwister(1))) === nothing);
@test !(astar_search(NPuzzle(size=4, shuffle=10, rng=MersenneTwister(2))) === nothing);

let cities = Dict(0=>(0, 0), 1=>(0, 1), 2=>(1, 1), 3=>(1, 0), 4=>(0.5, 2)),
    tsp = TravelingSalesman(cities, initial=(0,)),
    tour = astar_search(tsp).state
    @test first(tour) == last(tour) == 0;
    @test Set(tour) == Set(keys(cities));
    # the MST heuristic is admissible, so A* finds the optimal tour
    @test isapprox(value(tsp, tour), 3 + sqrt(5));
end

let ds = DisjointSets{Int64}()
    for v in 1:4
        make_set!(ds, v);
    end
    union!(ds, 1, 2);
    union!(ds, 3, 4);
    @test find(ds, 1) == find(ds, 2) && find(ds, 1) != find(ds, 3);
end

# the two-jug puzzle: with capacities 3 and 5, measure out 4
let pour_solution = breadth_first_search(PourProblem((0, 0), [4], (3, 5)))
    @test 4 in pour_solution.state;
    @test length(solution(pour_solution)) == 6;
end

@test hill_climbing(PeakFindingProblem((1, 1), [[0, 5, 10, 20], [-3, 7, 11, 5]])) == (1, 4);
@test hill_climbing(PeakFindingProblem((1, 1), [[0, 5, 10, 8], [-3, 7, 9, 999], [1, 2, 5, 11]])) == (1, 3);
@test hill_climbing(PeakFindingProblem((3, 1), [[0, 5, 10, 8], [-3, 7, 9, 999], [1, 2, 5, 11]])) == (2, 4);

let rng = MersenneTwister(1),
    prob = PeakFindingProblem((1, 1), [[0, 5, 10, 20], [-3, 7, 11, 5]])
    @test maximum(value(prob, simulated_annealing(prob, rng=rng).state) for _ in 1:100) == 20;
    prob = PeakFindingProblem((1, 1), [[0, 5, 10, 8], [-3, 7, 9, 999], [1, 2, 5, 11]], directions=directions8);
    @test maximum(value(prob, simulated_annealing(prob, rng=rng).state) for _ in 1:100) == 999;
    local states = simulated_annealing_full(prob, rng=rng);
    @test first(states) == (1, 1) && length(states) == 101;
end

# a unimodal grid (value x + y - 1, a single peak at (3, 3)): every local search reaches it
let rng = MersenneTwister(0), grid = [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    @test stochastic_hill_climbing(PeakFindingProblem((1, 1), grid), rng=rng) == (3, 3);
    @test first_choice_hill_climbing(PeakFindingProblem((1, 1), grid), rng=rng) == (3, 3);
    @test local_beam_search(PeakFindingProblem((1, 1), grid), k=3) == (3, 3);
    @test random_restart_hill_climbing(PeakFindingProblem((1, 1), grid),
                                        (() -> (rand(rng, 1:3), rand(rng, 1:3))), restarts=5) == (3, 3);
end

# a wall at x = 3 blocks the direct route, with a gap at y = 5
let problem = GridProblem((1, 1), (5, 1), 5, 5, obstacles=[(3, y) for y in 1:4])
    local astar = astar_search(problem);
    @test astar.path_cost == breadth_first_search(problem).path_cost;
    @test all(passable(problem, n.state) for n in path(astar));
    # a goal walled off on every side is unreachable
    @test astar_search(GridProblem((1, 1), (5, 5), 5, 5, obstacles=[(4, 5), (5, 4)])) === nothing;
end

# [Figure 4.9] moving left from state 2 (agent on the right, both squares dirty) reaches state 1
@test get_result(GraphProblemStochastic("State_2", ["State_7", "State_8"], aima.vacuum_world), "State_2", "Left") == ["State_1"];

# [Figure 4.11] the conditional plan of the erratic vacuum world reaches a goal from every outcome
let problem = GraphProblemStochastic("State_1", ["State_7", "State_8"], aima.vacuum_world)
    local run_plan;
    run_plan = function(state, plan)
        if (goal_test(problem, state))
            return true;
        end
        if (length(plan) != 2)
            return false;
        end
        return all(run_plan(r, plan[2][r]) for r in get_result(problem, state, plan[1]));
    end
    @test run_plan("State_1", and_or_graph_search(problem));
end

# [Figure 4.8] the genetic algorithm on graph coloring and on the 8 queens
let rng = MersenneTwister(3), edges = [(1, 2), (1, 4), (2, 3), (3, 4)]
    local fitness = (c -> sum(c[n1] != c[n2] for (n1, n2) in edges));
    @test genetic_algorithm(init_population(8, ["R", "G"], 4, rng=rng), fitness, gene_pool=["R", "G"], rng=rng) in
            (["R", "G", "R", "G"], ["G", "R", "G", "R"]);
    @test genetic_algorithm(init_population(8, [0, 1], 4, rng=rng), fitness, rng=rng) in ([0, 1, 0, 1], [1, 0, 1, 0]);
    local queens_fitness = function(q)
        return sum(q[r1] != q[r2] && r1 - r2 != q[r1] - q[r2] && r1 - r2 != q[r2] - q[r1]
                    for r1 in 1:length(q) for r2 in (r1 + 1):length(q));
    end
    local fittest = genetic_algorithm(init_population(100, collect(1:8), 8, rng=rng), queens_fitness,
                                        gene_pool=collect(1:8), f_thres=25, rng=rng);
    @test queens_fitness(fittest) >= 25;
    @test length(recombine_uniform([1, 1, 1, 1], [0, 0, 0, 0], rng=rng)) == 4;
    @test sum(recombine_uniform([1, 1, 1, 1], [0, 0, 0, 0], rng=rng)) == 2;
    @test mutate([1, 2, 3], [0], 0.0, rng=rng) == [1, 2, 3];
    @test fitness_threshold(fitness, nothing, [[0, 1, 0, 1]]) === nothing;
end

@test compare_graph_searchers()[2, :] == ["breadth_first_tree_search", "<  15/  16/  39/B>", "< 755/ 756/2101/N>", "<   9/  10/  32/WA>"];

# [Figure 3.7] the general tree and graph searches with a FIFO queue or a stack as frontier
let ab = GraphProblem("A", "B", aima.romania)
    @test solution(tree_search(ab, aima.utils.FIFOQueue())) == ["S", "F", "B"];
    @test solution(graph_search(ab, aima.utils.FIFOQueue())) == ["S", "F", "B"];
    @test solution(graph_search(ab, aima.utils.Stack())) == ["T", "L", "M", "D", "C", "P", "B"];
    @test tree_search(GraphProblem("A", "A", aima.romania), aima.utils.Stack()).state == "A";
    # a goal that cannot be reached makes the graph search fail
    @test graph_search(GraphProblem("X", "W", UndirectedGraph(Dict("X"=>Dict("Y"=>1), "Z"=>Dict("W"=>2)), Dict{String, Tuple{Any, Any}}())),
                        aima.utils.FIFOQueue()) === nothing;
end

# [Figure 3.7] best-first search: with f = g it is uniform-cost search, with f = h it is greedy best-first search
let ab = GraphProblem("A", "B", aima.romania)
    local ucs = best_first_graph_search(ab, n -> n.path_cost);
    @test solution(ucs) == ["S", "R", "P", "B"] && ucs.path_cost == 418.0;
    # greedy best-first search follows the straight-line distance: Arad, Sibiu, Fagaras, Bucharest (section 3.5.1)
    local greedy = greedy_best_first_graph_search(ab, n -> heuristic(ab, n));
    @test solution(greedy) == ["S", "F", "B"] && greedy.path_cost == 450.0;
end

# Problem holds the initial state and the goal, and its default goal test compares a state with the goal
let p = Problem("A", goal_state="B")
    @test p isa Problem && p.initial == "A" && p.goal == "B";
    @test goal_test(p, "B") && !goal_test(p, "A");
    @test path_cost(p, 2.0, "A", "go", "B") == 3.0;
end

# [Figure 3.1] the simple problem-solving agent searches once and then follows its sequence of actions
let program = SimpleProblemSolvingAgentProgram(formulate_goal=(state -> "B"),
                                                formulate_problem=((state, goal) -> GraphProblem(state, goal, aima.romania)))
    @test execute(program, "A") == "S";
    @test program.goal == "B" && program.seq == ["F", "B"];
    @test execute(program, "S") == "F";
    @test execute(program, "F") == "B";
    # with the sequence empty, at the goal it finds nothing to do
    @test execute(program, "B") === nothing;
end

# [Figure 4.21] the online DFS agent explores the 1D state space from State_3 until it reaches State_5
let problem = OnlineSearchProblem("State_3", "State_5", aima.one_dim_state_space, aima.one_dim_state_space_least_costs),
    program = OnlineDFSAgentProgram(problem)
    local state, actions_taken = "State_3", String[];
    for i in 1:20
        local action = execute(program, state);
        action === nothing && break;
        push!(actions_taken, action);
        state = get_result(problem, state, action);
    end
    @test state == "State_5";
    @test actions_taken == ["Left", "Left", "Right", "Right", "Right", "Left", "Right", "Right"];
end

# Edge cases

# the start is already the goal: every search returns the root, with no action and cost 0
let aa = GraphProblem("A", "A", aima.romania)
    for search in (breadth_first_tree_search, breadth_first_search, depth_first_graph_search, uniform_cost_search,
                    depth_limited_search, iterative_deepening_search, astar_search, recursive_best_first_search,
                    iterative_deepening_astar_search)
        local node = search(aa);
        @test node.state == "A" && solution(node) == [] && node.path_cost == 0.0;
    end
    @test solution(greedy_best_first_graph_search(aa, (n -> heuristic(aa, n)))) == [];
    @test solution(sma_star_search(aa, 2)) == [];
    @test depth_limited_search(aa, limit=0).state == "A";
end

# the root is a Node of depth 0, with no parent and a path of itself only
let root = Node{String}("A")
    @test root.depth == 0 && root.parent === nothing && length(path(root)) == 1 && solution(root) == [];
end

# a limit of 0 cuts off at once, and a directed graph without the goal makes the searches fail
let ab = GraphProblem("A", "B", aima.romania),
    dead_end = GraphProblem("X", "Z", Graph{String}(dict=Dict{String, Any}("X"=>Dict("Y"=>1)), directed=true))
    @test depth_limited_search(ab, limit=0) == "cutoff";
    @test depth_limited_search(dead_end) === nothing;
    @test iterative_deepening_search(dead_end) === nothing;
    @test breadth_first_search(dead_end) === nothing;
    @test uniform_cost_search(dead_end) === nothing;
    @test depth_first_graph_search(dead_end) === nothing;
    @test iterative_deepening_astar_search(dead_end, h=((p, n) -> 0.0)) === nothing;
end

# N-queens: 1 queen is solved at once, 2 and 3 queens have no solution
@test depth_first_tree_search(NQueensProblem(1)).state == [1];
@test depth_first_tree_search(NQueensProblem(2)) === nothing;
@test depth_first_tree_search(NQueensProblem(3)) === nothing;

# the misplaced tiles do not count the blank, so the heuristic is admissible one move from the goal
@test heuristic(eight_puzzle, Node{NTuple{9, Int64}}((1, 2, 3, 4, 5, 6, 7, 0, 8))) == 1.0;
@test heuristic(eight_puzzle, Node{NTuple{9, Int64}}((1, 2, 3, 4, 5, 6, 7, 8, 0))) == 0.0;
@test solution(astar_search(EightPuzzle((1, 2, 3, 4, 5, 6, 7, 8, 0)))) == [];

# RBFS takes a memoized heuristic, as its signature says
@test recursive_best_first_search(EightPuzzle((1, 2, 3, 4, 5, 6, 0, 7, 8)),
                                    h=aima.utils.MemoizedFunction((p, n) -> heuristic(p, n))).path_cost == 2.0;

# a traveling salesman with one city goes back to it at no cost
let tsp = TravelingSalesman(Dict(1=>(0, 0)), initial=(1,))
    local tour = astar_search(tsp);
    @test tour.state == (1, 1) && tour.path_cost == 0.0;
end

# a jug level already reached, and one that cannot be reached (all the levels are even)
@test solution(breadth_first_search(PourProblem((4, 0), [4], (4, 5)))) == [];
@test breadth_first_search(PourProblem((0, 0), [3], (2, 4))) === nothing;

# a grid whose start is the goal, and a 1 x 1 grid
@test solution(astar_search(GridProblem((2, 2), (2, 2), 3, 3))) == [];
@test actions(GridProblem((1, 1), (1, 1), 1, 1), (1, 1)) == [];

# on a single cell the local searches stay where they are
let one = PeakFindingProblem((1, 1), [[7]])
    @test hill_climbing(one) == (1, 1);
    @test simulated_annealing(one, rng=MersenneTwister(1)).state == (1, 1);
    @test stochastic_hill_climbing(one, rng=MersenneTwister(1)) == (1, 1);
    @test first_choice_hill_climbing(one, rng=MersenneTwister(1)) == (1, 1);
    @test local_beam_search(one, k=3) == (1, 1);
end

# a start on the peak is a local maximum, and one restart is hill climbing from the new state
let grid = [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    @test hill_climbing(PeakFindingProblem((3, 3), grid)) == (3, 3);
    @test random_restart_hill_climbing(PeakFindingProblem((1, 1), grid), (() -> (2, 1)), restarts=1) ==
            hill_climbing(PeakFindingProblem((2, 1), grid));
end

# the genetic algorithm with 0 generations returns the fittest of the population, and a single
# individual with no mutation stays as it is
let rng = MersenneTwister(5)
    @test genetic_algorithm([[0, 0], [1, 1], [1, 0]], sum, ngen=0, rng=rng) == [1, 1];
    @test genetic_algorithm([[1, 0, 1]], sum, ngen=10, pmut=0.0, rng=rng) == [1, 0, 1];
end

# genetic_search evolves the successors of the initial state of a problem
mutable struct BitFlips <: aima.utils.AbstractProblem
    initial::Vector{Int64}
end
aima.actions(p::BitFlips, s::Vector{Int64}) = collect(1:length(s));
aima.get_result(p::BitFlips, s::Vector{Int64}, i::Int64) = [(j == i) ? 1 - s[j] : s[j] for j in 1:length(s)];
aima.value(p::BitFlips, s::Vector{Int64}) = sum(s);
let best = genetic_search(BitFlips([0, 0, 0, 0]), ngen=50, pmut=0.2, rng=MersenneTwister(7))
    @test length(best) == 4 && all(b in (0, 1) for b in best) && sum(best) >= 1;
end

# an AND-OR search from a goal state needs no plan
@test and_or_graph_search(GraphProblemStochastic("State_7", ["State_7", "State_8"], aima.vacuum_world)) == [];

# the online DFS agent started at the goal does nothing
let problem = OnlineSearchProblem("State_5", "State_5", aima.one_dim_state_space, aima.one_dim_state_space_least_costs)
    @test execute(OnlineDFSAgentProgram(problem), "State_5") === nothing;
end

# a problem-solving agent whose problem has no solution does nothing
let dead_end = Graph{String}(dict=Dict{String, Any}("X"=>Dict("Y"=>1)), directed=true),
    program = SimpleProblemSolvingAgentProgram(formulate_goal=(state -> "Z"),
                                                formulate_problem=((state, goal) -> GraphProblem(state, goal, dead_end)))
    @test execute(program, "X") === nothing && isempty(program.seq);
end

# [Exercises 25.3 and 25.4] the configuration space of the two sliding blocks
let problem = SlidingManipulatorsProblem((-0.5, 7), (-0.5, -7))
    @test aima.sliding_manipulators_free((0, 2)) && !aima.sliding_manipulators_free((1.5, -1.5));
    @test aima.sliding_manipulators_distance((-0.5, 7)) == 5 && aima.sliding_manipulators_distance((5, 6)) == 5;
    @test problem.potential((0.0, 2.0)) == Inf;
    @test value(problem, (-0.5, -7.0)) == -1 / 25;
    @test sort(actions(problem, (-0.5, 2.0))) == [(-0.5, 0.0), (0.0, 0.5), (0.5, 0.0)];   # B cannot go down
    @test actions(problem, (10.0, 10.0)) == [(-0.5, 0.0), (0.0, -0.5)];
end

# [Exercise 3.9] the shortest path among polygons, and the agent that localises itself from the
# vertices it sees
let square = PolygonObstacle([(1, 1), (3, 1), (3, 3), (1, 3)])
    local problem = PolygonNavigationProblem((0, 2), (4, 2), [square]);
    @test !((4.0, 2.0) in actions(problem, (0.0, 2.0))) && (1.0, 1.0) in actions(problem, (0.0, 2.0));
    @test isapprox(astar_search(problem).path_cost, 2 * sqrt(2) + 2);
    local program = PolygonNavigationAgentProgram([square], (4, 2));
    local action = execute(program, [(1.0, -1.0), (1.0, 1.0)]);
    @test program.state == (0.0, 2.0) && action in [(1.0, -1.0), (1.0, 1.0)];
end

# ties of f: two paths of equal cost from S to G, and the search returns one of them with its cost
let tie = GraphProblem("S", "G", Graph{String}(dict=Dict{String, Any}("S"=>Dict("A"=>1, "B"=>1), "A"=>Dict("G"=>1),
                                                                    "B"=>Dict("G"=>1)), directed=true))
    for node in (uniform_cost_search(tie), best_first_graph_search(tie, (n -> n.path_cost)), astar_search(tie, h=((p, n) -> 0.0)))
        @test node.path_cost == 2.0 && solution(node) in (["A", "G"], ["B", "G"]);
    end
    # the same problem gives the same path every time
    @test solution(uniform_cost_search(tie)) == solution(uniform_cost_search(tie));
end

# [Figure 3.26] from a start without successors RBFS fails, also with the infinite f-limit of the root,
# and so do the greedy, A* and SMA* searches
let dead_end = GraphProblem("X", "Z", Graph{String}(dict=Dict{String, Any}("X"=>Dict("Y"=>1)), directed=true))
    @test recursive_best_first_search(dead_end, h=aima.utils.MemoizedFunction((p, n) -> 0.0)) === nothing;
    @test greedy_best_first_graph_search(dead_end, (n -> 0.0)) === nothing;
    @test astar_search(dead_end, h=((p, n) -> 0.0)) === nothing;
    @test sma_star_search(dead_end, 3) === nothing;
end
# a goal walled in by obstacles cannot be reached on the grid
let walled = GridProblem((1, 1), (3, 1), 3, 3, obstacles=[(2, 1), (2, 2), (2, 3)])
    @test astar_search(walled) === nothing && breadth_first_search(walled) === nothing;
end

# a problem-solving agent that starts at its goal plans nothing and does nothing
let program = SimpleProblemSolvingAgentProgram(formulate_goal=(state -> "A"),
                                                formulate_problem=((state, goal) -> GraphProblem(state, goal, aima.romania)))
    @test execute(program, "A") === nothing && isempty(program.seq);
end

# [Figure 4.8] a population that already holds a fit individual returns it after one generation
@test genetic_algorithm([[1, 1, 1], [1, 1, 1]], sum, gene_pool=[1], f_thres=3, ngen=1, rng=MersenneTwister(1)) == [1, 1, 1];

# [Figure 4.21] with a goal missing from the state space, the online DFS agent explores every state
# and then stops
let problem = OnlineSearchProblem("State_3", "State_9", aima.one_dim_state_space, aima.one_dim_state_space_least_costs),
    program = OnlineDFSAgentProgram(problem)
    local state, visited = "State_3", Set(["State_3"]);
    for i in 1:100
        local action = execute(program, state);
        action === nothing && break;
        state = get_result(problem, state, action);
        push!(visited, state);
    end
    @test execute(program, state) === nothing;
    @test visited == Set(["State_$i" for i in 1:6]);
end

# on a plateau no neighbor is strictly higher, so the hill-climbing searches stay at the start, as
# they do on a peak; with no restarts random-restart hill climbing runs no search
let flat = PeakFindingProblem((2, 2), [[3, 3, 3], [3, 3, 3], [3, 3, 3]]),
    peak = PeakFindingProblem((2, 2), [[0, 0, 0], [0, 5, 0], [0, 0, 0]])
    for problem in (flat, peak), seed in 1:5
        @test hill_climbing(problem) == (2, 2);
        @test stochastic_hill_climbing(problem, rng=MersenneTwister(seed)) == (2, 2);
        @test first_choice_hill_climbing(problem, rng=MersenneTwister(seed)) == (2, 2);
    end
    @test random_restart_hill_climbing(peak, (() -> (2, 2)), restarts=3) == (2, 2);
    @test random_restart_hill_climbing(peak, (() -> (1, 1)), restarts=0) === nothing;
end

# a grid without cells has no initial state
@test_throws ErrorException PeakFindingProblem((1, 1), zeros(Int64, 0, 0));

# [Figure 4.9] the erratic vacuum world: sucking a clean square may deposit dirt on it, and sucking
# where both squares are dirty may clean both
let erratic = GraphProblemStochastic("State_1", ["State_7", "State_8"], aima.vacuum_world)
    @test Set(get_result(erratic, "State_7", "Suck")) == Set(["State_7", "State_3"]);
    @test Set(get_result(erratic, "State_4", "Suck")) == Set(["State_4", "State_2"]);
    @test Set(get_result(erratic, "State_1", "Suck")) == Set(["State_5", "State_7"]);
end

# [Figure 4.22] the two ends of the one-dimensional state space have a single move
let problem = GraphProblem("State_1", "State_6", aima.one_dim_state_space)
    @test actions(problem, "State_1") == ["Right"] && actions(problem, "State_6") == ["Left"];
    @test sort(actions(problem, "State_3")) == ["Left", "Right"];
end
