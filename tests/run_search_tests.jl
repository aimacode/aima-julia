include("../aimajulia.jl");

using Test;

using Main.aimajulia;

#The following search tests are from the aima-python doctest

@test depth_first_tree_search(NQueensProblem(8)) == Node{Array{Int64, 1}}([8, 4, 1, 3, 6, 2, 7, 5]);

#Specify wordlist path for travis-ci testing.
filename = "./aima-data/EN-text/wordlist.txt";

@test length(BoggleFinder(board=collect("SARTELNID"), fn=filename)) == 206;

ab = GraphProblem("A", "B", aimajulia.romania);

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

@test bidirectional_search(GraphProblem("A", "A", aimajulia.romania)).path_cost == 0.0;

@test bidirectional_search(GraphProblem("O", "N", aimajulia.romania)).path_cost ==
        astar_search(GraphProblem("O", "N", aimajulia.romania)).path_cost;

# with f = g + h, the default TERMINATED is correct for an admissible h
let p_F = GraphProblem("A", "B", aimajulia.romania), p_B = GraphProblem("B", "A", aimajulia.romania)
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

@test compare_searchers([GraphProblem("A", "B", aimajulia.romania),
                        GraphProblem("O", "N", aimajulia.romania),
                        GraphProblem("Q", "WA", aimajulia.australia)],
                        ["Searcher", "Romania(A, B)", "Romania(O, N)", "Australia"]) == 
    ["Searcher"                     "Romania(A, B)"         "Romania(O, N)"         "Australia";
    "breadth_first_tree_search"     "<  15/  16/  39/B>"    "< 755/ 756/2101/N>"    "<   9/  10/  32/WA>";
    "breadth_first_search"          "<   5/   9/  13/B>"    "<  19/  20/  45/N>"    "<   3/   6/   9/WA>";
    "depth_first_graph_search"      "<  10/  11/  24/B>"    "<  14/  15/  35/N>"    "<   2/   3/   8/WA>";
    "iterative_deepening_search"    "<   9/  24/  26/B>"    "< 430/1185/1184/N>"    "<   4/  13/  12/WA>";
    "depth_limited_search"          "<  53/  62/ 181/B>"    "< 392/1041/1151/N>"    "<  51/  57/ 153/WA>";
    "recursive_best_first_search"   "<  12/  13/  37/B>"    "<8497/8498/23825/N>"   "<  10/  11/  38/WA>"];

# Initialize LRTAStarAgentProgram with an OnlineSearchProblem.

lrtastar_program = OnlineSearchProblem("State_3", "State_5", aimajulia.one_dim_state_space, aimajulia.one_dim_state_space_least_costs);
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

