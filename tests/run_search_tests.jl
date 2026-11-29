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

