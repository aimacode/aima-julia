using Test;

using aima;

#The following CSP tests are from the aima-python doctest

# Which coloring is found depends on the order of the variables, so check that it is a complete, consistent one
@test aima.goal_test(aima.australia_csp, (solution(depth_first_graph_search(aima.australia_csp))...,));

d = CSPDict(ConstantFunctionDict(42));

@test d["life"] == 42;

@test (!(typeof(backtracking_search(aima.australia_csp)) <: Nothing) == true);

@test (!(typeof(backtracking_search(aima.australia_csp,
                                    select_unassigned_variable=minimum_remaining_values)) <: Nothing) == true);

@test (!(typeof(backtracking_search(aima.australia_csp,
                                    order_domain_values=least_constraining_values)) <: Nothing) == true);

@test (!(typeof(backtracking_search(aima.australia_csp,
                                    select_unassigned_variable=minimum_remaining_values,
                                    order_domain_values=least_constraining_values)) <: Nothing) == true);

@test (!(typeof(backtracking_search(aima.australia_csp, inference=forward_checking)) <: Nothing) == true);

@test (!(typeof(backtracking_search(aima.australia_csp,
                                    inference=maintain_arc_consistency)) <: Nothing) == true);

@test (!(typeof(backtracking_search(aima.australia_csp,
                                    select_unassigned_variable=minimum_remaining_values,
                                    order_domain_values=least_constraining_values,
                                    inference=maintain_arc_consistency)) <: Nothing) == true);

topological_sorted_nodes, parent_dict = topological_sort(aima.australia_csp, "NT");

@test topological_sorted_nodes == Any["NT","SA","Q","NSW","V","WA"];

@test haskey(parent_dict, "NT") == false;

@test parent_dict == Dict{Any,Any}(Pair("NSW","Q"), Pair("Q","SA"), Pair("V","NSW"), Pair("SA","NT"), Pair("WA","SA"));

@test length(backtracking_search(NQueensCSP(8))) == 8;

e = SudokuCSP(aima.easy_sudoku_grid);

@test display(e, infer_assignment(e)) == ". . 3 | . 2 . | 6 . .\n9 . . | 3 . 5 | . . 1\n. . 1 | 8 . 6 | 4 . .\n------+-------+------\n. . 8 | 1 . 2 | 9 . .\n7 . . | . . . | . . 8\n. . 6 | 7 . 8 | 2 . .\n------+-------+------\n. . 2 | 6 . 9 | 5 . .\n8 . . | 2 . 3 | . . 9\n. . 5 | . 1 . | 3 . .";

AC3(e);

@test display(e, infer_assignment(e)) == "4 8 3 | 9 2 1 | 6 5 7\n9 6 7 | 3 4 5 | 8 2 1\n2 5 1 | 8 7 6 | 4 9 3\n------+-------+------\n5 4 8 | 1 3 2 | 9 7 6\n7 2 9 | 5 6 4 | 1 3 8\n1 3 6 | 7 9 8 | 2 4 5\n------+-------+------\n3 7 2 | 6 8 9 | 5 1 4\n8 1 4 | 2 5 3 | 7 6 9\n6 9 5 | 4 1 7 | 3 8 2";

@test !(typeof(backtracking_search(SudokuCSP(aima.harder_sudoku_grid), select_unassigned_variable=minimum_remaining_values, inference=forward_checking)) <: Nothing)

@test solve_zebra(ZebraCSP(), backtracking_search) == (5,
                                                        1,
                                                        75472,
                                                        Dict{Any,Any}(Pair{Any,Any}("Tea",2),
                                                                    Pair{Any,Any}("Red",3),
                                                                    Pair{Any,Any}("Kools",1),
                                                                    Pair{Any,Any}("Green",5),
                                                                    Pair{Any,Any}("Horse",2),
                                                                    Pair{Any,Any}("Zebra",5),
                                                                    Pair{Any,Any}("OJ",4),
                                                                    Pair{Any,Any}("Milk",3),
                                                                    Pair{Any,Any}("Coffee",5),
                                                                    Pair{Any,Any}("Ukranian",2),
                                                                    Pair{Any,Any}("Japanese",5),
                                                                    Pair{Any,Any}("Snails",3),
                                                                    Pair{Any,Any}("Spaniard",4),
                                                                    Pair{Any,Any}("Water",1),
                                                                    Pair{Any,Any}("Winston",3),
                                                                    Pair{Any,Any}("Norwegian",1),
                                                                    Pair{Any,Any}("Fox",1),
                                                                    Pair{Any,Any}("Dog",4),
                                                                    Pair{Any,Any}("Ivory",4),
                                                                    Pair{Any,Any}("Englishman",3),
                                                                    Pair{Any,Any}("Yellow",1),
                                                                    Pair{Any,Any}("LuckyStrike",4),
                                                                    Pair{Any,Any}("Parliaments",5),
                                                                    Pair{Any,Any}("Blue",2),
                                                                    Pair{Any,Any}("Chesterfields",2)));

# AC3b and AC4 (from the aima-python tests of AC3b and AC4)

function arc_consistency_test_csp(domains::Dict, constraints::Function)
    return CSP(["A", "B"], CSPDict(deepcopy(domains)), CSPDict(parse_neighbors("A: B; B: ")), constraints);
end

for arc_consistency in (AC3b, AC4)
    for arc_heuristic in (dom_j_up, no_arc_heuristic)
        local domains = Dict("A" => [0, 1, 2, 3, 4], "B" => [0, 1, 2, 3, 4]);
        local removals = [];
        local consistency, checks = arc_consistency(arc_consistency_test_csp(domains,
                                (X, x, Y, y) -> (x % 2 == 0 && x + y == 4 && y % 2 != 0)),
                                removals=removals, arc_heuristic=arc_heuristic);
        @test !consistency && checks > 0;

        removals = [];
        consistency, checks = arc_consistency(arc_consistency_test_csp(domains,
                                (X, x, Y, y) -> (x % 2 == 0 && x + y == 4)),
                                removals=removals, arc_heuristic=arc_heuristic);
        @test consistency;
        @test Set(removals) == Set(["A" => 1, "A" => 3, "B" => 1, "B" => 3]);

        removals = [];
        consistency, checks = arc_consistency(arc_consistency_test_csp(Dict("A" => [2, 4], "B" => [3, 5]),
                                (X, x, Y, y) -> ((X == "A" && Y == "B") || ((X == "B" && Y == "A") && x > y))),
                                removals=removals, arc_heuristic=arc_heuristic);
        @test consistency;
    end
end

# AC3b and AC4 leave the same arc-consistent domains on the map of Australia with WA fixed
for arc_consistency in (AC3b, AC4)
    local australia = MapColoringCSP(["R", "G", "B"], "SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ");
    support_pruning(australia);
    australia.current_domains["WA"] = ["R"];
    australia.current_domains["NT"] = ["G"];
    @test arc_consistency(australia)[1];
    @test australia.current_domains["SA"] == ["B"] && australia.current_domains["Q"] == ["R"];
end

# n-ary CSPs (from the aima-python tests of NaryCSP, ACSolver and ACSearchSolver)

function complete_and_consistent(problem::AbstractNaryCSP, solution)
    if (solution === nothing)
        return false;
    end
    local assignment = Dict{Any, Any}(var => (val isa AbstractSet ? first(val) : val) for (var, val) in solution);
    return Set(keys(assignment)) == problem.variables && consistent(problem, assignment);
end

nary_csp = NaryCSP(Dict("a" => Set([1, 2, 3]), "b" => Set([1, 2, 3])),
                    [Constraint(("a", "b"), all_diff_constraint)]);

@test nary_csp.variables == Set(["a", "b"]);

@test consistent(nary_csp, Dict("a" => 1, "b" => 2));

@test !consistent(nary_csp, Dict("a" => 1, "b" => 1));

@test length(nary_csp.var_to_const["a"]) == 1 && length(nary_csp.var_to_const["b"]) == 1;

@test ac_solver(aima.csp_crossword) in (Dict{Any, Any}("one_across" => "has", "one_down" => "hold",
                                                        "two_down" => "syntax", "three_across" => "land",
                                                        "four_across" => "ant"),
                                        Dict{Any, Any}("one_across" => "bus", "one_down" => "buys",
                                                        "two_down" => "search", "three_across" => "year",
                                                        "four_across" => "car"));

# T W O + T W O = F O U R has several solutions (e.g., 734 + 734 = 1468)
@test complete_and_consistent(aima.two_two_four, ac_solver(aima.two_two_four));

send_more_money_solution = Dict{Any, Any}("S" => 9, "M" => 1, "E" => 5, "N" => 6, "D" => 7, "O" => 0, "R" => 8,
                                        "Y" => 2, "C1" => 1, "C2" => 1, "C3" => 0, "C4" => 1);

@test ac_solver(aima.send_more_money) == send_more_money_solution;

@test complete_and_consistent(aima.csp_crossword, ac_solver(aima.csp_crossword, arc_heuristic=no_heuristic));

@test complete_and_consistent(aima.csp_crossword, ac_search_solver(aima.csp_crossword));

@test complete_and_consistent(aima.two_two_four, ac_search_solver(aima.two_two_four));

@test ac_search_solver(aima.send_more_money) == send_more_money_solution;

@test complete_and_consistent(aima.csp_crossword, domain_splitting(ACSolver(aima.csp_crossword)));

ac_search_node = depth_first_tree_search(ACSearchSolver(aima.csp_crossword));

@test ac_search_node !== nothing && complete_and_consistent(aima.csp_crossword, ac_search_node.state);

# an inconsistent n-ary CSP has no solution
@test ac_solver(NaryCSP(Dict("a" => Set([1]), "b" => Set([1])), [Constraint(("a", "b"), all_diff_constraint)])) === nothing;

@test ac_search_solver(NaryCSP(Dict("a" => Set([1]), "b" => Set([1])), [Constraint(("a", "b"), all_diff_constraint)])) === nothing;

crossword = Crossword(aima.crossword1, aima.words1);

@test complete_and_consistent(crossword, ac_solver(crossword));

# on a 12x12 grid the cells (1, 11) and (11, 1) must be different variables
@test length(Crossword([fill("_", 12) for i in 1:12], Set([repeat("a", 12)])).variables) == 144;

@test crossword_cell(1, 11) != crossword_cell(11, 1);

kakuro = Kakuro(aima.kakuro2);

@test complete_and_consistent(kakuro, ac_solver(kakuro));

@test complete_and_consistent(Kakuro(aima.kakuro1), ac_solver(Kakuro(aima.kakuro1)));

# The map coloring as a SAT problem, ported from the aima-python tests of logic.py
let model = dpll_satisfiable(aima.australia_sat)
    @test !(model === false);
    local color = Dict(r=>first(c for c in ["R", "G", "B"] if get(model, expr(string(r, "_", c)), false))
                        for r in ["WA", "NT", "SA", "Q", "NSW", "V", "T"]);
    @test all(color[a] != color[b] for (a, b) in [("SA", "WA"), ("SA", "NT"), ("SA", "Q"), ("SA", "NSW"), ("SA", "V"),
                                                    ("NT", "WA"), ("NT", "Q"), ("NSW", "Q"), ("NSW", "V")]);
    @test !(cdcl_satisfiable(MapColoringSAT(["R", "G", "B", "Y"], aima.parse_neighbors("A: B C D; B: C D; C: D"))) === false);
    @test cdcl_satisfiable(MapColoringSAT(["R", "G", "B"], aima.parse_neighbors("A: B C D; B: C D; C: D"))) === false;
    # each pair of neighbors is constrained once, not once per direction
    @test length(conjuncts(MapColoringSAT(["R", "G"], "A: B"))) == 6;
end

# [Figure 6.8] min-conflicts finds a complete, consistent assignment of the map colorings and of the 8 queens
let australia = MapColoringCSP(["R", "G", "B"], "SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ")
    local solution = min_conflicts(australia);
    @test length(solution) == 7 && all(solution[a] != solution[b] for a in australia.vars for b in australia.neighbors[a]);
end

let queens = NQueensCSP(8)
    local solution = min_conflicts(queens);
    @test length(solution) == 8;
    @test all(solution[i] != solution[j] && abs(solution[i] - solution[j]) != abs(i - j) for i in 1:8 for j in 1:8 if (i != j));
end

# with too few colors there is no solution, and min-conflicts gives up after max_steps
@test min_conflicts(MapColoringCSP(["R", "G"], "A: B C; B: C"), max_steps=100) === nothing;

# [Figure 6.11] the tree CSP solver colors a tree-structured map with two colors (from the aima-python tests)
let tcs = tree_csp_solver(MapColoringCSP(["R", "B"], "NT: WA Q; NSW: Q V"))
    @test tcs in (Dict{Any, Any}("NT"=>"R", "WA"=>"B", "Q"=>"B", "NSW"=>"R", "V"=>"B"),
                Dict{Any, Any}("NT"=>"B", "WA"=>"R", "Q"=>"R", "NSW"=>"B", "V"=>"R"));
end

# a chain whose ends must differ from their single neighbor, with one color, has no solution
@test tree_csp_solver(MapColoringCSP(["R"], "A: B; B: C")) === nothing;

# [Figure 6.2] cryptarithmetic puzzles as n-ary CSPs: T W O + T W O = F O U R and S E N D + M O R E = M O N E Y
let solution = ac_search_solver(aima.two_two_four)
    local digit(c) = (d = solution[string(c)]; d isa AbstractSet ? first(d) : d);
    local value(word) = foldl((n, c) -> 10 * n + digit(c), word; init=0);
    @test value("TWO") + value("TWO") == value("FOUR") && length(Set(digit(c) for c in "TWOFUR")) == 6;
end

let solution = ac_solver(aima.send_more_money)
    local digit(c) = (d = solution[string(c)]; d isa AbstractSet ? first(d) : d);
    local value(word) = foldl((n, c) -> 10 * n + digit(c), word; init=0);
    @test (value("SEND"), value("MORE"), value("MONEY")) == (9567, 1085, 10652);
end
