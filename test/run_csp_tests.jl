using Test;

using Random;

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
    local solution = nothing;
    for seed in 1:10
        solution = min_conflicts(australia, rng=MersenneTwister(seed));
        solution === nothing || break;
    end
    @test length(solution) == 7 && all(solution[a] != solution[b] for a in australia.vars for b in australia.neighbors[a]);
end

# without restarts min-conflicts stays in a local minimum of the 8 queens in about 4% of the runs,
# so it is restarted with a new seed until it finds a solution
let queens = NQueensCSP(8)
    local solution = nothing;
    for seed in 1:10
        solution = min_conflicts(NQueensCSP(8), rng=MersenneTwister(seed));
        solution === nothing || break;
    end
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

# Edge cases

# one color: an isolated region is colored, two neighbors are not, by every solver
let single = MapColoringCSP(["R"], Dict("A"=>[]))
    @test backtracking_search(single) == Dict("A"=>"R") && min_conflicts(MapColoringCSP(["R"], Dict("A"=>[]))) == Dict("A"=>"R");
    @test tree_csp_solver(MapColoringCSP(["R"], Dict("A"=>[]))) == Dict("A"=>"R");
end

for inference in (no_inference, forward_checking, maintain_arc_consistency)
    @test backtracking_search(MapColoringCSP(["R"], "A: B"), inference=inference) === nothing;
end

# a domain emptied by arc consistency makes every arc consistency algorithm fail, and AC-3 reports it
let make() = CSP(["A", "B"], CSPDict(Dict("A"=>[1], "B"=>[1])), CSPDict(parse_neighbors("A: B")), (X, x, Y, y) -> x != y)
    @test AC3(make()) == false && AC3b(make())[1] == false && AC4(make())[1] == false;
    local problem = make();
    support_pruning(problem);
    @test forward_checking(problem, "A", 1, Dict{Any, Any}("A"=>1), []) == false && isempty(problem.current_domains["B"]);
end

# a single queen, and no solution for 2 and 3 queens
@test backtracking_search(NQueensCSP(1)) == Dict(1=>1);
@test backtracking_search(NQueensCSP(2)) === nothing && backtracking_search(NQueensCSP(3)) === nothing;

# the least constraining value comes first: with WA red, red is the last value for its neighbor SA
let australia = MapColoringCSP(["R", "G", "B"], "SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ")
    @test least_constraining_values(australia, "SA", Dict{Any, Any}("WA"=>"R")) == ["G", "B", "R"];
    # SA has one legal value left with WA red and NT green, so it has the fewest remaining values
    @test minimum_remaining_values(australia, Dict{Any, Any}("WA"=>"R", "NT"=>"G")) == "SA";
end

# min-conflicts with a seeded generator gives the same result twice
@test min_conflicts(NQueensCSP(8), rng=MersenneTwister(3)) == min_conflicts(NQueensCSP(8), rng=MersenneTwister(3));

# an already solved Sudoku is its own solution
let solved = "483921657967345821251876493548132976729564138136798245372689514814253769695417382"
    local sudoku = SudokuCSP(solved);
    local solution = backtracking_search(sudoku);
    @test solution !== nothing && length(solution) == 81 && solution == infer_assignment(SudokuCSP(solved));
end

# an n-ary CSP with a single variable and no constraint, and with an empty domain
@test complete_and_consistent(NaryCSP(Dict("a" => Set([1])), Constraint[]), ac_solver(NaryCSP(Dict("a" => Set([1])), Constraint[])));
@test ac_solver(NaryCSP(Dict("a" => Set{Int64}(), "b" => Set([1])), [Constraint(("a", "b"), all_diff_constraint)])) === nothing;

# one color for two neighbors is unsatisfiable as SAT too
@test cdcl_satisfiable(MapColoringSAT(["R"], "A: B")) === false;

# an initially empty domain: the arc consistency algorithms wipe out the domain of its neighbor,
# and every solver fails
let make() = CSP(["A", "B"], CSPDict(Dict("A"=>Int64[], "B"=>[1, 2])), CSPDict(parse_neighbors("A: B")), (X, x, Y, y) -> x != y)
    @test AC3(make()) == false && AC3b(make())[1] == false && AC4(make())[1] == false;
    for inference in (no_inference, forward_checking, maintain_arc_consistency)
        @test backtracking_search(make(), inference=inference) === nothing;
    end
    @test min_conflicts(make(), rng=MersenneTwister(1)) === nothing;
    @test tree_csp_solver(make()) === nothing;
end
@test ac_search_solver(NaryCSP(Dict("a" => Set{Int64}(), "b" => Set([1])), [Constraint(("a", "b"), all_diff_constraint)])) === nothing;

# a single variable without constraints keeps its only value under every algorithm
let make() = CSP(["A"], CSPDict(Dict("A"=>[7])), CSPDict(Dict("A"=>[])), (X, x, Y, y) -> x != y)
    local problem = make();
    @test AC3(problem) && problem.current_domains["A"] == [7];
    @test AC3b(make()) == (true, 0) && AC4(make()) == (true, 0);
    for inference in (no_inference, forward_checking, maintain_arc_consistency)
        @test backtracking_search(make(), inference=inference) == Dict("A"=>7);
    end
    @test ac_solver(NaryCSP(Dict("a" => Set([4])), Constraint[])) == Dict("a"=>4);
    @test ac_search_solver(NaryCSP(Dict("a" => Set([4])), Constraint[])) == Dict("a"=>4);
end

# AC-3 keeps the domains of a CSP that is already arc consistent
let australia = MapColoringCSP(["R", "G", "B"], "SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ")
    @test AC3(australia) && all(sort(australia.current_domains[v]) == ["B", "G", "R"] for v in australia.vars);
end

# a CSP without variables is solved by the empty assignment
let empty = CSP(String[], CSPDict(Dict{String, Vector{Int64}}()), CSPDict(Dict{String, Vector{String}}()), (X, x, Y, y) -> true)
    @test backtracking_search(empty) == Dict() && AC3(empty);
end
@test ac_solver(NaryCSP(Dict{Any, Set}(), Constraint[])) == Dict() && ac_search_solver(NaryCSP(Dict{Any, Set}(), Constraint[])) == Dict();

# [Figure 6.8] min-conflicts: with max_steps = 0 the loop never runs, so even a solved CSP fails;
# one step returns the initial assignment when it is a solution
@test min_conflicts(MapColoringCSP(["R"], Dict("A"=>[])), max_steps=0, rng=MersenneTwister(1)) === nothing;
@test min_conflicts(MapColoringCSP(["R"], Dict("A"=>[])), max_steps=1, rng=MersenneTwister(1)) == Dict("A"=>"R");

# a Sudoku with two equal digits in its first row has no solution
@test backtracking_search(SudokuCSP("11" * repeat(".", 79))) === nothing && AC3(SudokuCSP("11" * repeat(".", 79))) == false;

# the arc heuristics break ties by the order of the queue: dom_j_up takes the first arc whose X_j
# has the smallest domain, sat_up the first constraint of the smallest scope
let problem = CSP(["A", "B", "C", "D"], CSPDict(Dict("A"=>[1, 2, 3], "B"=>[1], "C"=>[2], "D"=>[1, 2, 3])),
                    CSPDict(parse_neighbors("A: B C D")), (X, x, Y, y) -> x != y)
    support_pruning(problem);
    local queue = Set{Any}([("A", "B"), ("A", "C"), ("A", "D")]);
    @test dom_j_up(problem, queue) == first(a for a in queue if a[2] in ("B", "C"));
    local c1, c2, c3 = Constraint(("a", "b"), ==), Constraint(("b", "c"), ==), Constraint(("a", "b", "c"), (x, y, z) -> true);
    local to_do = Set{Any}([("a", c3), ("a", c1), ("b", c2)]);
    @test sat_up(to_do) == first(p for p in to_do if length(p[2].scope) == 2);
end

# [Section 6.2.5] splitting a domain of one value leaves it whole in one half, and no values in both
let (d1, d2) = partition_domain(Set([5]))
    @test union(d1, d2) == Set([5]) && isempty(intersect(d1, d2));
end
@test partition_domain(Set{Int64}()) == (Set{Any}(), Set{Any}());
@test domain_splitting(ACSolver(NaryCSP(Dict("a" => Set([4])), Constraint[]))) == Dict("a"=>4);

# a crossword with a single word slot: no word of its length, and a single word that fits
@test ac_solver(Crossword([["_", "_", "_"]], Set(["at"]))) === nothing;
let solution = ac_solver(Crossword([["_", "_", "_"]], Set(["cat"])))
    @test solution == Dict(crossword_cell(0, 0)=>'c', crossword_cell(0, 1)=>'a', crossword_cell(0, 2)=>'t');
end

# a Kakuro of a single cell takes the digit of its clues, and has no solution when they disagree
@test ac_solver(Kakuro([Any["*", [3, ""]], Any[["", 3], "_"]])) == Dict(kakuro_cell(1, 1)=>3);
@test ac_solver(Kakuro([Any["*", [3, ""]], Any[["", 4], "_"]])) === nothing;
@test ac_solver(Kakuro([Any["*", [10, ""]], Any[["", 10], "_"]])) === nothing;

# [Figure 6.2] T W O + T W O = F O U R has no solution with F = 2, since the carry F is 0 or 1
let constraints = aima.two_two_four.constraints, domains = copy(aima.two_two_four.domains)
    domains["F"] = Set([2]);
    @test ac_solver(NaryCSP(domains, constraints)) === nothing;
end
