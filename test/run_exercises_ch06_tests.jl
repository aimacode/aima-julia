using Test;

using Random;

using aima;

# Exercises of chapter 6 (Constraint Satisfaction Problems), by the ids of aima-exercises

australia_neighbors = "SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ";

# a binary CSP with the domains and the neighbors given as dictionaries
binary_csp(vars::AbstractVector, domains::Dict, neighbors::Dict, constraint::Function) =
    CSP(collect(vars), CSPDict(Dict{Any, Any}(v=>collect(domains[v]) for v in vars)),
        CSPDict(Dict{Any, Any}(v=>collect(get(neighbors, v, [])) for v in vars)), constraint);

# the neighbors of a graph given by its edges
function edge_neighbors(vars, edges)
    local neighbors = Dict{Any, Any}(v=>[] for v in vars);
    for (a, b) in edges
        push!(neighbors[a], b);
        push!(neighbors[b], a);
    end
    return neighbors;
end

solves(problem, assignment) = (assignment !== nothing) && aima.goal_test(problem, assignment);

# all the complete assignments that satisfy every constraint, by enumerating the domains
function all_solutions(problem)
    local vars = problem.vars;
    return [Dict(zip(vars, values)) for values in Iterators.product((problem.domains[v] for v in vars)...)
            if aima.goal_test(problem, Dict(zip(vars, values)))];
end

@testset "ch06_ex1" begin
    # 6-Constraint-Satisfaction-Problems/ex_1
    local counts = Dict{Int64, Int64}();
    for k in 2:4
        local colors = ["R", "G", "B", "Y"][1:k];
        local csp = MapColoringCSP(colors, australia_neighbors);
        counts[k] = count(values -> aima.goal_test(csp, Dict(zip(csp.vars, values))),
                            Iterators.product(fill(colors, length(csp.vars))...));
        local solution = backtracking_search(MapColoringCSP(colors, australia_neighbors));
        @test (solution === nothing) == (counts[k] == 0);
    end
    # the mainland is a wheel around SA, and T is free
    @test counts[2] == 0 && counts[3] == 3 * 2 * 3 && counts[4] == 4 * 3 * 2^4 * 4;
end

@testset "ch06_ex2" begin
    # 6-Constraint-Satisfaction-Problems/ex_2
    local attack(n, a, b) = (((xa, ya), (xb, yb)) = (divrem(a - 1, n), divrem(b - 1, n)); Set([abs(xa - xb), abs(ya - yb)]) == Set([1, 2]));
    # k knights on the squares 1..n^2, each knight on a square after the one of the previous knight
    local function knights_csp(n, k)
        local vars = [string("K", i) for i in 1:k];
        local index(v) = parse(Int64, v[2:end]);
        return binary_csp(vars, Dict(v=>1:n^2 for v in vars), Dict(v=>[w for w in vars if w != v] for v in vars),
                        (A, a, B, b) -> ((index(A) < index(B)) ? (a < b) : (a > b)) && !attack(n, a, b));
    end
    for n in 3:4
        # the largest number of non-attacking knights, by brute force over the sets of squares
        local bound = maximum(count_ones(s) for s in 0:(2^(n^2) - 1)
                            if !any(((s >> (a - 1)) & 1 == 1) && ((s >> (b - 1)) & 1 == 1) && attack(n, a, b)
                                    for a in 1:n^2 for b in (a + 1):n^2));
        @test bound == ((n == 3) ? 5 : 8);
        local solution = backtracking_search(knights_csp(n, bound), inference=forward_checking);
        @test solution !== nothing && length(Set(values(solution))) == bound;
        @test !any(attack(n, a, b) for a in values(solution) for b in values(solution));
        @test backtracking_search(knights_csp(n, bound + 1), inference=forward_checking) === nothing;
    end
    # ceil(n^2 / 2) for n >= 3, and all 4 squares for n = 2, as in the community answer
    @test maximum(count_ones(s) for s in 0:15 if !any(((s >> (a - 1)) & 1 == 1) && ((s >> (b - 1)) & 1 == 1) && attack(2, a, b)
                                                    for a in 1:4 for b in (a + 1):4)) == 4;
end

@testset "ch06_ex3" begin
    # 6-Constraint-Satisfaction-Problems/ex_3
    # the word-level crossword: every slot gets a word of its domain, and the crossing letters agree
    local solution = ac_search_solver(aima.csp_crossword);
    @test solution !== nothing;
    local assignment = Dict{Any, Any}(v=>(w isa AbstractSet ? first(w) : w) for (v, w) in solution);
    @test all(assignment[v] in aima.csp_crossword.domains[v] for v in aima.csp_crossword.variables);
    @test all(holds(c, assignment) for c in aima.csp_crossword.constraints);
end

@testset "ch06_ex4" begin
    # 6-Constraint-Satisfaction-Problems/ex_4
    # class scheduling: a class gets a (time, room) pair, the classes of a professor are at
    # different times and two classes never share time and room
    local function schedule_csp(professors::Dict, times, rooms)
        local classes = sort(collect(keys(professors)));
        local slots = [(t, r) for t in times for r in rooms];
        return binary_csp(classes, Dict(c=>slots for c in classes), Dict(c=>[d for d in classes if d != c] for c in classes),
                        (A, a, B, b) -> (a != b) && (professors[A] != professors[B] || a[1] != b[1]));
    end
    local professors = Dict("C1"=>"P1", "C2"=>"P1", "C3"=>"P2", "C4"=>"P2", "C5"=>"P1");
    local problem = schedule_csp(professors, 1:3, ["R1", "R2"]);
    local solution = backtracking_search(problem, inference=forward_checking);
    @test solves(problem, solution);
    @test all(solution[a][1] != solution[b][1] for a in keys(professors) for b in keys(professors)
                if (a != b && professors[a] == professors[b]));
    # 3 classes of P1 in 2 time slots cannot be scheduled
    @test backtracking_search(schedule_csp(professors, 1:2, ["R1", "R2", "R3"]), inference=forward_checking) === nothing;
    # Hamiltonian tour: the position i of the tour holds a city, all different, and consecutive
    # positions (also the last and the first) hold adjacent cities
    local function tour_csp(n, edges)
        local adjacent = Set(vcat(edges, [(b, a) for (a, b) in edges]));
        local vars = collect(1:n);
        local consecutive(i, j) = (abs(i - j) == 1 || abs(i - j) == n - 1);
        return binary_csp(vars, Dict(i=>((i == 1) ? [1] : collect(1:n)) for i in vars), Dict(i=>[j for j in vars if j != i] for i in vars),
                        (i, a, j, b) -> (a != b) && (!consecutive(i, j) || (a, b) in adjacent));
    end
    local prism = [(1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4), (1, 4), (2, 5), (3, 6)];
    local tour = backtracking_search(tour_csp(6, prism), inference=forward_checking);
    @test tour !== nothing && Set(values(tour)) == Set(1:6);
    @test all((tour[i], tour[i % 6 + 1]) in Set(vcat(prism, [(b, a) for (a, b) in prism])) for i in 1:6);
    # a tree has no Hamiltonian tour
    @test backtracking_search(tour_csp(5, [(1, 2), (2, 3), (3, 4), (3, 5)]), inference=forward_checking) === nothing;
end

# the hidden-variable encoding of an n-ary CSP as a binary one: each n-ary constraint becomes a
# variable whose values are the tuples of values that satisfy it, linked to the variables of
# its scope by the equality of the projection; 'different' are binary not-equal constraints
function hidden_variable_csp(domains::Dict, constraints::AbstractVector, different::AbstractVector)
    local scopes = Dict{String, Tuple}();
    local all_domains = Dict{Any, Any}(domains);
    local edges = copy(different);
    for (i, (scope, relation)) in enumerate(constraints)
        local h = string("H", i);
        scopes[h] = scope;
        all_domains[h] = [t for t in Iterators.product((domains[v] for v in scope)...) if relation(t...)];
        append!(edges, [(h, v) for v in scope]);
    end
    local vars = vcat(sort(collect(keys(domains))), sort(collect(keys(scopes))));
    local function constraint(A, a, B, b)
        if (haskey(scopes, A))
            return a[findfirst(==(B), scopes[A])] == b;
        elseif (haskey(scopes, B))
            return b[findfirst(==(A), scopes[B])] == a;
        end
        return a != b;
    end
    return binary_csp(vars, all_domains, edge_neighbors(vars, edges), constraint);
end

@testset "ch06_ex5" begin
    # 6-Constraint-Satisfaction-Problems/ex_5
    local letters = ["T", "W", "O", "F", "U", "R"];
    local domains = Dict{Any, Any}(l=>((l in ("T", "F")) ? collect(1:9) : collect(0:9)) for l in letters);
    for c in ("C1", "C2", "C3")
        domains[c] = [0, 1];
    end
    local columns = [(("O", "R", "C1"), (o, r, c1) -> o + o == r + 10 * c1),
                    (("W", "C1", "U", "C2"), (w, c1, u, c2) -> w + w + c1 == u + 10 * c2),
                    (("T", "C2", "O", "C3"), (t, c2, o, c3) -> t + t + c2 == o + 10 * c3),
                    (("C3", "F"), (c3, f) -> c3 == f)];
    local different = [(a, b) for (i, a) in enumerate(letters) for b in letters[(i + 1):end]];
    local problem = hidden_variable_csp(domains, columns, different);
    local solution = backtracking_search(problem, select_unassigned_variable=minimum_remaining_values,
                                        order_domain_values=least_constraining_values, inference=forward_checking);
    @test solution !== nothing;
    local value(word) = foldl((n, c) -> 10 * n + solution[string(c)], word; init=0);
    @test length(Set(solution[l] for l in letters)) == 6;
    @test value("TWO") + value("TWO") == value("FOUR");
    # the puzzle has 7 solutions, among them 734 + 734 = 1468, as in the community answer
    local solutions = sort([100 * t + 10 * w + o for t in 1:9 for w in 0:9 for o in 0:9 for f in 1:9 for u in 0:9 for r in 0:9
                            if (allunique((t, w, o, f, u, r)) && 2 * (100 * t + 10 * w + o) == 1000 * f + 100 * o + 10 * u + r)]);
    @test solutions == [734, 765, 836, 846, 867, 928, 938] && value("TWO") in solutions;
end

@testset "ch06_ex6" begin
    # 6-Constraint-Satisfaction-Problems/ex_6
    # A + B = C as a binary CSP with the hidden variable of the triples (A, B, C)
    local domains = Dict{Any, Any}("A"=>collect(0:3), "B"=>collect(0:3), "C"=>collect(0:5));
    local sum_constraint = [(("A", "B", "C"), (a, b, c) -> a + b == c)];
    local problem = hidden_variable_csp(domains, sum_constraint, []);
    @test Set(problem.domains["H1"]) == Set((a, b, a + b) for a in 0:3 for b in 0:3 if a + b <= 5);
    # the binary CSP has a solution with A = a, B = b, C = c exactly when a + b = c
    for a in 0:3, b in 0:3, c in 0:5
        local fixed = hidden_variable_csp(Dict{Any, Any}("A"=>[a], "B"=>[b], "C"=>[c]), sum_constraint, []);
        @test (backtracking_search(fixed) !== nothing) == (a + b == c);
    end
end

@testset "ch06_ex7" begin
    # 6-Constraint-Satisfaction-Problems/ex_7
    local zebra = ZebraCSP();
    local solution = backtracking_search(zebra, select_unassigned_variable=minimum_remaining_values, inference=forward_checking);
    @test solves(zebra, solution);
    # the Japanese owns the zebra and the Norwegian drinks water, as in the community answer
    @test solution["Zebra"] == solution["Japanese"] == 5;
    @test solution["Water"] == solution["Norwegian"] == 1 && solution["Blue"] == 2;
    # any other solution differs in some variable, and none exists with any variable changed
    for var in zebra.vars
        local other = ZebraCSP();
        other.domains.dict[var] = [v for v in other.domains.dict[var] if v != solution[var]];
        @test backtracking_search(other, select_unassigned_variable=minimum_remaining_values, inference=forward_checking) === nothing;
    end
end

# a planar map: the cells of an r x c grid are neighbors across their sides and across one
# diagonal, chosen at random, of each 2 x 2 block
function random_planar_map(r::Int64, c::Int64, rng::AbstractRNG)
    local cell(i, j) = string(i, "_", j);
    local edges = [];
    for i in 1:r, j in 1:c
        (j < c) && push!(edges, (cell(i, j), cell(i, j + 1)));
        (i < r) && push!(edges, (cell(i, j), cell(i + 1, j)));
        if (i < r && j < c)
            push!(edges, rand(rng, Bool) ? (cell(i, j), cell(i + 1, j + 1)) : (cell(i, j + 1), cell(i + 1, j)));
        end
    end
    return edge_neighbors([cell(i, j) for i in 1:r for j in 1:c], edges);
end

@testset "ch06_ex10" begin
    # 6-Constraint-Satisfaction-Problems/ex_10
    local rng = MersenneTwister(10);
    for trial in 1:5
        local neighbors = random_planar_map(3, 4, rng);
        local solvers = [p -> backtracking_search(p),
                        p -> backtracking_search(p, inference=forward_checking),
                        p -> backtracking_search(p, select_unassigned_variable=minimum_remaining_values, inference=maintain_arc_consistency)];
        for solver in solvers
            local problem = MapColoringCSP(["R", "G", "B", "Y"], neighbors);
            @test solves(problem, solver(problem));
        end
        local problem = MapColoringCSP(["R", "G", "B", "Y"], neighbors);
        @test solves(problem, min_conflicts(problem, rng=rng));
        # the complete solvers agree on the 3-colorability
        @test length(Set(solver(MapColoringCSP(["R", "G", "B"], neighbors)) === nothing for solver in solvers)) == 1;
    end
end

function australia_with(fixed::Dict)
    local problem = MapColoringCSP(["R", "G", "B"], australia_neighbors);
    support_pruning(problem);
    for (var, color) in fixed
        problem.current_domains[var] = [color];
    end
    return problem;
end

# the domains after the revisions of the arcs in the order of the community answer
function revise_in_order(fixed::Dict)
    local problem = australia_with(fixed);
    for (xi, xj) in (("SA", "WA"), ("SA", "V"), ("NT", "WA"), ("NT", "SA"), ("NSW", "V"), ("NSW", "SA"),
                    ("Q", "SA"), ("Q", "NT"), ("Q", "NSW"))
        aima.revise(problem, xi, xj, []);
    end
    return Dict(v=>join(problem.current_domains[v]) for v in problem.vars);
end

@testset "ch06_ex11" begin
    # 6-Constraint-Satisfaction-Problems/ex_11
    local problem = australia_with(Dict("WA"=>"G", "V"=>"R"));
    @test AC3(problem) == false;
    @test any(isempty(problem.current_domains[v]) for v in problem.vars);
    # as in the community answer: the revisions in the order of the answer empty Q
    @test revise_in_order(Dict("WA"=>"G", "V"=>"R")) == Dict("SA"=>"B", "WA"=>"G", "NT"=>"R", "Q"=>"", "NSW"=>"G", "V"=>"R", "T"=>"RGB");
end

@testset "ch06_ex12" begin
    # 6-Constraint-Satisfaction-Problems/ex_12
    local problem = australia_with(Dict("WA"=>"R", "V"=>"B"));
    @test AC3(problem) == false;
    @test any(isempty(problem.current_domains[v]) for v in problem.vars);
    # as in the community answer: the revisions in the order of the answer empty Q
    @test revise_in_order(Dict("WA"=>"R", "V"=>"B")) == Dict("SA"=>"G", "WA"=>"R", "NT"=>"B", "Q"=>"", "NSW"=>"R", "V"=>"B", "T"=>"RGB");
end

@testset "ch06_ex14" begin
    # 6-Constraint-Satisfaction-Problems/ex_14
    local rng = MersenneTwister(14);
    local outcomes = Set{Bool}();
    for trial in 1:40
        local vars = [string("X", i) for i in 1:6];
        local allowed = Dict{Tuple{String, String}, Set{Tuple{Int64, Int64}}}();
        for (i, a) in enumerate(vars), b in vars[(i + 1):end]
            if (rand(rng) < 0.5)
                local pairs = Set((x, y) for x in 1:4 for y in 1:4 if rand(rng) < 0.3);
                allowed[(a, b)] = pairs;
                allowed[(b, a)] = Set((y, x) for (x, y) in pairs);
            end
        end
        local make() = binary_csp(vars, Dict(v=>1:4 for v in vars), edge_neighbors(vars, [k for k in keys(allowed) if k[1] < k[2]]),
                                (A, a, B, b) -> (a, b) in allowed[(A, B)]);
        local p3, p3b, p4 = make(), make(), make();
        local consistent = AC3(p3);
        @test AC3b(p3b)[1] == consistent && AC4(p4)[1] == consistent;
        push!(outcomes, consistent);
        if (consistent)
            local domains(p) = Dict(v=>Set(p.current_domains[v]) for v in vars);
            @test domains(p3b) == domains(p3) && domains(p4) == domains(p3);
        end
    end
    # both outcomes occur among the random CSPs
    @test outcomes == Set([true, false]);
end

@testset "ch06_ex15" begin
    # 6-Constraint-Satisfaction-Problems/ex_15
    local differ = (A, a, B, b) -> a != b;
    local make() = binary_csp(["A", "B", "C"], Dict("A"=>[1, 2], "B"=>[1, 2], "C"=>[2]), Dict("A"=>["B"], "B"=>["A", "C"], "C"=>["B"]), differ);
    local solution = tree_csp_solver(make());
    @test solves(make(), solution) && solution == Dict("A"=>2, "B"=>1, "C"=>2);
    # from the root to the leaves, each variable taking the first value consistent with its
    # parent, without making the arcs consistent from the leaves first, gets stuck
    local function root_to_leaf(problem)
        local order, parents = topological_sort(problem, problem.vars[1]);
        local assignment = Dict{Any, Any}(order[1]=>first(problem.domains[order[1]]));
        for X in order[2:end]
            local i = findfirst(x -> problem.constraints(parents[X], assignment[parents[X]], X, x), problem.domains[X]);
            if (i === nothing)
                return nothing;
            end
            assignment[X] = problem.domains[X][i];
        end
        return assignment;
    end
    @test root_to_leaf(make()) === nothing;
    # the chain of the community answer, with the domains in its order
    local chain() = binary_csp(["A", "B", "C"], Dict("A"=>[2, 1], "B"=>[1, 2], "C"=>[1]), Dict("A"=>["B"], "B"=>["A", "C"], "C"=>["B"]), differ);
    @test root_to_leaf(chain()) === nothing;
    @test tree_csp_solver(chain()) == Dict("A"=>1, "B"=>2, "C"=>1);    # as in the community answer
end

@testset "ch06_ex16" begin
    # 6-Constraint-Satisfaction-Problems/ex_16
    for seed in 1:2
        local sudoku = SudokuCSP(aima.easy_sudoku_grid);
        local solution = min_conflicts(sudoku, max_steps=300, rng=MersenneTwister(seed));
        if (solution !== nothing)
            @test solves(sudoku, solution);
        end
        local given = [(i, c) for (i, c) in enumerate(collect(aima.easy_sudoku_grid)) if c != '.'];
        # the squares of the grid string, row by row
        local cells = reduce(vcat, aima.sudoku_indices.rows);
        local grid_cell(i) = cells[i];
        if (solution !== nothing)
            @test all(solution[grid_cell(i)] == parse(Int64, c) for (i, c) in given);
        end
        # the given cells have a single value, which min-conflicts never changes
        @test all(sudoku.domains[grid_cell(i)] == [parse(Int64, c)] for (i, c) in given);
        # 32 givens, as in the community answer (the steps taken by min-conflicts depend on the
        # random choices, drawn here by Julia's generator, so the counts of the answer are not
        # ported)
        @test length(given) == 32;
    end
end

# the domino tiling of a set of squares: a square points to the square of its domino, so two
# adjacent squares are consistent when each points to the other or neither does
function domino_csp(squares::AbstractVector)
    local name(s) = string(s[1], ",", s[2]);
    local position = Dict(name(s)=>s for s in squares);
    local directions = Dict("U"=>(-1, 0), "D"=>(1, 0), "L"=>(0, -1), "R"=>(0, 1));
    local target(s, d) = name(position[s] .+ directions[d]);
    local vars = [name(s) for s in squares];
    local domains = Dict(v=>[d for d in sort(collect(keys(directions))) if haskey(position, target(v, d))] for v in vars);
    local neighbors = Dict(v=>[target(v, d) for d in domains[v]] for v in vars);
    return binary_csp(vars, domains, neighbors, (A, a, B, b) -> (target(A, a) == B) == (target(B, b) == A));
end

@testset "ch06_ex20" begin
    # 6-Constraint-Satisfaction-Problems/ex_20
    local board(r, c) = [(i, j) for i in 1:r for j in 1:c];
    local problem = domino_csp(board(2, 5));
    local tiling = backtracking_search(problem, inference=forward_checking);
    @test solves(problem, tiling);
    # the 4 x 4 board without two opposite corners has no tiling
    @test backtracking_search(domino_csp([s for s in board(4, 4) if !(s in ((1, 1), (4, 4)))]), inference=forward_checking) === nothing;
    # an L of 6 squares gives a tree of constraints: 5 arcs, connected, and the tree solver tiles it
    local ell = domino_csp([(1, 1), (2, 1), (3, 1), (4, 1), (4, 2), (4, 3)]);
    @test sum(length(ell.neighbors[v]) for v in ell.vars) == 2 * 5;
    @test length(topological_sort(ell, ell.vars[1])[1]) == 6;
    @test solves(domino_csp([(1, 1), (2, 1), (3, 1), (4, 1), (4, 2), (4, 3)]), tree_csp_solver(ell));
    @test length(all_solutions(domino_csp(board(2, 5)))) == 8;    # as in the community answer
    # as in the community answer: the only tiling of the row of 6 squares, and none of the T of 4
    local six = domino_csp(board(1, 6));
    @test all_solutions(six) == [tree_csp_solver(domino_csp(board(1, 6)))];
    @test tree_csp_solver(domino_csp(board(1, 6))) == Dict(string(1, ",", j)=>(isodd(j) ? "R" : "L") for j in 1:6);
    @test isempty(all_solutions(domino_csp([(1, 1), (1, 2), (1, 3), (2, 2)])));
end

# Backtracking along a fixed order of the variables, chronological or with conflict-directed
# backjumping; return the assignment (or nothing) and the number of values tried.
function ordered_search(neighbors::Dict, order::AbstractVector, colors::AbstractVector, backjump::Bool)
    local tried = Ref(0);
    local assignment = Dict{String, String}();
    local search;
    search = function(i)
        (i > length(order)) && return copy(assignment), Set{String}();
        local var, conflicts = order[i], Set{String}();
        for color in colors
            tried[] = tried[] + 1;
            local culprits = Set(n for n in neighbors[var] if (get(assignment, n, nothing) == color));
            if (!isempty(culprits))
                union!(conflicts, culprits);
                continue;
            end
            assignment[var] = color;
            local result, child = search(i + 1);
            delete!(assignment, var);
            (result !== nothing) && return result, Set{String}();
            # jump back over the variables that are not in the conflict set
            (backjump && !(var in child)) && return nothing, child;
            union!(conflicts, setdiff(child, [var]));
        end
        return nothing, conflicts;
    end
    return first(search(1)), tried[];
end

@testset "ch06_ex8" begin
    # 6-Constraint-Satisfaction-Problems/ex_8
    local neighbors = parse_neighbors("A1: A2 H; A2: A3 H; A3: A4 H; A4: H; H: T; T: F1 F2");
    local order = ["A1", "H", "A4", "F1", "A2", "F2", "A3", "T"];
    local colors = ["R", "G", "B"];
    local jumping, jumping_tried = ordered_search(neighbors, order, colors, true);
    local chronological, chronological_tried = ordered_search(neighbors, order, colors, false);
    for coloring in (jumping, chronological)
        @test coloring !== nothing && length(coloring) == length(neighbors);
        @test all(coloring[a] != coloring[b] for a in keys(neighbors) for b in neighbors[a]);
    end
    @test jumping_tried <= chronological_tried;
end

# whether the graph restricted to 'nodes' has no cycle, by union-find
function is_forest(nodes, edges)
    local parent = Dict(v=>v for v in nodes);
    local find(v) = (parent[v] == v) ? v : find(parent[v]);
    for (a, b) in edges
        if (a in nodes && b in nodes)
            local ra, rb = find(a), find(b);
            (ra == rb) && return false;
            parent[ra] = rb;
        end
    end
    return true;
end

subsets_of_size(v::AbstractVector, k::Int64) =
    (k == 0) ? [eltype(v)[]] : (length(v) < k) ? Vector{eltype(v)}[] :
    vcat([vcat([v[1]], s) for s in subsets_of_size(v[2:end], k - 1)], subsets_of_size(v[2:end], k));

# the smallest cycle cutset, trying every set of k nodes for k = 0, 1, 2, ...: O(n^k) for a cutset of size k
function cycle_cutset(nodes, edges)
    for k in 0:length(nodes), cut in subsets_of_size(sort(collect(nodes)), k)
        is_forest(setdiff(nodes, cut), edges) && return Set(cut);
    end
end

@testset "ch06_ex19" begin
    # 6-Constraint-Satisfaction-Problems/ex_19
    local australia = parse_neighbors(australia_neighbors);
    local graphs = [(Set(keys(australia)), [(a, b) for (a, bs) in australia for b in bs if (a < b)]),
                    (Set(0:4), [(i, j) for i in 0:4 for j in (i + 1):4]),
                    (Set(0:5), [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])];
    for (nodes, edges) in graphs
        local cut = cycle_cutset(nodes, edges);
        @test is_forest(setdiff(nodes, cut), edges);
        # no smaller set of nodes leaves a forest
        @test !any(is_forest(setdiff(nodes, c), edges) for c in subsets_of_size(sort(collect(nodes)), length(cut) - 1));
    end
    @test length(cycle_cutset(graphs[1]...)) == 1;
    @test length(cycle_cutset(graphs[2]...)) == 3;
    @test length(cycle_cutset(graphs[3]...)) == 2;
    # as in the community answer
    @test [length(cycle_cutset(g...)) for g in graphs] == [1, 3, 2];
    @test cycle_cutset(graphs[1]...) == Set(["SA"]);
end
