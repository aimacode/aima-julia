using Test;

using Random;

using aima;

# Exercises new in the 4th edition, chapter 6 (Constraint Satisfaction Problems), by the ids of
# aima-exercises

# a binary CSP with the domains and the neighbors given as dictionaries
binary_csp(vars::AbstractVector, domains::Dict, neighbors::Dict, constraint::Function) =
    CSP(collect(vars), CSPDict(Dict{Any, Any}(v=>collect(domains[v]) for v in vars)),
        CSPDict(Dict{Any, Any}(v=>collect(get(neighbors, v, [])) for v in vars)), constraint);

all_neighbors(vars) = Dict(v=>[w for w in vars if w != v] for v in vars);

# all the complete consistent assignments, by enumeration in the order of the variables (the
# last one changing fastest)
function solutions(problem)
    local vars = problem.vars;
    return [Dict(zip(vars, reverse(values))) for values in Iterators.product((problem.domains[v] for v in reverse(vars))...)
            if aima.goal_test(problem, Dict(zip(vars, reverse(values))))];
end

is_arc_consistent(problem) = all(any(problem.constraints(X, x, Y, y) for y in problem.current_domains[Y])
                                for X in problem.vars for Y in problem.neighbors[X] for x in problem.current_domains[X]);

@testset "ch4e6_ex1" begin
    # 4e/6/MDBS
    local people = ["M", "D", "B", "S", "T", "G"];
    local function constraint(A, a, B, b)
        (a == b) && return false;
        for (X, x) in ((A, a), (B, b))
            if (X == "G" && !(x in (1, 6)))     # the unary constraint, as a constraint
                return false;
            end
        end
        if (Set([A, B]) in (Set(["B", "M"]), Set(["B", "D"]), Set(["S", "T"])))
            return abs(a - b) == 1;
        end
        return true;
    end
    local csp = binary_csp(people, Dict(p=>1:6 for p in people), all_neighbors(people), constraint);
    local solution = backtracking_search(csp);
    @test solution in solutions(csp);
    @test solution["G"] in (1, 6) && abs(solution["S"] - solution["T"]) == 1;
    @test min(solution["M"], solution["D"]) < solution["B"] < max(solution["M"], solution["D"]);
end

@testset "ch4e6_ex2" begin
    # 4e/6/XYAC
    local function constraint(A, a, B, b)
        local x, y = (A == "X") ? (a, b) : (b, a);
        return x < y && x + y > 8;
    end
    local csp = binary_csp(["X", "Y"], Dict("X"=>1:6, "Y"=>[2, 4, 6]), Dict("X"=>["Y"], "Y"=>["X"]), constraint);
    aima.support_pruning(csp);
    aima.revise(csp, "X", "Y", []);
    # what is left of X is exactly the values with a support in Y, and Y is untouched
    @test csp.current_domains["X"] == [x for x in 1:6 if any(constraint("X", x, "Y", y) for y in [2, 4, 6])];
    @test csp.current_domains["Y"] == [2, 4, 6];
end

# A random binary CSP: each pair of variables is constrained with probability density, and each
# constraint forbids a fraction tightness of the value pairs.
function random_csp(rng; n=6, d=3, density=0.5, tightness=0.4)
    local vars = collect(0:(n - 1));
    local allowed = Dict();
    local neighbors = Dict(v=>[] for v in vars);
    for a in vars, b in vars
        if (a < b && rand(rng) < density)
            local pairs = vec([(x, y) for x in 0:(d - 1), y in 0:(d - 1)]);
            local ok = Set(shuffle(rng, pairs)[1:round(Int64, length(pairs) * (1 - tightness))]);
            allowed[(a, b)] = ok;
            allowed[(b, a)] = Set((y, x) for (x, y) in ok);
            push!(neighbors[a], b);
            push!(neighbors[b], a);
        end
    end
    return binary_csp(vars, Dict(v=>0:(d - 1) for v in vars), neighbors, (A, a, B, b) -> (a, b) in allowed[(A, B)]);
end

# the domains left by AC3 with the queue in the given order, nothing if it finds the CSP
# inconsistent (it then stops at once, with domains that depend on the order)
function ac3_domains(problem, arcs)
    problem.current_domains = nothing;
    if (!AC3(problem, queue=collect(arcs)))
        return nothing;
    end
    return Dict(v=>sort(problem.current_domains[v]) for v in problem.vars);
end

@testset "ch4e6_ex3" begin
    # 4e/6/CPTF
    local rng = MersenneTwister(3);
    for _ in 1:50
        local csp = random_csp(rng);
        local arcs = [(X, Y) for X in csp.vars for Y in csp.neighbors[X]];
        local domains = ac3_domains(csp, arcs);
        # (viii) false: any order of the queue gives the same domains, as in the authors' answer
        for _ in 1:3
            shuffle!(rng, arcs);
            @test ac3_domains(csp, arcs) == domains;
        end
        # (vi) true: what forward checking removes after X0 = x, arc consistency removes too
        for x in csp.domains[0]
            csp.current_domains = nothing;
            aima.support_pruning(csp);
            forward_checking(csp, 0, x, Dict(0=>x), []);
            local fc = Dict(v=>Set(csp.current_domains[v]) for v in csp.vars);
            csp.current_domains = nothing;
            aima.support_pruning(csp);
            csp.current_domains[0] = [x];
            if (AC3(csp))
                @test all(issubset(Set(csp.current_domains[v]), fc[v]) for v in csp.vars);
            end
        end
    end
    # (vii) false: on the chain X - Y - Z with X != Y and Y != Z, after X = 1 arc consistency
    # removes 1 from Z (through Y = {2}), forward checking does not
    local chain = binary_csp(["X", "Y", "Z"], Dict("X"=>[1, 2], "Y"=>[1, 2], "Z"=>[1, 2]),
                            Dict("X"=>["Y"], "Y"=>["X", "Z"], "Z"=>["Y"]), aima.different_values_constraint);
    aima.support_pruning(chain);
    forward_checking(chain, "X", 1, Dict("X"=>1), []);
    @test chain.current_domains["Z"] == [1, 2];
    # (i) false: so the CSP is not arc consistent after forward checking
    @test !is_arc_consistent(chain);
    chain.current_domains["X"] = [1];
    AC3(chain);
    @test chain.current_domains["Z"] == [1];
    # (iv) true: two search algorithms can return different solutions
    local colors = binary_csp(["A", "B", "C"], Dict(v=>[1, 2, 3] for v in ["A", "B", "C"]),
                            Dict("A"=>["B"], "B"=>["A"], "C"=>[]), aima.different_values_constraint);
    local found = Set([sort(collect(backtracking_search(colors))),
                        sort(collect(backtracking_search(colors, order_domain_values=aima.least_constraining_values)))]);
    local mc_rng = MersenneTwister(3);
    union!(found, Set(sort(collect(min_conflicts(colors, rng=mc_rng))) for _ in 1:20));
    @test length(found) > 1;
end

# The 4x4 Futoshiki of the figure: X11 < X12, X13 < X23, X14 < X24, X32 < X22, X32 < X42, with
# X34 = 3 and X43 = 2 as unary constraints on the domains.
function futoshiki()
    local cells = [string("X", i, j) for i in 1:4 for j in 1:4];
    local less = Set([("X11", "X12"), ("X13", "X23"), ("X14", "X24"), ("X32", "X22"), ("X32", "X42")]);
    local neighbors = Dict(c=>[d for d in cells if d != c && (d[2] == c[2] || d[3] == c[3])] for c in cells);
    local function constraint(A, a, B, b)
        if ((A[2] == B[2] || A[3] == B[3]) && a == b)
            return false;
        end
        return !((((A, B) in less) && a >= b) || (((B, A) in less) && b >= a));
    end
    local domains = Dict{String, Any}(c=>[1, 2, 3, 4] for c in cells);
    domains["X34"] = [3];
    domains["X43"] = [2];
    return binary_csp(cells, domains, neighbors, constraint);
end

@testset "ch4e6_ex4" begin
    # 4e/6/FUTO
    local csp = futoshiki();
    local solution = backtracking_search(futoshiki(), select_unassigned_variable=aima.minimum_remaining_values,
                                        inference=forward_checking);
    @test aima.goal_test(futoshiki(), solution);
    # (b) the two arcs between X14 and X24 alone keep the values AC3 keeps there
    local only = futoshiki();
    aima.support_pruning(only);
    for _ in 1:2
        aima.revise(only, "X14", "X24", []);
        aima.revise(only, "X24", "X14", []);
    end
    @test AC3(csp) && is_arc_consistent(csp);
    for v in ("X14", "X24")
        @test issubset(Set(csp.current_domains[v]), Set(only.current_domains[v]));
    end
    # (c)-(e) arc consistency keeps the solution and agrees with AC4
    @test all(solution[v] in csp.current_domains[v] for v in csp.vars);
    local other = futoshiki();
    AC4(other);
    @test all(sort(other.current_domains[v]) == sort(csp.current_domains[v]) for v in csp.vars);
end

@testset "ch4e6_ex5" begin
    # 4e/6/ABCT
    local vars = ["A", "B", "C"];
    local triangle(domains) = binary_csp(vars, domains, all_neighbors(vars), aima.different_values_constraint);
    local two() = Dict(v=>[1, 2] for v in vars);
    local csp = triangle(two());
    local consistent = AC3(csp);
    local other = triangle(two());
    @test first(AC4(other)) == consistent;
    @test all(sort(csp.current_domains[v]) == sort(other.current_domains[v]) for v in vars);
    @test is_arc_consistent(csp) == consistent;
    @test (backtracking_search(triangle(two())) !== nothing) == !isempty(solutions(triangle(two())));
    # on another instance, A = 1 makes arc consistency solve the triangle
    csp = triangle(Dict("A"=>[1], "B"=>[1, 2, 3], "C"=>[2, 3]));
    @test AC3(csp);
    @test Dict(v=>csp.current_domains[v] for v in vars) == Dict("A"=>[1], "B"=>[2, 3], "C"=>[2, 3]);
end

@testset "ch4e6_ex7" begin
    # 4e/6/RCSP
    local function effort(ratio, rng)
        local n = 15;
        local csp = random_csp(rng, n=n, d=3, density=min(1, ratio / ((n - 1) / 2)), tightness=0.33);
        backtracking_search(csp);
        return csp.nassigns;
    end
    local rng = MersenneTwister(7);
    local ratios = [0.5, 1, 1.5, 2, 3, 4, 7];
    local work = [sum(effort(r, rng) for _ in 1:20) for r in ratios];
    local peak = argmax(work);
    # the solving effort is low at both ends and peaks in a critical range, as in the authors'
    # answer
    @test 1 < peak < length(ratios);
    @test work[1] < maximum(work) / 2 && work[end] < maximum(work) / 2;
end

# unary constraints as domains: B in {P, R}, C != S, D != Q
restaurant() = binary_csp(["A", "B", "C", "D"],
                        Dict("A"=>["P", "Q", "R", "S"], "B"=>["P", "R"], "C"=>["P", "Q", "R"], "D"=>["P", "R", "S"]),
                        Dict("A"=>["B", "C"], "B"=>["A", "C"], "C"=>["A", "B", "D"], "D"=>["C"]),
                        (A, a, B, b) -> (Set([A, B]) == Set(["A", "C"])) ? (a == b) : (a != b));

@testset "ch4e6_ex8" begin
    # 4e/6/BCTA
    # (b) backtracking in alphabetical order returns the first solution in that order
    local csp = restaurant();
    @test backtracking_search(csp) == solutions(restaurant())[1];
    # (c) forward checking after A = P removes exactly the values that clash with it
    csp = restaurant();
    aima.support_pruning(csp);
    local removals = [];
    forward_checking(csp, "A", "P", Dict("A"=>"P"), removals);
    @test sort([(p.first, p.second) for p in removals]) ==
            sort([(B, b) for B in csp.neighbors["A"] for b in csp.domains[B] if !csp.constraints("A", "P", B, b)]);
    # (d) the conflicts of B are the violated constraints, and min-conflicts takes the fewest
    local current = Dict(v=>"P" for v in ["A", "B", "C", "D"]);
    csp = restaurant();
    for b in csp.domains["B"]
        @test aima.nconflicts(csp, "B", b, current) == count(X -> !csp.constraints("B", b, X, current[X]), csp.neighbors["B"]);
    end
    local best = aima.min_conflicts_value(csp, "B", current, rng=MersenneTwister(8));
    @test aima.nconflicts(csp, "B", best, current) == minimum(aima.nconflicts(csp, "B", b, current) for b in csp.domains["B"]);
end

# Solve a CSP whose graph is a tree once X is removed: for each value of X, keep the values of
# its neighbors consistent with it and solve the rest as a tree.
function cutset_conditioning(problem, X)
    local rest = [v for v in problem.vars if v != X];
    for x in problem.domains[X]
        local domains = Dict(v=>[y for y in problem.domains[v] if !(v in problem.neighbors[X]) || problem.constraints(X, x, v, y)]
                            for v in rest);
        local tree = binary_csp(rest, domains, Dict(v=>[w for w in problem.neighbors[v] if w != X] for v in rest),
                                problem.constraints);
        local assignment = tree_csp_solver(tree);
        if (assignment !== nothing)
            assignment[X] = x;
            return assignment;
        end
    end
    return nothing;
end

@testset "ch4e6_ex9" begin
    # 4e/6/CGCS
    # the variables are named V0..V(n-1), as tree_csp_solver takes names
    local name(i) = string("V", i);
    local cycle_neighbors(n) = Dict(name(i)=>[name(mod(i - 1, n)), name(mod(i + 1, n))] for i in 0:(n - 1));
    local rng = MersenneTwister(9);
    for n in 3:8, d in (2, 3)
        local allowed = Dict();
        for i in 0:(n - 1)
            local ok = Set((a, b) for a in 0:(d - 1) for b in 0:(d - 1) if rand(rng) < 0.6);
            allowed[(name(i), name(mod(i + 1, n)))] = ok;
            allowed[(name(mod(i + 1, n)), name(i))] = Set((b, a) for (a, b) in ok);
        end
        local vars = [name(i) for i in 0:(n - 1)];
        local csp = binary_csp(vars, Dict(v=>0:(d - 1) for v in vars), cycle_neighbors(n),
                                (A, a, B, b) -> (a, b) in allowed[(A, B)]);
        local result = cutset_conditioning(csp, "V0");
        # the same answer as backtracking: a solution exactly when there is one
        @test (result === nothing) == (backtracking_search(csp) === nothing);
        @test result === nothing || aima.goal_test(csp, result);
    end
    # the odd cycle with two colors has no solution, the one with three has
    for (d, expected) in ((2, false), (3, true))
        local vars = [name(i) for i in 0:4];
        local odd = binary_csp(vars, Dict(v=>0:(d - 1) for v in vars), cycle_neighbors(5), aima.different_values_constraint);
        @test (cutset_conditioning(odd, "V0") !== nothing) == expected;
    end
end

# The CSP of the authors' answer with S_{t+1} = Result(S_t, A_t) made binary: Z_t is the pair
# (S_t, A_t), Z_0 starts in the initial state and Z_{T-1} reaches a goal.
function plan_as_csp(problem, states, T)
    local result(state, action) = (action == "NoOp") ? state : aima.get_result(problem, state, action);
    local pairs(t) = [(s, a) for s in states for a in vcat(aima.actions(problem, s), ["NoOp"])
                    if (t > 0 || s == problem.initial) && (t < T - 1 || aima.goal_test(problem, result(s, a)))];
    local function constraint(A, a, B, b)
        if (A > B)
            A, a, B, b = B, b, A, a;
        end
        return b[1] == result(a...);
    end
    local vars = collect(0:(T - 1));
    local neighbors = Dict(t=>[u for u in (t - 1, t + 1) if 0 <= u < T] for t in vars);
    local csp = binary_csp(vars, Dict(t=>pairs(t) for t in vars), neighbors, constraint);
    local solution = backtracking_search(csp, inference=forward_checking);
    return (solution === nothing) ? nothing : [solution[t][2] for t in vars];
end

@testset "ch4e6_ex11" begin
    # 4e/6/SPCS
    # Arad and Bucharest, A and B on the map
    local problem = GraphProblem("A", "B", aima.romania);
    local states = sort(collect(keys(problem.graph.dict)));
    local shortest = length(solution(breadth_first_search(problem)));
    for T in 1:(shortest + 1)
        local plan = plan_as_csp(problem, states, T);
        # a plan of T steps (padded with NoOp) exists exactly from the shortest length on, as in
        # the authors' answer
        @test (plan !== nothing) == (T >= shortest);
        if (plan !== nothing)
            local state = problem.initial;
            for action in plan
                state = (action == "NoOp") ? state : aima.get_result(problem, state, action);
            end
            @test aima.goal_test(problem, state);
            @test count(a -> a != "NoOp", plan) >= shortest;
        end
    end
end
