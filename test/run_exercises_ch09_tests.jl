using Test;

using Random;

using aima;

# Exercises of chapter 9 (Inference in First-Order Logic)

E(s::String) = expr(s);

bound_values(answers, v::Expression) = Set(aima.full_substitute(theta, v) for theta in answers);

# the Expression of the list Cons(x1, Cons(x2, ... Nil))
cons_list(items) = foldr((x, tail) -> Expression("Cons", Expression(string(x)), tail), items; init=Expression("Nil"));

function list_items(e::Expression)
    local items = String[];
    while (e.operator == "Cons")
        push!(items, e.arguments[1].operator);
        e = e.arguments[2];
    end
    @test e == Expression("Nil");
    return items;
end

#=
    Depth-first, left-to-right backward chaining that tries the clauses in the order given, as
    in fol_bc_ask, with a bound on the depth of the proof. It calls found(theta) for each answer,
    and records in 'events' each answer (:answer) and each proof cut at the bound (:cutoff).
=#
function bounded_bc(clauses::AbstractVector, query::Expression, limit::Int64; max_answers::Int64=100)
    local answers = Dict[];
    local events = Symbol[];
    function bc_or(goal::Expression, theta::Dict, depth::Int64, found::Function)
        if (depth > limit)
            push!(events, :cutoff);
            return;
        end
        for rule in clauses
            if (length(answers) >= max_answers)
                return;
            end
            local lhs, rhs = parse_logic_definite_clause(standardize_variables(rule, aima.standardize_variables_counter));
            local theta_prime = unify(rhs, goal, theta);
            if (theta_prime !== nothing)
                bc_and(lhs, theta_prime, depth + 1, found);
            end
        end
    end
    function bc_and(goals::AbstractVector, theta::Dict, depth::Int64, found::Function)
        if (isempty(goals))
            found(theta);
        else
            bc_or(substitute(theta, goals[1]), theta, depth,
                    theta_prime -> bc_and(goals[2:end], theta_prime, depth, found));
        end
    end
    bc_or(query, Dict(), 0, theta -> (push!(answers, theta); push!(events, :answer)));
    return answers, events;
end

#=
    Forward chaining by iterations, as in exercise 23: before each iteration, stop if a fact unifies
    with the query, else add every fact inferred from the facts of the previous iteration. The facts
    may have variables, which are renamed apart. Return the unifier, or nothing after 'iterations'.
=#
function bounded_fc(facts::AbstractVector, rules::AbstractVector, query::Expression, iterations::Int64)
    local known = copy(facts);
    for _ in 0:iterations
        for fact in known
            local theta = unify(query, standardize_variables(fact, aima.standardize_variables_counter), Dict());
            if (theta !== nothing)
                return theta;
            end
        end
        local seen = Set(canonical_clause(f) for f in known);
        local new = Expression[];
        for rule in rules
            local premises, conclusion = parse_logic_definite_clause(standardize_variables(rule, aima.standardize_variables_counter));
            function extend_premises(k::Int64, theta::Dict)
                if (k > length(premises))
                    local q = aima.full_substitute(theta, conclusion);
                    if (!(canonical_clause(q) in seen))
                        push!(seen, canonical_clause(q));
                        push!(new, q);
                    end
                    return;
                end
                for fact in known
                    local theta_prime = unify(aima.full_substitute(theta, premises[k]),
                                            standardize_variables(fact, aima.standardize_variables_counter), copy(theta));
                    if (theta_prime !== nothing)
                        extend_premises(k + 1, theta_prime);
                    end
                end
            end
            extend_premises(1, Dict());
        end
        append!(known, new);
    end
    return nothing;
end

# refute a set of clauses with fol_resolution, using the last clause as the set of support
refute(clauses::AbstractVector; kwargs...) =
    fol_resolution(clauses[1:end-1], associate("&", Tuple(negate_literal(l) for l in disjuncts(clauses[end]))); kwargs...);

function check_unify_pairs(pairs)
    for (a, b, unifiable) in pairs
        local theta = unify(E(a), E(b), Dict());
        @test (theta !== nothing) == unifiable;
        if (theta !== nothing)
            @test aima.full_substitute(theta, E(a)) == aima.full_substitute(theta, E(b));
        end
    end
end

@testset "ch09_ex04" begin
    # 9-Inference-In-First-Order-Logic/ex_4
    check_unify_pairs([("P(A, B, B)", "P(x, y, z)", true), ("Q(y, G(A, B))", "Q(G(x, x), y)", false),
                        ("Older(Father(y), y)", "Older(Father(x), John)", true), ("Knows(Father(y), y)", "Knows(x, x)", false)]);
    local theta = unify(E("Older(Father(y), y)"), E("Older(Father(x), John)"), Dict());
    @test aima.full_substitute(theta, E("x")) == aima.full_substitute(theta, E("y")) == E("John");
    # as in the community answer
    @test unify(E("P(A, B, B)"), E("P(x, y, z)"), Dict()) == Dict(E("x")=>E("A"), E("y")=>E("B"), E("z")=>E("B"));
    @test Dict(v=>aima.full_substitute(theta, v) for v in keys(theta)) == Dict(E("x")=>E("John"), E("y")=>E("John"));
end

@testset "ch09_ex05" begin
    # 9-Inference-In-First-Order-Logic/ex_5
    check_unify_pairs([("P(A, A, B)", "P(x, y, z)", true), ("Q(y, G(A, B))", "Q(G(x, x), y)", false),
                        ("Older(Father(y), y)", "Older(Father(x), Jerry)", true), ("Knows(Father(y), y)", "Knows(x, x)", false)]);
    # as in the community answer: the most general unifiers
    for (a, b, mgu) in (("P(A, A, B)", "P(x, y, z)", Dict("x"=>"A", "y"=>"A", "z"=>"B")),
                        ("Older(Father(y), y)", "Older(Father(x), Jerry)", Dict("x"=>"Jerry", "y"=>"Jerry")))
        local theta = unify(E(a), E(b), Dict());
        @test Dict(string(v)=>string(aima.full_substitute(theta, t)) for (v, t) in theta) == mgu;
    end
end

@testset "ch09_ex06" begin
    # 9-Inference-In-First-Order-Logic/ex_6
    # (a) each argument is a variable, the function of a variable, or the ground term
    local base = E("Employs(Mother(John), Father(Richard))");
    local firsts, seconds = map(E, ["u", "Mother(w)", "Mother(John)"]), map(E, ["v", "Father(z)", "Father(Richard)"]);
    local lattice = Dict((i, j) => Expression("Employs", firsts[i], seconds[j]) for i in 1:3 for j in 1:3);
    for ((i, j), node) in lattice
        @test subsumes(node, base) && unify(node, base, Dict()) !== nothing;
        for (k, l) in ((i + 1, j), (i, j + 1))
            if (haskey(lattice, (k, l)))
                @test subsumes(node, lattice[(k, l)]) && !subsumes(lattice[(k, l)], node);
            end
        end
    end
    # (b) the queries that unify with Employs(IBM, y), including Employs(x, x)
    local everyone = E("Employs(IBM, y)");
    local nodes = map(E, ["Employs(x, y)", "Employs(IBM, y)", "Employs(x, x)", "Employs(IBM, IBM)"]);
    @test all(unify(n, everyone, Dict()) !== nothing for n in nodes);
    for (p, c) in ((1, 2), (1, 3), (2, 4), (3, 4))
        @test subsumes(nodes[p], nodes[c]) && !subsumes(nodes[c], nodes[p]);
    end
    # (c) fetching Employs(x, Father(x)) finds (b) but not (a)
    @test unify(E("Employs(x, Father(x))"), everyone, Dict()) !== nothing;
    @test unify(E("Employs(x, Father(x))"), base, Dict()) === nothing;
    # as in the community answer: Employs(x, Father(x)) unifies with Employs(IBM, y) by {x/IBM,
    # y/Father(IBM)}
    local theta = unify(E("Employs(x, Father(x))"), everyone, Dict());
    @test aima.full_substitute(theta, E("Employs(x, Father(x))")) == E("Employs(IBM, Father(IBM))");
end

# the horses, with the Skolem function G for the parent of every mammal
const HORSE_CLAUSES = map(E, ["Horse(x) ==> Mammal(x)", "Cow(x) ==> Mammal(x)", "Pig(x) ==> Mammal(x)",
                            "(Offspring(x, y) & Horse(y)) ==> Horse(x)", "Horse(Bluebeard)", "Parent(Bluebeard, Charlie)",
                            "Offspring(x, y) ==> Parent(y, x)", "Parent(x, y) ==> Offspring(y, x)",
                            "Mammal(x) ==> Parent(G(x), x)"]);

@testset "ch09_ex07" begin
    # 9-Inference-In-First-Order-Logic/ex_7
    local kb = FirstOrderLogicKnowledgeBase(HORSE_CLAUSES);
    @test !isempty(fol_fc_ask(kb, E("Mammal(Bluebeard)")));
    @test !isempty(fol_fc_ask(kb, E("Horse(Charlie)")));
    @test !isempty(fol_fc_ask(kb, E("Offspring(Charlie, Bluebeard)")));
    @test isempty(fol_fc_ask(kb, E("Cow(Charlie)")));
end

@testset "ch09_ex08" begin
    # 9-Inference-In-First-Order-Logic/ex_8
    @test unify(E("P(x, F(x))"), E("P(q, q)"), Dict()) === nothing;
    local premise = fol_to_conjunctive_normal_form(E("All(x, Exists(y, P(x, y)))"));
    @test premise == E("P(x, F1(x))");
    @test !fol_resolution([premise], E("P(q, q)"));
    # with a Skolem constant in place of the Skolem function the unsound conclusion follows
    @test fol_resolution([E("P(x, Sk0)")], E("P(q, q)"));
end

@testset "ch09_ex09" begin
    # 9-Inference-In-First-Order-Logic/ex_9
    local clauses = map(E, ["P(F(x)) ==> P(x)", "Q(x) ==> P(F(x))", "P(A)", "Q(B)"]);
    local kb = FirstOrderLogicKnowledgeBase(clauses);
    @test !isempty(fol_fc_ask(kb, E("P(B)")));
    @test isempty(fol_fc_ask(kb, E("Q(A)")));
    # depth-first backward chaining goes down P(F(B)), P(F(F(B))), ... before any answer
    local answers, events = bounded_bc(clauses, E("P(B)"), 10);
    @test first(events) == :cutoff;
    @test :answer in events;
    # as in the community answer: forward chaining stops with the facts P(A), Q(B), P(F(B)), P(B)
    local facts = Set(map(E, ["P(A)", "Q(B)"]));
    while (true)
        local new = Set{Expression}();
        for rule in clauses[1:2], fact in facts
            local premise, conclusion = rule.arguments;
            local theta = unify(premise, fact, Dict());
            (theta === nothing) || push!(new, aima.full_substitute(theta, conclusion));
        end
        issubset(new, facts) && break;
        union!(facts, new);
    end
    @test facts == Set(map(E, ["P(A)", "Q(B)", "P(F(B))", "P(B)"]));
end

const LEQ_CLAUSES = map(E, ["Leq(x, x)", "Leq(x, Plus(x, 0))", "Leq(Plus(x, 0), x)", "Leq(Plus(x, y), Plus(y, x))",
                            "~Leq(w, y) | ~Leq(x, z) | Leq(Plus(w, x), Plus(y, z))", "~Leq(x, y) | ~Leq(y, z) | Leq(x, z)"]);

@testset "ch09_ex11" begin
    # 9-Inference-In-First-Order-Logic/ex_11
    @test fol_resolution(vcat(map(E, ["Leq(0, 3)", "Leq(7, 9)"]), LEQ_CLAUSES), E("Leq(7, Plus(3, 9))"), max_clauses=3000);
end

@testset "ch09_ex12" begin
    # 9-Inference-In-First-Order-Logic/ex_12
    @test fol_resolution(vcat(map(E, ["Leq(0, 4)", "Leq(5, 9)"]), LEQ_CLAUSES), E("Leq(5, Plus(4, 9))"), max_clauses=3000);
    # as in the community answer: the three forward-chaining steps
    local steps = [("(Leq(w, y) & Leq(x, z)) ==> Leq(Plus(w, x), Plus(y, z))", ["Leq(N0, N4)", "Leq(N5, N9)"], "Leq(Plus(N0, N5), Plus(N4, N9))"),
                    ("(Leq(x, y) & Leq(y, z)) ==> Leq(x, z)", ["Leq(N5, Plus(N5, N0))", "Leq(Plus(N5, N0), Plus(N0, N5))"], "Leq(N5, Plus(N0, N5))"),
                    ("(Leq(x, y) & Leq(y, z)) ==> Leq(x, z)", ["Leq(N5, Plus(N0, N5))", "Leq(Plus(N0, N5), Plus(N4, N9))"], "Leq(N5, Plus(N4, N9))")];
    for (rule, premises, conclusion) in steps
        local r = E(rule);
        local theta = unify(r.arguments[1], associate("&", Tuple(map(E, premises))), Dict());
        @test aima.full_substitute(theta, r.arguments[2]) == E(conclusion);
    end
    # the premises of the second step are instances of axioms 4 and 6
    @test unify(E("Leq(x, Plus(x, N0))"), E("Leq(N5, Plus(N5, N0))"), Dict()) !== nothing;
    @test unify(E("Leq(Plus(x, y), Plus(y, x))"), E("Leq(Plus(N5, N0), Plus(N0, N5))"), Dict()) !== nothing;
end

@testset "ch09_ex13" begin
    # 9-Inference-In-First-Order-Logic/ex_13
    # Me has no siblings; the father F of that man (Man) is a son of my father (Dad)
    local clauses = map(E, ["Father(Dad, Me)", "Father(F, Man)", "Son(F, Dad)", "Male(Man)",
                            "~Son(x, f) | ~Father(f, y) | Equal(x, y) | Sibling(x, y)", "~Sibling(x, Me)",
                            "~Father(f, c) | ~Male(c) | Son(c, f)"]);
    @test fol_resolution(clauses, E("Son(Man, Me)"), equality=true, max_clauses=3000);
    @test !fol_resolution(clauses[1:end-2], E("Father(Me, Man)"), max_clauses=500);
end

@testset "ch09_ex16" begin
    # 9-Inference-In-First-Order-Logic/ex_16
    local answers, events = bounded_bc(HORSE_CLAUSES, E("Horse(h)"), 7);
    @test :cutoff in events;
    local horses = bound_values(answers, E("h"));
    @test Set(map(E, ["Bluebeard", "Charlie"])) ⊆ horses;
    local kb = FirstOrderLogicKnowledgeBase(HORSE_CLAUSES);
    for h in horses
        @test !isempty(fol_fc_ask(kb, Expression("Horse", h)));
    end
    # as in the community answer: forward chaining finds exactly these two
    @test bound_values(fol_fc_ask(kb, E("Horse(h)")), E("h")) == Set(map(E, ["Bluebeard", "Charlie"]));
end

@testset "ch09_ex17" begin
    # 9-Inference-In-First-Order-Logic/ex_17
    @test bound_values(fol_bc_ask(aima.crime_kb, E("Criminal(x)")), E("x")) == Set([E("West")]);
    @test bound_values(fol_fc_ask(aima.crime_kb, E("Criminal(x)")), E("x")) == Set([E("West")]);
    # as in the community answer: the nonempty values of goals, in order, until the first answer; the
    # backward chaining of fol_bc_ask() is written here with the same steps, lazily, to record them
    local log = Vector{String}[];
    local bc_or, bc_and;
    bc_or = function(goal, theta, k)
        for rule in aima.fetch_rules_for_goal(aima.crime_kb, goal)
            local lhs, rhs = aima.parse_logic_definite_clause(aima.standardize_variables(rule, aima.standardize_variables_counter));
            bc_and(lhs, aima.unify(rhs, goal, theta), k) && return true;
        end
        return false;
    end
    bc_and = function(goals, theta, k)
        (theta === nothing) && return false;
        isempty(goals) && return k(theta);
        push!(log, [replace(string(aima.full_substitute(theta, g)), r"v_\d+" => "_") for g in goals]);
        return bc_or(aima.substitute(theta, goals[1]), theta, t -> bc_and(goals[2:end], t, k));
    end
    @test bc_or(E("Criminal(x)"), Dict(), theta -> true);
    @test log == [["American(x)", "Weapon(_)", "Sells(x, _, _)", "Hostile(_)"],
                    ["Weapon(_)", "Sells(West, _, _)", "Hostile(_)"], ["Missile(_)"],
                    ["Sells(West, M1, _)", "Hostile(_)"], ["Missile(M1)", "Owns(Nono, M1)"],
                    ["Owns(Nono, M1)"], ["Hostile(Nono)"], ["Enemy(Nono, America)"]];
end

const MEMBER_KB = FirstOrderLogicKnowledgeBase(map(E, ["P(x, Cons(x, y))", "P(x, z) ==> P(x, Cons(y, z))"]));

member_answers(q::Expression) = [aima.full_substitute(theta, E("a")) for theta in fol_bc_ask(MEMBER_KB, q)];

@testset "ch09_ex18" begin
    # 9-Inference-In-First-Order-Logic/ex_18
    # as in the community answer: the solutions in order, and none for the empty list
    @test isempty(member_answers(Expression("P", E("a"), cons_list([]))));
    @test member_answers(Expression("P", E("a"), cons_list([2, 1, 3]))) == map(E, ["2", "1", "3"]);
    @test member_answers(Expression("P", E("2"), cons_list(["1", "a", "3"]))) == [E("2")];
end

@testset "ch09_ex19" begin
    # 9-Inference-In-First-Order-Logic/ex_19
    # as in the community answer: the solutions in order, and none for the empty list
    @test isempty(member_answers(Expression("P", E("a"), cons_list([]))));
    @test member_answers(Expression("P", E("a"), cons_list([1, 2, 3]))) == map(E, ["1", "2", "3"]);
    @test member_answers(Expression("P", E("2"), cons_list(["1", "a", "3"]))) == [E("2")];
end

@testset "ch09_ex20" begin
    # 9-Inference-In-First-Order-Logic/ex_20
    local kb = FirstOrderLogicKnowledgeBase(vcat([E("Leq($a, $b)") for a in 1:4 for b in a:4],
                                                map(E, ["Sorted(Nil)", "Sorted(Cons(x, Nil))",
                                                        "(Leq(x, y) & Sorted(Cons(y, r))) ==> Sorted(Cons(x, Cons(y, r)))",
                                                        "Select(x, Cons(x, t), t)", "Select(x, t, r) ==> Select(x, Cons(h, t), Cons(h, r))",
                                                        "Perm(Nil, Nil)", "(Select(x, l, r) & Perm(r, p)) ==> Perm(l, Cons(x, p))",
                                                        "(Perm(l, m) & Sorted(m)) ==> Sort(l, m)"])));
    for items in ([3, 1, 2], [2, 2, 1], [4, 3, 2, 1], [1], Int64[])
        local answers = fol_bc_ask(kb, Expression("Sort", cons_list(items), E("m")));
        @test !isempty(answers);
        @test Set(list_items(aima.full_substitute(theta, E("m"))) for theta in answers) == Set([string.(sort(items))]);
    end
end

# the value of an arithmetic expression of x
function evaluate(e::Expression, x::Float64)
    if (e.operator == "x")
        return x;
    elseif (isempty(e.arguments))
        return parse(Float64, e.operator);
    end
    local a = [evaluate(argument, x) for argument in e.arguments];
    local op = e.operator;
    if (op == "-" && length(a) == 1)
        return -a[1];
    end
    return Dict("+" => +, "-" => -, "*" => *, "/" => /, "^" => ^, "log" => log)[op](a...);
end

@testset "ch09_ex21" begin
    # 9-Inference-In-First-Order-Logic/ex_21
    local x = E("x");
    for s in ["x * x - x", "x ^ 3", "log(x) * x", "(x + 1) / x", "x ^ x", "(x - 2) * (x + 3)", "x / (x * x)"]
        local derivative = differentiate_simplify(E(s), x);
        for point in (0.5, 1.5, 2.0)
            local h = 1e-6;
            local numeric = (evaluate(E(s), point + h) - evaluate(E(s), point - h)) / (2 * h);
            @test isapprox(evaluate(derivative, point), numeric, rtol=1e-5, atol=1e-6);
        end
    end
    # as in the community answer: the derivatives, checked at some points
    for (f, d) in (("x * x - x", (t -> 2 * t - 1)), ("x ^ 3 + 2 * x", (t -> 3 * t^2 + 2)), ("x ^ x", (t -> t * t^(t - 1) + t^t * log(t))),
                    ("log(x * x)", (t -> (2 * t) / t^2)))
        @test all(isapprox(evaluate(differentiate_simplify(E(f), x), t), d(t), rtol=1e-9) for t in (0.5, 1.5, 2.0));
    end
    @test demodulate(E("Equal(x + 0, x)"), E("P(A + 0)")) == E("P(A)");
    @test demodulate(E("Equal(x + 0, x)"), E("P((A + 0) + 0)")) == E("P(A)");
end

@testset "ch09_ex22" begin
    # 9-Inference-In-First-Order-Logic/ex_22
    local successors = [("S", "A"), ("S", "B"), ("A", "C"), ("B", "C"), ("C", "Goal1"), ("A", "Goal1")];
    local kb = FirstOrderLogicKnowledgeBase(vcat([E("Successor($a, $b)") for (a, b) in successors],
                                                map(E, ["Goal(Goal1)", "Goal(x) ==> Solve(x, Cons(x, Nil))",
                                                        "(Successor(x, y) & Solve(y, p)) ==> Solve(x, Cons(x, p))"])));
    local paths = [list_items(aima.full_substitute(theta, E("p"))) for theta in fol_bc_ask(kb, E("Solve(S, p)"))];
    @test length(paths) == 3;
    for path in paths
        @test first(path) == "S" && last(path) == "Goal1";
        @test all((path[k], path[k + 1]) in successors for k in 1:(length(path) - 1));
    end
    # the graph of the community answer: the first path found is S, A, C, G
    local edges = [("S", "A"), ("S", "B"), ("A", "C"), ("B", "C"), ("C", "G"), ("A", "D")];
    local answer_kb = FirstOrderLogicKnowledgeBase(vcat([E("Successor($a, $b)") for (a, b) in edges],
                                                        map(E, ["Goal(G)", "Goal(x) ==> Solve(x, Cons(x, Nil))",
                                                                "(Successor(x, y) & Solve(y, p)) ==> Solve(x, Cons(x, p))"])));
    @test list_items(aima.full_substitute(first(fol_bc_ask(answer_kb, E("Solve(S, p)"))), E("p"))) == ["S", "A", "C", "G"];   # as in the community answer
end

@testset "ch09_ex23" begin
    # 9-Inference-In-First-Order-Logic/ex_23
    local facts, rules = [E("Ancestor(Mother(x), x)")], [E("(Ancestor(x, y) & Ancestor(y, z)) ==> Ancestor(x, z)")];
    local theta = bounded_fc(facts, rules, E("Ancestor(Mother(y), John)"), 3);
    @test theta !== nothing && aima.full_substitute(theta, E("y")) == E("John");
    local theta2 = bounded_fc(facts, rules, E("Ancestor(Mother(Mother(y)), John)"), 3);
    @test theta2 !== nothing && aima.full_substitute(theta2, E("y")) == E("John");
    # the inferred facts are all of the form Ancestor(Mother(...(Mother(x))), x), never with John twice
    @test bounded_fc(facts, rules, E("Ancestor(Mother(John), Mother(Mother(John)))"), 3) === nothing;
    # as in the community answer: (1) at once, (2) and (3) after one iteration, (3) with y unbound
    @test bounded_fc(facts, rules, E("Ancestor(Mother(y), John)"), 0) !== nothing;
    @test bounded_fc(facts, rules, E("Ancestor(Mother(Mother(y)), John)"), 0) === nothing;
    @test aima.full_substitute(bounded_fc(facts, rules, E("Ancestor(Mother(Mother(y)), John)"), 1), E("y")) == E("John");
    @test bounded_fc(facts, rules, E("Ancestor(Mother(Mother(Mother(y))), Mother(y))"), 0) === nothing;
    local theta3 = bounded_fc(facts, rules, E("Ancestor(Mother(Mother(Mother(y))), Mother(y))"), 1);
    @test theta3 !== nothing && is_logic_variable(aima.full_substitute(theta3, E("y")));
end

@testset "ch09_ex24" begin
    # 9-Inference-In-First-Order-Logic/ex_24
    local cnf = fol_to_conjunctive_normal_form(E("Exists(p, All(q, S(p, q) <=> ~S(q, q)))"));
    local clauses = conjuncts(cnf);
    @test length(clauses) == 2;
    @test refute(clauses);
end

@testset "ch09_ex26" begin
    # 9-Inference-In-First-Order-Logic/ex_26
    local resolvents = fol_resolvents(E("P(x) | Q(x)"), E("~P(A) | ~Q(B)"));
    @test length(resolvents) == 2;
    @test canonical_clause(resolvents[1]) != canonical_clause(resolvents[2]);
    # as in the community answer
    @test Set(canonical_clause(r) for r in fol_resolvents(E("P(x) | Q(x)"), E("~P(A) | ~P(B)"))) ==
            Set(canonical_clause(E(c)) for c in ["Q(A) | ~P(B)", "Q(B) | ~P(A)"]);
end

function head_of_argument(animal::String)
    local premise = E("All(x, $animal(x) ==> Animal(x))");
    local conclusion = E("All(h, Exists(x, $animal(x) & HeadOf(h, x)) ==> Exists(y, Animal(y) & HeadOf(h, y)))");
    return conjuncts(fol_to_conjunctive_normal_form(Expression("&", premise, Expression("~", conclusion))));
end

# the clauses of the argument with the variables written v, the Skolem constants Sk and the negations
# without parentheses, the literals of each clause and the clauses sorted, as the community answer
# lists them
function head_clause_strings(animal::String)
    literal(l) = replace(replace((l.operator == "~") ? "~" * string(l.arguments[1]) : string(l), r"\b[a-z]\w*\b" => "v"), r"\b(F|Sk)\d+\b" => "Sk");
    function clause_string(c)
        local literals = sort(map(literal, disjuncts(c)));
        return (length(literals) == 1) ? literals[1] : "(" * join(literals, " | ") * ")";
    end
    return sort(map(clause_string, head_of_argument(animal)));
end

@testset "ch09_ex27" begin
    # 9-Inference-In-First-Order-Logic/ex_27
    local clauses = head_of_argument("Horse");
    @test length(clauses) == 4;
    @test refute(clauses);
    # as in the community answer: one clause for the premise, three for the negated conclusion
    @test head_clause_strings("Horse") == ["(Animal(v) | ~Horse(v))", "(~Animal(v) | ~HeadOf(Sk, v))", "HeadOf(Sk, Sk)", "Horse(Sk)"];
end

@testset "ch09_ex28" begin
    # 9-Inference-In-First-Order-Logic/ex_28
    @test refute(head_of_argument("Sheep"));
    # as in the community answer
    @test head_clause_strings("Sheep") == ["(Animal(v) | ~Sheep(v))", "(~Animal(v) | ~HeadOf(Sk, v))", "HeadOf(Sk, Sk)", "Sheep(Sk)"];
end

@testset "ch09_ex29" begin
    # 9-Inference-In-First-Order-Logic/ex_29
    local a, b = E("All(x, Exists(y, Geq(x, y)))"), E("Exists(y, All(x, Geq(x, y)))");
    # (A) follows from (B)
    @test refute(conjuncts(fol_to_conjunctive_normal_form(Expression("&", b, Expression("~", a)))));
    # (B) does not follow from (A): the Skolem functions do not unify
    @test !refute(conjuncts(fol_to_conjunctive_normal_form(Expression("&", a, Expression("~", b)))), max_clauses=500);
    # as in the community answer: one step with {x/X, y/Y} in (f), the occurs check in (g)
    @test unify(E("Geq(x, Y)"), E("Geq(X, y)"), Dict()) == Dict(E("x")=>E("X"), E("y")=>E("Y"));
    @test unify(E("Geq(x, F(x))"), E("Geq(G(y), y)"), Dict()) === nothing;
end

@testset "ch09_ex10" begin
    # 9-Inference-In-First-Order-Logic/ex_10
    # as in the community answer: one definite clause and 9 ground facts encode any 3-SAT problem
    local facts = vcat([E("Not(T, F)"), E("Not(F, T)")], [E("Or($a, $b, $c)") for a in ("T", "F") for b in ("T", "F") for c in ("T", "F")
                                                            if ((a, b, c) != ("F", "F", "F"))]);
    @test length(facts) == 9;
    # the single definite clause of the answer for a 3-SAT problem over X1, ..., Xn
    function sat_clause(clauses, n)
        literal(l) = (l > 0) ? "x$(l)" : "n$(-l)";
        local body = vcat(["Not(x$i, n$i)" for i in 1:n], ["Or($(literal(a)), $(literal(b)), $(literal(c)))" for (a, b, c) in clauses]);
        return E(join(body, " & ") * " ==> Satisfiable");
    end
    @test !isempty(fol_bc_ask(FirstOrderLogicKnowledgeBase(vcat(facts, [sat_clause([(1, 2, -3), (-1, 2, 3), (-2, -3, 1), (-1, -2, -3)], 3)])), E("Satisfiable")));
    local all_signs = [(s1 * 1, s2 * 2, s3 * 3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)];
    @test isempty(fol_bc_ask(FirstOrderLogicKnowledgeBase(vcat(facts, [sat_clause(all_signs, 3)])), E("Satisfiable")));
end
