using Test;

using Random;

using aima;

# Exercises of chapter 7 (Logical Agents), checked on the propositional logic code

E(s::String) = expr(s);

# all the models over the given symbols, as dictionaries
all_models(symbols::AbstractVector) =
    [Dict(zip(symbols, bits)) for bits in Iterators.product(ntuple(_ -> (true, false), length(symbols))...)];

count_models(s::Expression, symbols::AbstractVector) = count(m -> pl_true(s, model=m) == true, all_models(symbols));

# the number of models of s over the given symbols found by DPLL, blocking each (partial) model found
function count_models_dpll(s::Expression, symbols::AbstractVector)
    local total = 0;
    local sentence = s;
    while (true)
        local model = dpll_satisfiable(sentence);
        if (model == false)
            return total;
        end
        local assigned = [k for k in symbols if haskey(model, k)];
        total = total + 2^(length(symbols) - length(assigned));
        if (isempty(assigned))
            return total;
        end
        local block = associate("|", Tuple(model[k] ? Expression("~", k) : k for k in assigned));
        sentence = Expression("&", sentence, block);
    end
end

satisfiable(s::Expression) = (dpll_satisfiable(s) != false);

# pl_resolution proves the sentence unsatisfiable when it entails a contradiction
unsatisfiable_by_resolution(s::Expression) = pl_resolution(PropositionalKnowledgeBase(s), E("Z & ~Z"));

# a random sentence over the given symbols, of the given depth
function random_sentence(rng::AbstractRNG, symbols::AbstractVector, depth::Int64)
    if (depth == 0 || rand(rng) < 0.2)
        local s = rand(rng, symbols);
        return (rand(rng) < 0.5) ? s : Expression("~", s);
    end
    local op = rand(rng, ["&", "|", "==>", "<=>", "~"]);
    if (op == "~")
        return Expression("~", random_sentence(rng, symbols, depth - 1));
    end
    return Expression(op, random_sentence(rng, symbols, depth - 1), random_sentence(rng, symbols, depth - 1));
end

const ABC = map(E, ["A", "B", "C"]);

# all the models of a sentence over the given symbols (by default its own, in alphabetical order)
models(s::Expression, symbols::AbstractVector=sort(proposition_symbols(s), by=string)) =
    [m for m in all_models(symbols) if pl_true(s, model=m) == true];

# a literal written as in aima-python, e.g. ~A
literal_string(l::Expression) = (l.operator == "~") ? "~" * string(l.arguments[1]) : string(l);

# the literals of the single resolvent of two clauses (the empty set for the empty clause)
function resolvent(a::String, b::String)
    local resolvents = pl_resolve(E(a), E(b));
    @assert length(resolvents) == 1;
    local c = only(resolvents);
    return (c == Expression("FALSE")) ? Set{String}() : Set(map(literal_string, disjuncts(c)));
end

# the clauses of the CNF of a sentence, each as the set of its literals
cnf_clauses(s::Expression) = Set(Set(map(literal_string, disjuncts(c))) for c in conjuncts(to_conjunctive_normal_form(s)));

@testset "ch07_ex01" begin
    # 7-Logical-Agents/ex_1
    local kb = E("(B21 <=> (P22 | P31)) & (B12 <=> (P13 | P22)) & (S12 <=> (W13 | W22)) & (S21 <=> (W22 | W31)) & B21 & ~B12 & S12 & ~S21 & ~(W13 & W22) & ~(W13 & W31) & ~(W22 & W31)");
    # the pits in the three squares and at most one wumpus among them give 32 worlds
    local squares = map(E, ["P13", "P22", "P31", "W13", "W22", "W31"]);
    @test count_models(E("~(W13 & W22) & ~(W13 & W31) & ~(W22 & W31)"), squares) == 32;
    @test tt_entails(kb, E("~P22")) && tt_entails(kb, E("W13"));
    # resolution on the knowledge base with the percepts already applied to the biconditionals
    local known = PropositionalKnowledgeBase(E("(P22 | P31) & ~P13 & ~P22 & (W13 | W22) & ~W22 & ~W31"));
    @test tt_entails(kb, associate("&", Tuple(known.clauses)));
    @test pl_resolution(known, E("~P22")) && pl_resolution(known, E("W13"));
    @test !tt_entails(kb, E("P13")) && !pl_resolution(known, E("P13"));
    # as in the community answer: alpha_2 holds in 16 worlds, alpha_3 in 8, the KB in one (a pit
    # in [3, 1] only, the wumpus in [1, 3])
    local worlds = models(E("~(W13 & W22) & ~(W13 & W31) & ~(W22 & W31)"), squares);
    @test count(m -> pl_true(E("~P22"), model=m), worlds) == 16;
    @test count(m -> pl_true(E("W13"), model=m), worlds) == 8;
    local folded = E("(P22 | P31) & ~(P13 | P22) & (W13 | W22) & ~(W22 | W31) & ~(W13 & W22) & ~(W13 & W31) & ~(W22 & W31)");
    @test [Set(string(k) for (k, v) in m if v) for m in worlds if pl_true(folded, model=m)] == [Set(["P31", "W13"])];
end

@testset "ch07_ex02" begin
    # 7-Logical-Agents/ex_2
    local kb = E("(Mythical ==> Immortal) & (~Mythical ==> (~Immortal & Mammal)) & ((Immortal | Mammal) ==> Horned) & (Horned ==> Magical)");
    for (q, expected) in (("Mythical", false), ("Magical", true), ("Horned", true))
        @test tt_entails(kb, E(q)) == expected;
        @test pl_resolution(PropositionalKnowledgeBase(kb), E(q)) == expected;
    end
end

@testset "ch07_ex03" begin
    # 7-Logical-Agents/ex_3
    local sentences = map(E, ["A | B", "A & B", "A ==> B", "(A | B) & (~A | C)", "A <=> B", "A | ~A", "(A & ~A) | B"]);
    # every partial model: each symbol true, false or unassigned
    local partials = [Dict(k => v for (k, v) in zip(ABC, values) if (v !== nothing))
                        for values in Iterators.product(ntuple(_ -> (true, false, nothing), 3)...)];
    for s in sentences, m in partials
        local value = pl_true(s, model=m);
        local completions = [pl_true(s, model=merge(c, m)) for c in all_models(ABC)];
        if (value !== nothing)
            @test all(completions .== value);
        end
    end
    # a valid sentence whose value the linear-time algorithm does not detect in the empty model
    @test pl_true(E("A | ~A")) === nothing && tt_true(E("A | ~A"));
end

# the twelve claims of exercises 4 and 5: (kind, left, right, expected)
function check_claims(claims)
    for (kind, a, b, expected) in claims
        if (kind == :entails)
            local verdict = tt_entails(a, b);
            @test verdict == expected;
            if (a != Expression("TRUE") && a != Expression("FALSE") && b != Expression("TRUE") && b != Expression("FALSE"))
                @test pl_resolution(PropositionalKnowledgeBase(a), b) == verdict;
            end
        elseif (kind == :equivalent)
            @test tt_true(Expression("<=>", a, b)) == expected;
            @test (pl_resolution(PropositionalKnowledgeBase(a), b) && pl_resolution(PropositionalKnowledgeBase(b), a)) == expected;
        elseif (kind == :satisfiable)
            @test satisfiable(a) == expected;
            @test !unsatisfiable_by_resolution(a) == expected;
            @test (count_models(a, ABC) > 0) == expected;
        elseif (kind == :same_count)
            @test (count_models(a, ABC) == count_models(b, ABC)) == expected;
            @test (count_models_dpll(a, ABC) == count_models_dpll(b, ABC)) == expected;
        end
    end
end

@testset "ch07_ex04" begin
    # 7-Logical-Agents/ex_4
    check_claims([(:entails, Expression("FALSE"), Expression("TRUE"), true),
                (:entails, Expression("TRUE"), Expression("FALSE"), false),
                (:entails, E("A & B"), E("A <=> B"), true),
                (:entails, E("A <=> B"), E("A | B"), false),
                (:entails, E("A <=> B"), E("~A | B"), true),
                (:entails, E("(A & B) ==> C"), E("(A ==> C) | (B ==> C)"), true),
                (:equivalent, E("C | (~A & ~B)"), E("(A ==> C) & (B ==> C)"), true),
                (:entails, E("(A | B) & (~C | ~D | E)"), E("A | B"), true),
                (:entails, E("(A | B) & (~C | ~D | E)"), E("(A | B) & (~D | E)"), false),
                (:satisfiable, E("(A | B) & ~(A ==> B)"), nothing, true),
                (:satisfiable, E("(A <=> B) & (~A | B)"), nothing, true),
                (:same_count, E("(A <=> B) <=> C"), E("A <=> B"), true)]);
end

@testset "ch07_ex05" begin
    # 7-Logical-Agents/ex_5
    check_claims([(:entails, Expression("FALSE"), Expression("TRUE"), true),
                (:entails, Expression("TRUE"), Expression("FALSE"), false),
                (:entails, E("A & B"), E("A <=> B"), true),
                (:entails, E("A <=> B"), E("A | B"), false),
                (:entails, E("A <=> B"), E("~A | B"), true),
                (:entails, E("(A | B) & (~C | ~D | E)"), E("(A | B | C) & ((B & C & D) ==> E)"), true),
                (:entails, E("(A | B) & (~C | ~D | E)"), E("(A | B) & (~D | E)"), false),
                (:satisfiable, E("(A | B) & ~(A ==> B)"), nothing, true),
                (:entails, E("(A & B) ==> C"), E("(A ==> C) | (B ==> C)"), true),
                (:equivalent, E("C | (~A & ~B)"), E("(A ==> C) & (B ==> C)"), true),
                (:satisfiable, E("(A <=> B) & (~A | B)"), nothing, true),
                (:same_count, E("(A <=> B) <=> C"), E("A <=> B"), true)]);
end

@testset "ch07_ex06" begin
    # 7-Logical-Agents/ex_6
    local rng = MersenneTwister(7);
    for _ in 1:60
        local a, b = random_sentence(rng, ABC, 3), random_sentence(rng, ABC, 3);
        local entails = tt_entails(a, b);
        @test entails == tt_true(Expression("==>", a, b));
        @test entails == !satisfiable(Expression("&", a, Expression("~", b)));
        @test tt_true(a) == tt_entails(Expression("TRUE"), a);
        @test tt_entails(Expression("FALSE"), a);
        @test (tt_entails(a, b) && tt_entails(b, a)) == tt_true(Expression("<=>", a, b));
    end
end

@testset "ch07_ex07" begin
    # 7-Logical-Agents/ex_7
    local rng = MersenneTwister(77);
    for _ in 1:60
        local a, b, c = (random_sentence(rng, ABC, 2) for _ in 1:3);
        if (tt_entails(a, c) || tt_entails(b, c))
            @test tt_entails(Expression("&", a, b), c);
        end
    end
    # counterexample to the second assertion: A & B entails A & B, but neither A nor B does
    @test tt_entails(E("A & B"), E("A & B")) && !tt_entails(E("A"), E("A & B")) && !tt_entails(E("B"), E("A & B"));
    # counterexample to the third assertion: A | B entails A | B, but neither A nor B
    @test tt_entails(E("A | B"), E("A | B")) && !tt_entails(E("A | B"), E("A")) && !tt_entails(E("A | B"), E("B"));
end

@testset "ch07_ex08" begin
    # 7-Logical-Agents/ex_8
    local rng = MersenneTwister(88);
    for _ in 1:60
        local a, b, c = (random_sentence(rng, ABC, 2) for _ in 1:3);
        if (tt_entails(a, c) || tt_entails(b, c))
            @test tt_entails(Expression("&", a, b), c);
        end
        if (tt_entails(a, Expression("&", b, c)))
            @test tt_entails(a, b) && tt_entails(a, c);
        end
    end
    @test tt_entails(E("A | B"), E("A | B")) && !tt_entails(E("A | B"), E("A")) && !tt_entails(E("A | B"), E("B"));
end

@testset "ch07_ex09" begin
    # 7-Logical-Agents/ex_9
    local symbols = map(E, ["A", "B", "C", "D"]);
    local sentences = map(E, ["B | C", "~A | ~B | ~C | ~D", "(A ==> B) & A & ~B & C & D"]);
    local counts = [count_models(s, symbols) for s in sentences];
    @test counts == [count_models_dpll(s, symbols) for s in sentences];
    @test counts == [12, 15, 0];
end

@testset "ch07_ex11" begin
    # 7-Logical-Agents/ex_11
    local equivalences = [("A & B", "B & A"), ("A | B", "B | A"), ("(A & B) & C", "A & (B & C)"),
                        ("(A | B) | C", "A | (B | C)"), ("~(~A)", "A"), ("A ==> B", "~B ==> ~A"),
                        ("A ==> B", "~A | B"), ("A <=> B", "(A ==> B) & (B ==> A)"), ("~(A & B)", "~A | ~B"),
                        ("~(A | B)", "~A & ~B"), ("A & (B | C)", "(A & B) | (A & C)"), ("A | (B & C)", "(A | B) & (A | C)")];
    for (l, r) in equivalences
        @test tt_true(Expression("<=>", E(l), E(r)));
    end
    # as in the community answer: the truth table of the distributivity of & over |
    local rows_in_order = [(a, b, c) for a in (true, false) for b in (true, false) for c in (true, false)];
    local left = [pl_true(E("A & (B | C)"), model=Dict(zip(ABC, r))) for r in rows_in_order];
    local right = [pl_true(E("(A & B) | (A & C)"), model=Dict(zip(ABC, r))) for r in rows_in_order];
    @test left == right == [true, true, true, false, false, false, false, false];
end

# classify each sentence as :valid, :unsatisfiable or :neither, by truth tables and by DPLL
function classify(sentences::AbstractVector)
    local classes = Symbol[];
    for s in sentences
        local valid = tt_true(s);
        local sat = satisfiable(s);
        @test valid == !satisfiable(Expression("~", s));
        @test !valid || sat;
        push!(classes, valid ? :valid : (sat ? :neither : :unsatisfiable));
    end
    return classes;
end

@testset "ch07_ex12" begin
    # 7-Logical-Agents/ex_12
    local sentences = map(E, ["Smoke ==> Smoke", "Smoke ==> Fire", "(Smoke ==> Fire) ==> (~Smoke ==> ~Fire)",
                            "Smoke | Fire | ~Fire", "((Smoke & Heat) ==> Fire) <=> ((Smoke ==> Fire) | (Heat ==> Fire))",
                            "(Smoke ==> Fire) ==> ((Smoke & Heat) ==> Fire)", "Big | Dumb | (Big ==> Dumb)"]);
    @test classify(sentences) == [:valid, :neither, :neither, :valid, :valid, :valid, :valid];
end

@testset "ch07_ex13" begin
    # 7-Logical-Agents/ex_13
    local sentences = map(E, ["Smoke ==> Smoke", "Smoke ==> Fire", "(Smoke ==> Fire) ==> (~Smoke ==> ~Fire)",
                            "Smoke | Fire | ~Fire", "((Smoke & Heat) ==> Fire) <=> ((Smoke ==> Fire) | (Heat ==> Fire))",
                            "Big | Dumb | (Big ==> Dumb)", "(Big & Dumb) | ~Dumb"]);
    @test classify(sentences) == [:valid, :neither, :neither, :valid, :valid, :valid, :neither];
    # as in the community answer: the number of rows in which each sentence is true
    @test [(length(models(s)), 2^length(proposition_symbols(s))) for s in sentences] ==
            [(2, 2), (3, 4), (3, 4), (4, 4), (8, 8), (4, 4), (3, 4)];
end

const S1_S6_EX25 = map(E, ["A <=> (B | E)", "E ==> D", "(C & F) ==> ~B", "E ==> B", "B ==> F", "B ==> C"]);

const S1_S6_EX26 = map(E, ["A <=> (C | E)", "E ==> D", "(B & F) ==> ~C", "E ==> C", "C ==> F", "C ==> B"]);

@testset "ch07_ex15" begin
    # 7-Logical-Agents/ex_15
    local kb = PropositionalKnowledgeBase();
    for s in S1_S6_EX25
        tell(kb, s);
    end
    @test pl_resolution(kb, E("~A & ~B"));
    @test tt_entails(associate("&", Tuple(S1_S6_EX25)), E("~A & ~B"));
    # as in the community answer: the clauses and the resolution steps
    @test cnf_clauses(associate("&", Tuple(S1_S6_EX25))) ==
            Set(Set(c) for c in [["~A", "B", "E"], ["~B", "A"], ["~E", "A"], ["~E", "D"], ["~C", "~F", "~B"],
                                ["~E", "B"], ["~B", "F"], ["~B", "C"]]);
    @test resolvent("~B | F", "~C | ~F | ~B") == Set(["~B", "~C"]);
    @test resolvent("~B | ~C", "~B | C") == Set(["~B"]);
    @test resolvent("~B", "~E | B") == Set(["~E"]);
    @test resolvent("~A | B | E", "~B") == Set(["~A", "E"]);
    @test resolvent("~A | E", "~E") == Set(["~A"]);
    @test resolvent("A | B", "~A") == Set(["B"]);
    @test resolvent("B", "~B") == Set{String}();
end

@testset "ch07_ex16" begin
    # 7-Logical-Agents/ex_16
    for m in 1:3, n in 1:3
        local ps = [Expression("P$i") for i in 1:m];
        local qs = [Expression("Q$i") for i in 1:n];
        local clause = associate("|", Tuple(vcat([Expression("~", p) for p in ps], qs)));
        local implication = Expression("==>", associate("&", Tuple(ps)), associate("|", Tuple(qs)));
        @test tt_true(Expression("<=>", clause, implication));
    end
end

@testset "ch07_ex17" begin
    # 7-Logical-Agents/ex_17
    local reference = E("R ==> (E <=> C)");
    local candidates = map(E, ["(R & E) <=> C", "R ==> (E <=> C)", "R ==> ((C ==> E) | ~E)"]);
    @test [tt_true(Expression("<=>", c, reference)) for c in candidates] == [false, true, false];
end

# all the solutions of the chain of implications X1 ==> X2 ==> ... ==> Xn, by backtracking that
# assigns the variables in order, false before true, and goes on after each solution
function chain_all_solutions(n::Int64)
    local xs = [Expression("X$i") for i in 1:n];
    local clauses = [E("~X$i | X$(i + 1)") for i in 1:(n - 1)];
    local solutions = Dict[];
    function backtrack(model::Dict, i::Int64)
        if (any(pl_true(c, model=model) == false for c in clauses))
            return;
        elseif (i > n)
            push!(solutions, copy(model));
            return;
        end
        for value in (false, true)
            model[xs[i]] = value;
            backtrack(model, i + 1);
            delete!(model, xs[i]);
        end
    end
    backtrack(Dict(), 1);
    return xs, associate("&", Tuple(clauses)), solutions;
end

@testset "ch07_ex18" begin
    # 7-Logical-Agents/ex_18
    local xs, sentence, solutions = chain_all_solutions(5);
    @test count_models(sentence, xs) == 6;
    @test Set(solutions) == Set(m for m in all_models(xs) if pl_true(sentence, model=m) == true);
end

@testset "ch07_ex19" begin
    # 7-Logical-Agents/ex_19
    local xs, sentence, solutions = chain_all_solutions(4);
    @test count_models(sentence, xs) == 5;
    @test length(solutions) == 5;
    @test Set(solutions) == Set(m for m in all_models(xs) if pl_true(sentence, model=m) == true);
end

@testset "ch07_ex20" begin
    # 7-Logical-Agents/ex_20
    # the eight 3-literal clauses over A, B, C: each rules out one model
    local clauses = [associate("|", Tuple(s ? x : Expression("~", x) for (x, s) in zip(ABC, signs)))
                    for signs in Iterators.product((true, false), (true, false), (true, false))][:];
    for k in 1:8, combination in Iterators.filter(c -> length(c) == k, [[clauses[i] for i in 1:8 if ((mask >> (i - 1)) & 1 == 1)]
                                                                            for mask in 1:255])
        @test satisfiable(associate("&", Tuple(combination))) == (k < 8);
        # as in the community answer: seven clauses leave exactly one model
        if (k == 7)
            @test length(models(associate("&", Tuple(combination)), ABC)) == 1;
        end
    end
    # any five clauses of three distinct symbols out of four
    local symbols = map(E, ["A", "B", "C", "D"]);
    local rng = MersenneTwister(20);
    for _ in 1:100
        local five = [associate("|", Tuple((rand(rng) < 0.5) ? x : Expression("~", x) for x in shuffle(rng, symbols)[1:3])) for _ in 1:5];
        @test satisfiable(associate("&", Tuple(five)));
    end
end

@testset "ch07_ex21" begin
    # 7-Logical-Agents/ex_21
    local sentence = E("(A | B) & (~A | C) & (~B | D) & (~C | G) & (~D | G)");
    @test pl_resolution(PropositionalKnowledgeBase(sentence), E("G"));
    @test tt_entails(sentence, E("G"));
    # as in the community answer: the resolution chain
    @test resolvent("A | B", "~A | C") == Set(["B", "C"]);
    @test resolvent("B | C", "~B | D") == Set(["C", "D"]);
    @test resolvent("C | D", "~C | G") == Set(["D", "G"]);
    @test resolvent("D | G", "~D | G") == Set(["G"]);
    @test resolvent("G", "~G") == Set{String}();
    # and 2 n^2 + 1 semantically distinct clauses of two literals on n symbols
    for n in 1:3
        local names = [Expression("X$i") for i in 1:n];
        local literals = vcat(names, [Expression("~", x) for x in names]);
        local tables = Set([pl_true(Expression("|", a, b), model=m) for m in all_models(names)] for a in literals for b in literals);
        @test length(tables) == 2 * n * n + 1;
    end
end

@testset "ch07_ex23" begin
    # 7-Logical-Agents/ex_23
    local lhs, rhs = E("(Food ==> Party) | (Drinks ==> Party)"), E("(Food & Drinks) ==> Party");
    local sentence = Expression("==>", lhs, rhs);
    @test tt_true(sentence) && satisfiable(sentence) && !satisfiable(Expression("~", sentence));
    local cnf_lhs, cnf_rhs = to_conjunctive_normal_form(lhs), to_conjunctive_normal_form(rhs);
    @test tt_true(Expression("<=>", lhs, cnf_lhs)) && tt_true(Expression("<=>", rhs, cnf_rhs));
    # both sides have the same CNF, up to the order of the literals
    @test Set(disjuncts(cnf_lhs)) == Set(disjuncts(cnf_rhs));
    @test pl_resolution(PropositionalKnowledgeBase(), sentence);
end

# disjunctive normal form: a vector of conjunctions, each a vector of literals
function dnf_terms(e::Expression)
    if (e.operator == "|")
        return reduce(vcat, map(dnf_terms, e.arguments));
    elseif (e.operator == "&")
        local terms = [Expression[]];
        for argument in e.arguments
            terms = [vcat(t, u) for t in terms for u in dnf_terms(argument)];
        end
        return terms;
    end
    return [[e]];
end

to_dnf(e::Expression) = dnf_terms(move_not_inwards(eliminate_implications(e)));

dnf_expression(terms) = associate("|", Tuple(associate("&", Tuple(t)) for t in terms));

# a DNF sentence is satisfiable if some conjunction has no complementary literals
dnf_satisfiable(terms) = any(t -> !any(Expression("~", l) in t for l in t), terms);

@testset "ch07_ex24" begin
    # 7-Logical-Agents/ex_24
    local sentence = E("(A ==> B) & (B ==> C) & (C ==> ~A)");
    local terms = to_dnf(sentence);
    @test tt_true(Expression("<=>", sentence, dnf_expression(terms)));
    @test dnf_satisfiable(terms) == satisfiable(sentence) == true;
    local contradiction = E("(A ==> B) & (B ==> ~A) & A");
    @test tt_true(Expression("<=>", contradiction, dnf_expression(to_dnf(contradiction))));
    @test dnf_satisfiable(to_dnf(contradiction)) == satisfiable(contradiction) == false;
    # as in the community answer: 8 terms, 4 of them consistent, the first one A false, B and C
    # true, and 3 models, all with A false
    local consistent = [t for t in terms if !any(Expression("~", l) in t for l in t)];
    @test length(terms) == 8 && length(consistent) == 4;
    @test Set(map(literal_string, first(consistent))) == Set(["~A", "B", "C"]);
    @test length(models(sentence)) == 3 && all(m -> !m[E("A")], models(sentence));
end

function check_clausal_form(sentences::AbstractVector)
    local conjunction = associate("&", Tuple(sentences));
    local cnf = to_conjunctive_normal_form(conjunction);
    @test tt_true(Expression("<=>", conjunction, cnf));
    local model = dpll_satisfiable(cnf);
    @test model != false;
    # the symbols left out of the model can take any value
    local full = merge(Dict(s => false for s in proposition_symbols(conjunction)), model);
    @test all(pl_true(s, model=full) == true for s in sentences);
end

@testset "ch07_ex25" begin
    # 7-Logical-Agents/ex_25
    check_clausal_form(S1_S6_EX25);
    # as in the community answer: 8 clauses, every model has A, B, E false, and DPLL finds
    # A = B = E = false, D = true
    local kb = associate("&", Tuple(S1_S6_EX25));
    @test length(conjuncts(to_conjunctive_normal_form(kb))) == 8;
    @test tt_entails(kb, E("~A & ~B & ~E"));
    local model = dpll_satisfiable(kb);
    @test all(model[E(x)] === false for x in ("A", "B", "E")) && model[E("D")] === true;
end

@testset "ch07_ex26" begin
    # 7-Logical-Agents/ex_26
    check_clausal_form(S1_S6_EX26);
    # as in the community answer: the calls of DPLL, branching on the symbols in alphabetical order; the
    # recursion of aima.dpll() is written here with the same steps, to record the model of each call
    local sentence = associate("&", Tuple(S1_S6_EX26));
    local clauses = conjuncts(to_conjunctive_normal_form(sentence));
    local calls = String[];
    local recorded;
    recorded = function(symbols, model)
        push!(calls, join([(v ? "" : "~") * string(k) for (k, v) in sort(collect(model), by=kv -> string(kv[1]))]));
        local unknown = Expression[];
        for c in clauses
            local val = aima.pl_true(c, model=model);
            (val == false) && return false;
            (val != true) && push!(unknown, c);
        end
        isempty(unknown) && return model;
        local P, value = aima.find_pure_symbol(symbols, unknown);
        (P === nothing) && ((P, value) = aima.find_unit_clause(clauses, model));
        (P !== nothing) && return recorded(aima.removeall(symbols, P), aima.extend(model, P, value));
        P, value = aima.no_branching_heuristic(symbols, unknown);
        local result = recorded(aima.removeall(symbols, P), aima.extend(model, P, value));
        return (result isa Dict) ? result : recorded(aima.removeall(symbols, P), aima.extend(model, P, !value));
    end
    local symbols = sort(proposition_symbols(sentence), by=string);
    local model = recorded(symbols, Dict());
    @test calls == ["", "D", "AD", "ABD", "ABCD", "ABCD~F", "AB~CD", "AB~CDE", "A~BD", "A~BDF",
                    "A~B~CDF", "A~B~CDEF", "~AD", "~AD~E", "~A~CD~E"];
    @test model == Dict(E("A")=>false, E("C")=>false, E("D")=>true, E("E")=>false);
    # and the library reaches the same model
    @test aima.dpll(clauses, symbols, Dict()) == model;
end

# a random k-CNF sentence with m clauses over n symbols, each clause of k distinct symbols
function random_kcnf(rng::AbstractRNG, k::Int64, n::Int64, m::Int64)
    local symbols = [Expression("X$i") for i in 1:n];
    return associate("&", Tuple(associate("|", Tuple((rand(rng) < 0.5) ? x : Expression("~", x) for x in shuffle(rng, symbols)[1:k]))
                                for _ in 1:m));
end

@testset "ch07_ex27" begin
    # 7-Logical-Agents/ex_27
    local rng = MersenneTwister(27);
    local n, m, trials = 5, 25, 30;
    local sat3 = count(_ -> satisfiable(random_kcnf(rng, 3, n, m)), 1:trials);
    local sat4 = count(_ -> satisfiable(random_kcnf(rng, 4, n, m)), 1:trials);
    @test sat4 >= sat3;
end

# the CNF sentence that exactly k of the symbols are true: no k + 1 of them are all true, and
# no n - k + 1 of them are all false
function exactly(k::Int64, symbols::AbstractVector)
    local n = length(symbols);
    local subsets(r) = [[symbols[i] for i in 1:n if ((mask >> (i - 1)) & 1 == 1)] for mask in 0:(2^n - 1) if (count_ones(mask) == r)];
    local clauses = Expression[];
    if (k < n)
        append!(clauses, [associate("|", Tuple(Expression("~", x) for x in s)) for s in subsets(k + 1)]);
    end
    if (k > 0)
        append!(clauses, [associate("|", Tuple(s)) for s in subsets(n - k + 1)]);
    end
    return associate("&", Tuple(clauses));
end

@testset "ch07_ex28" begin
    # 7-Logical-Agents/ex_28
    for n in 1:5, k in 0:n
        local symbols = [Expression("X$i") for i in 1:n];
        @test count_models(exactly(k, symbols), symbols) == binomial(n, k);
    end
    # C(n, k + 1) + C(n, k - 1) clauses: 4 for a corner showing 2, at most 112 for 8 neighbours,
    # as in the community answer
    @test length(conjuncts(exactly(2, [Expression("X$i") for i in 1:3]))) == 4;
    local clause_counts = [length(conjuncts(exactly(k, [Expression("X$i") for i in 1:8]))) for k in 0:8];
    @test maximum(clause_counts) == clause_counts[5] == 112;
    # a row of five squares: [1] shows 1, so [2] has a mine, and [3] shows 1, so [4] is safe
    local x = [Expression("X$i") for i in 1:5];
    local kb = Expression("&", Expression("~", x[1]), Expression("~", x[3]), exactly(1, [x[2]]), exactly(1, [x[2], x[4]]));
    @test !satisfiable(Expression("&", kb, x[4]));
    @test !satisfiable(Expression("&", kb, Expression("~", x[2])));
    # nothing is known of [5]
    @test satisfiable(Expression("&", kb, x[5])) && satisfiable(Expression("&", kb, Expression("~", x[5])));
end

@testset "ch07_ex30" begin
    # 7-Logical-Agents/ex_30
    @test pl_fc_entails(aima.horn_clauses_kb, E("Q"));
    @test !satisfiable(Expression("&", aima.horn_clauses_kb.clauses..., E("~Q")));
end

@testset "ch07_ex33" begin
    # 7-Logical-Agents/ex_33
    local axioms = E("(S1 <=> ((S0 & A0) | (~S0 & B0))) & (A0 | B0) & ~(A0 & B0)");
    local kb = PropositionalKnowledgeBase(axioms);
    tell(kb, E("~S0"));
    tell(kb, E("A0"));
    @test pl_resolution(kb, E("~S1"));
    @test tt_entails(Expression("&", axioms, E("~S0 & A0")), E("~S1"));
    @test !pl_resolution(kb, E("S1"));
    # as in the community answer: the five clauses of the axiom (plus a valid one), and the
    # refutation
    @test cnf_clauses(E("S1 <=> ((S0 & A0) | (~S0 & B0))")) ==
            Set(Set(c) for c in [["~S0", "~A0", "S1"], ["S0", "~B0", "S1"], ["~S1", "S0", "B0"],
                                ["~S1", "~S0", "A0"], ["~S1", "A0", "B0"], ["~S1", "S0", "~S0"]]);
    @test resolvent("S1", "~S1 | S0 | B0") == Set(["S0", "B0"]);
    @test resolvent("S0 | B0", "~S0") == Set(["B0"]);
    @test resolvent("B0", "~A0 | ~B0") == Set(["~A0"]);
    @test resolvent("~A0", "A0") == Set{String}();
end

# a wumpus world of 4 x 4 squares drawn from 'rng': a pit in each square but [1, 1] with
# probability 0.2, the wumpus and the gold in squares other than [1, 1]
function random_wumpus_world(rng::AbstractRNG)
    local squares = [(x, y) for x in 1:4 for y in 1:4 if ((x, y) != (1, 1))];
    local pits = [s for s in squares if (rand(rng) < 0.2)];
    local w = squares[1 + floor(Int64, rand(rng) * length(squares))];
    local g = squares[1 + floor(Int64, rand(rng) * length(squares))];
    return WumpusEnvironment(pits=pits, wumpus=w, gold=g);
end

# what the whole history of percepts entails: the literals of every perceived square
function full_kb(agent::OneCNFWumpusAgentProgram)
    local literals = Dict{Expression, Bool}();
    for (square, (b, s)) in agent.observations
        merge!(literals, Dict(breeze(square...)=>b, stench(square...)=>s, pit(square...)=>false, wumpus(square...)=>false));
    end
    return wumpus_entailed_literals(4, literals);
end

@testset "ch07_ex35" begin
    # 7-Logical-Agents/ex_35
    # the world of Fig. 7.2: [2, 1] is breezy and [1, 2] is not, so only the full KB knows P(3, 1)
    local beliefs = Dict{Bool, Dict{Expression, Bool}}();
    for extra in (false, true)
        local agent = OneCNFWumpusAgentProgram(4, extra_symbols=extra);
        local env, explorer = WumpusEnvironment(), Explorer(agent);
        add_object(env, explorer);
        for _ in 1:50
            Set(keys(agent.observations)) == Set([(1, 1), (2, 1), (1, 2)]) && break;
            aima.step(env);
        end
        beliefs[extra] = agent.belief;
        @test full_kb(agent)[pit(3, 1)] === true && full_kb(agent)[wumpus(1, 3)] === true;
    end
    @test !haskey(beliefs[false], pit(3, 1)) && beliefs[false][wumpus(1, 3)] === true;
    @test beliefs[true][pit(3, 1)] === true;
    # on random worlds the 1-CNF belief state is sound, and with B and S it is complete
    local unsafe_entries = Dict(false=>0, true=>0);
    local sound, complete = true, true;
    for seed in 1:40, extra in (false, true)
        local agent = OneCNFWumpusAgentProgram(4, extra_symbols=extra);
        local env, explorer = random_wumpus_world(MersenneTwister(seed)), Explorer(agent);
        add_object(env, explorer);
        for _ in 1:200
            is_done(env) && break;
            local known, before = full_kb(agent), explorer.location;
            aima.step(env);
            local square = explorer.location;
            if (square != before && (get(known, pit(square...), false) || get(known, wumpus(square...), false)))
                unsafe_entries[extra] += 1;
            end
            explorer.alive || break;
            local full = full_kb(agent);
            local belief = Dict(k=>v for (k, v) in agent.belief if (k.operator in ("P", "W")));
            sound = sound && all(get(full, k, nothing) === v for (k, v) in belief);
            complete = complete && (!extra || belief == full);
        end
    end
    @test sound && complete;
    # only the agent without the extra symbols walks into squares the full KB proves unsafe
    @test unsafe_entries[true] == 0 < unsafe_entries[false];
end

@testset "ch07_ex10" begin
    # 7-Logical-Agents/ex_10
    local rows = [(a, b) for a in (true, false) for b in (true, false)];
    local tables = [(w, x, y, z) for w in (true, false) for x in (true, false) for y in (true, false) for z in (true, false)];
    @test length(tables) == 16;     # as in the community answer
    # whether the output of the table changes with the input i in some row
    depends_on(table, i) = (out = Dict(zip(rows, table)); any(out[r] != out[Tuple((j == i) ? !v : v for (j, v) in enumerate(r))] for r in rows));
    local degenerate = [t for t in tables if !(depends_on(t, 1) && depends_on(t, 2))];
    @test length(degenerate) == 6;                  # as in the community answer
    @test length(tables) - length(degenerate) == 10;    # as in the community answer
    @test tt_true(E("(A <== B) <=> (B ==> A)"));    # as in the community answer
    @test tt_true(E("(A & ~B) <=> ~(A ==> B)"));    # as in the community answer
    @test tt_true(E("(A ^ B) <=> ~(A <=> B)"));     # as in the community answer
end

@testset "ch07_ex14" begin
    # 7-Logical-Agents/ex_14
    # one clause C_m, true everywhere but in m, for each world m where the sentence is false
    function cnf_from_false_worlds(sentence::Expression)
        local symbols = sort(proposition_symbols(sentence), by=string);
        return [associate("|", Tuple(m[x] ? Expression("~", x) : x for x in symbols))
                for m in all_models(symbols) if !(pl_true(sentence, model=m) == true)];
    end
    for text in ["(A <=> B) | C", "A ==> (B & ~C)", "(A ^ B) ^ C", "(A & B) | (C & ~A)"]
        local sentence = E(text);
        local clauses = cnf_from_false_worlds(sentence);
        @test length(clauses) == 2^3 - length(models(sentence));
        @test tt_true(Expression("<=>", associate("&", Tuple(clauses)), sentence));     # as in the community answer
    end
    @test length(cnf_from_false_worlds(E("A & ~A"))) == 2;     # all 2^n clauses, as in the community answer
    @test isempty(cnf_from_false_worlds(E("A | ~A")));         # empty conjunction, as in the community answer
end

@testset "ch07_ex22" begin
    # 7-Logical-Agents/ex_22
    # two complementary pairs: every resolvent is a tautology, as in the community answer
    local resolvents = pl_resolve(E("P | Q | R"), E("~P | ~Q | S"));
    @test length(resolvents) == 2 && all(tt_true, resolvents);
    # one complementary pair: a single resolvent
    @test length(pl_resolve(E("P | R"), E("~P | S"))) == 1;
    # a clause resolved with itself gives back the clause itself, as in the community answer
    for clause in ["P | ~P", "P | ~P | Q", "P | ~P | ~Q"]
        local c = E(clause);
        for r in pl_resolve(c, c)
            @test Set(disjuncts(r)) == Set(disjuncts(c));
            @test tt_true(r);    # never ~P | ~Q, and equivalent to True
        end
    end
    @test isempty(pl_resolve(E("~P | ~Q"), E("~P | ~Q")));
end

@testset "ch07_ex31" begin
    # 7-Logical-Agents/ex_31
    # as in the community answer: Locked^1 <=> Lock^0 | (Locked^0 & ~Unlock^0)
    local axiom = "(Locked1 <=> (Lock0 | (Locked0 & ~Unlock0)))";
    @test tt_entails(E(axiom * " & Lock0 & ~Unlock0"), E("Locked1"));
    @test tt_entails(E(axiom * " & Unlock0 & ~Lock0"), E("~Locked1"));
    @test tt_entails(E(axiom * " & Locked0 & ~Lock0 & ~Unlock0"), E("Locked1"));
    @test tt_entails(E(axiom * " & ~Locked0 & ~Lock0 & ~Unlock0"), E("~Locked1"));
end

@testset "ch07_ex32" begin
    # 7-Logical-Agents/ex_32
    # as in the community answer: after a breeze in [1, 1], P(pit in [2, 1]) = 0.2 / (1 - 0.8^2) = 5/9,
    # and moving there is worth at most 4/9 * 1000 - 5/9 * 1000, against -1 for climbing out
    local net = BayesianNetwork([("P12", "", 0.2), ("P21", "", 0.2),
                                ("B11", "P12 P21", Dict((true, true)=>1.0, (true, false)=>1.0, (false, true)=>1.0, (false, false)=>0.0))]);
    local p = enumeration_ask("P21", Dict("B11"=>true), net)[true];
    @test p ≈ 5 / 9;
    @test (1 - p) * 1000 - p * 1000 < -1;
end

@testset "ch07_ex34" begin
    # 7-Logical-Agents/ex_34
    # as in the community answer: the orientation axioms keep exactly one orientation true
    local dirs = ["East", "North", "West", "South"];    # counterclockwise
    local axioms = String[];
    for (i, d) in enumerate(dirs)
        # turning right from North gives East
        local right_of, left_of = dirs[mod1(i + 1, 4)], dirs[mod1(i - 1, 4)];
        push!(axioms, "(Facing$(d)1 <=> ((Facing$(d)0 & ~TurnLeft0 & ~TurnRight0) | (Facing$(right_of)0 & TurnRight0) | (Facing$(left_of)0 & TurnLeft0)))");
    end
    function exactly_one(t)
        local syms = ["Facing$(d)$(t)" for d in dirs];
        return "(" * join(syms, " | ") * ") & " * join(["~($(a) & $(b))" for (i, a) in enumerate(syms) for b in syms[(i + 1):end]], " & ");
    end
    local kb = join(vcat(axioms, [exactly_one(0), "~(TurnLeft0 & TurnRight0)"]), " & ");
    @test tt_entails(E(kb), E(exactly_one(1)));
    @test tt_entails(E(kb * " & FacingNorth0 & TurnLeft0"), E("FacingWest1"));
    @test tt_entails(E(kb * " & FacingNorth0 & TurnRight0"), E("FacingEast1"));
    @test tt_entails(E(kb * " & FacingSouth0 & ~TurnLeft0 & ~TurnRight0"), E("FacingSouth1"));
end
