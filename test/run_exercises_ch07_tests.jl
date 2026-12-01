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
end

@testset "ch07_ex26" begin
    # 7-Logical-Agents/ex_26
    check_clausal_form(S1_S6_EX26);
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
