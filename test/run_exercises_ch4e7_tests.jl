using Test;

using aima;

# Exercises new in the 4th edition, chapter 7 (Logical Agents), by the ids of aima-exercises

equivalent(a, b) = tt_true(string("(", a, ") <=> (", b, ")"));

SAT(s::String) = (dpll_satisfiable(expr(s)) != false);
SAT(s::Expression) = (dpll_satisfiable(s) != false);

AND(a, b) = Expression("&", a, b);
OR(a, b) = Expression("|", a, b);
NOT(a) = Expression("~", a);

# all the models over the given symbols, in the order of itertools.product (the last symbol
# changing fastest)
models_of(symbols) = vec([Dict(zip(symbols, reverse(bits))) for bits in Iterators.product(ntuple(_ -> (false, true), length(symbols))...)]);

@testset "ch4e7_ex2" begin
    # 4e/7/PENG
    local logic = ["(C | B) & (~C | ~B)", "C & ~D", "~A | ~(B & D)", "D"];
    # A = alive, B = at (0, 1), C = at (0, 0), D = Wumpus at (0, 1), as in the authors' answer
    local english = Dict("Wumpus at (0, 1)"=>"D",
                        "at (0, 1) and Wumpus at (0, 1) implies not alive"=>"(B & D) ==> ~A",
                        "at (0, 0) and no Wumpus at (0, 1)"=>"C & ~D",
                        "at (0, 0) or at (0, 1), not both"=>"(C | B) & ~(C & B)");
    local matches = Dict(e=>[f for f in logic if equivalent(s, f)] for (e, s) in english);
    @test all(length(m) == 1 for m in values(matches));
    @test sort([m[1] for m in values(matches)]) == sort(logic);
end

@testset "ch4e7_ex3" begin
    # 4e/7/CNFZ
    local steps = Dict((1, "a")=>"(P <=> Q) <=> ((P ==> Q) & (Q ==> P))",
                        (1, "b")=>"(P <=> Q) <=> ((P ==> Q) | (Q ==> P))",
                        (1, "c")=>"(P <=> Q) <=> (P & Q)",
                        (2, "a")=>"(P ==> Q) <=> (P | ~Q)",
                        (2, "b")=>"(P ==> Q) <=> (~P | Q)",
                        (2, "c")=>"(P ==> Q) <=> (~P & Q)",
                        (3, "a")=>"~(P | Q) <=> (~P & ~Q)",
                        (3, "b")=>"~(P | Q) <=> (~P | ~Q)",
                        (3, "c")=>"~(P & Q) <=> (~P | ~Q)",
                        (4, "a")=>"(P | (Q & R)) <=> (P | Q | R)",
                        (4, "b")=>"(P | (Q & R)) <=> ((P | Q) & (P | R))",
                        (4, "c")=>"(P | (Q & R)) <=> ((P & Q) | (P & R))");
    local valid = sort([k for (k, s) in steps if tt_true(s)]);
    # as in the authors' answer
    @test valid == [(1, "a"), (2, "b"), (3, "a"), (3, "c"), (4, "b")];
    # (b) the stages of Convert-to-CNF-ish, each equivalent to the previous one but the last
    local stages = ["A <=> (C | D)",
                    "(A ==> (C | D)) & ((C | D) ==> A)",
                    "(A | ~(C | D)) & ((C | D) | ~A)",
                    "(A | (~C & ~D)) & ((C | D) | ~A)",
                    "(A | ~C | ~D) & (C | D | ~A)"];
    @test [equivalent(s, t) for (s, t) in zip(stages, stages[2:end])] == [true, true, true, false];
    # (c) the worlds where input and output differ, as in the authors' answer
    local A, C, D = expr("A"), expr("C"), expr("D");
    local differ = [Dict("A"=>m[A], "C"=>m[C], "D"=>m[D]) for m in models_of([A, C, D])
                    if pl_true(expr(stages[1]), model=m) != pl_true(expr(stages[end]), model=m)];
    @test differ == [Dict("A"=>false, "C"=>false, "D"=>true), Dict("A"=>false, "C"=>true, "D"=>false)];
    # the library's to_conjunctive_normal_form, unlike the -ish procedure, is equivalent to the input
    @test tt_true(Expression("<=>", expr(stages[1]), to_conjunctive_normal_form(stages[1])));
end

@testset "ch4e7_ex4" begin
    # 4e/7/UNCL
    local clauses = [string(a, " | ", b, " | ", c) for a in ("A", "~A") for b in ("B", "~B") for c in ("C", "~C")];
    local kb = expr(join([string("(", c, ")") for c in clauses], " & "));
    @test dpll_satisfiable(kb) == false;
    @test tt_entails(kb, expr("A & ~A"));
    # without any one of the clauses the set is satisfiable
    for c in clauses
        @test SAT(join([string("(", d, ")") for d in clauses if d != c], " & "));
    end
end

@testset "ch4e7_ex5" begin
    # 4e/7/DCSP
    local clauses = conjuncts(expr("(C | D) & (C | ~A) & (~D | A) & (~B | A)"));
    local symbols = sort(collect(proposition_symbols(expr("A & B & C & D"))), by=string);
    local literals = Set(string(lit) for c in clauses for lit in disjuncts(c));
    local pure = Dict(string(s)=>(string(s) in literals) for s in symbols
                    if (string(s) in literals) != (string("~(", s, ")") in literals));
    @test pure == Dict("B"=>false, "C"=>true);  # as in the authors' answer
    local s, value = aima.find_pure_symbol(Expression[s for s in symbols], clauses);
    @test pure[string(s)] == value;
end

@testset "ch4e7_ex6" begin
    # 4e/7/LOGS
    local H0 = expr("Y <=> (X1 | X2)");
    local E = [expr("(X1 & X2) ==> Y"), expr("(X1 & ~X2) ==> Y"), expr("(~X1 & ~X2) ==> ~Y")];
    local X1, X2, Y = expr("X1"), expr("X2"), expr("Y");
    local models = models_of([X1, X2, Y]);
    # (i) every labeled example is false in exactly one model
    @test all(count(m -> !pl_true(e, model=m), models) == 1 for e in E);
    # (j) the truth table of the authors' answer, and H0 entails the examples
    local table = [[pl_true(s, model=m) for s in vcat(E, [H0])] for m in models];
    local T, F = true, false;
    @test table == [[T, T, T, T], [T, T, F, F], [T, T, T, F], [T, T, T, T],
                    [T, F, T, F], [T, T, T, T], [F, T, T, F], [T, T, T, T]];
    local examples = AND(AND(E[1], E[2]), E[3]);
    @test tt_entails(H0, examples);
    # (k) only (iii) implements G, as in the authors' answer: it is true exactly when H entails
    # the examples, here for H0 and for a hypothesis that misses E2
    local right = Set(1:4);
    for H in (H0, expr("Y <=> X2"), expr("Y <=> ~X1"))
        local G = tt_entails(H, examples);
        local options = [SAT(AND(H, examples)), SAT(AND(H, NOT(examples))), !SAT(AND(H, NOT(examples))),
                        !SAT(AND(H, examples))];
        right = intersect(right, Set(i for i in 1:4 if options[i] == G));
    end
    @test right == Set([3]);
    # (l) the authors' answer says only (iv); (i) gives the label as well, since H and the inputs
    # of U fix Y: checked on U4 (label true under H0) and on a negative example
    for (U, label) in ((expr("~X1 & X2"), true), (expr("~X1 & ~X2"), false))
        local UY = Expression("==>", U, Y);
        @test tt_entails(AND(H0, U), label ? Y : NOT(Y));
        @test [SAT(AND(AND(H0, U), Y)), !SAT(OR(H0, UY)), !SAT(AND(H0, UY)), !SAT(AND(H0, NOT(UY)))] ==
                [label, false, false, label];
    end
end
