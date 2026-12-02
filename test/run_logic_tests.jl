using Test;

using aima;

using Random;

#The following logic tests are from the aima-python doctests

x = Expression("x");

y = Expression("y");

z = Expression("z");

@test variables(expr("F(x, x) & G(x, y) & H(y, z) & R(A, z, z)")) == Set([x, y, z]);

@test variables(expr("F(x, A, y)")) == Set([x, y]);

@test variables(expr("F(G(x), z)")) == Set([x, z]);

@test show(expr("P & Q ==> Q")) == "((P & Q) ==> Q)";

@test show(expr("P ==> Q(1)")) == "(P ==> Q(1))";

@test show(expr("P & Q | ~R(x, F(x))")) == "((P & Q) | ~(R(x, F(x))))";

# & binds tighter than ==>, as in aima-python
@test show(expr("P & Q ==> R & S")) == "((P & Q) ==> (R & S))";

@test show(expr("A | B & C")) == "(A | (B & C))" && show(expr("a + b * c - d")) == "((a + (b * c)) - d)";

@test show(expr("x ^ 3 + 2 * x")) == "((x ^ 3) + (2 * x))";

@test tt_entails(expr("P & Q"), expr("Q")) == true;

@test tt_entails(expr("P | Q"), expr("Q")) == false;

@test tt_entails(expr("A & (B | C) & E & F & ~(P | Q)"), expr("A & E & F & ~P & ~Q")) == true;

@test proposition_symbols(expr("x & y & z | A")) == [Expression("A")];

@test Set(proposition_symbols(expr("(x & B(z)) ==> Farmer(y) | A"))) == Set([Expression("A"), expr("Farmer(y)"), expr("B(z)")]);

@test tt_true("(P ==> Q) <=> (~P | Q)") == true;

@test typeof(pl_true(Expression("P"))) <: Nothing;

@test typeof(pl_true(expr("P | P"))) <: Nothing;

@test pl_true(expr("P | Q"), model=Dict([Pair(Expression("P"), true)])) == true;

@test pl_true(expr("(A | B) & (C | D)"),
                model=Dict([Pair(Expression("A"), false),
                            Pair(Expression("B"), true),
                            Pair(Expression("C"), true)])) == true;

@test pl_true(expr("(A & B) & (C | D)"),
                model=Dict([Pair(Expression("A"), false),
                            Pair(Expression("B"), true),
                            Pair(Expression("C"), true)])) == false;

@test pl_true(expr("(A & B) | (A & C)"),
                model=Dict([Pair(Expression("A"), false),
                            Pair(Expression("B"), true),
                            Pair(Expression("C"), true)])) == false;

@test typeof(pl_true(expr("(A | B) & (C | D)"),
                model=Dict([Pair(Expression("A"), true),
                            Pair(Expression("D"), false)]))) <: Nothing;

@test pl_true(Expression("P"), model=Dict([Pair(Expression("P"), false)])) == false;

@test typeof(pl_true(expr("P | ~P"))) <: Nothing;

@test eliminate_implications(expr("A ==> (~B <== C)")) == expr("(~B | ~C) | ~A");

@test eliminate_implications(expr("A ^ B")) == expr("(A & ~B) | (~A & B)");

@test move_not_inwards(expr("~(A | B)")) == expr("~A & ~B");

@test move_not_inwards(expr("~(A & B)")) == expr("~A | ~B");

@test move_not_inwards(expr("~(~(A | ~B) | ~(~C))")) == expr("(A | ~B) & ~C");

@test distribute_and_over_or(expr("(A & B) | C")) == expr("(A | C) & (B | C)");

@test associate("&", (expr("A & B"), expr("B | C"), expr("B & C"))) == expr("&(A, B, (B | C), B, C)");

@test associate("|", (expr("A | (B | (C | (A & B)))"),)) == expr("|(A, B, C, (A & B))");

@test conjuncts(expr("A & B")) == [Expression("A"), Expression("B")];

@test conjuncts(expr("A | B")) == [expr("A | B")];

@test disjuncts(expr("A | B")) == [Expression("A"), Expression("B")];

@test disjuncts(expr("A & B")) == [expr("A & B")];

@test repr(to_conjunctive_normal_form(Expression("&",
                                                aima.wumpus_world_inference,
                                                Expression("~", expr("~P12"))))) ==
                                                "((~(P12) | B11) & (~(P21) | B11) & (P12 | P21 | ~(B11)) & ~(B11) & P12)";

@test to_conjunctive_normal_form(expr("~(B | C)")) == expr("~B & ~C");

@test repr(to_conjunctive_normal_form(expr("~(B | C)"))) == "(~(B) & ~(C))";

@test to_conjunctive_normal_form(expr("(P & Q) | (~P & ~Q)")) == expr("&((~P | P), (~Q | P), (~P | Q), (~Q | Q))");

@test repr(to_conjunctive_normal_form(expr("(P & Q) | (~P & ~Q)"))) == "((~(P) | P) & (~(Q) | P) & (~(P) | Q) & (~(Q) | Q))";

@test to_conjunctive_normal_form(expr("B <=> (P1 | P2)")) == expr("&((~P1 | B), (~P2 | B), |(P1, P2, ~B))");

@test repr(to_conjunctive_normal_form(expr("B <=> (P1 | P2)"))) == "((~(P1) | B) & (~(P2) | B) & (P1 | P2 | ~(B)))";

@test to_conjunctive_normal_form(expr("a | (b & c) | d")) == expr("|(b, a, d) & |(c, a, d)");

@test repr(to_conjunctive_normal_form(expr("a | (b & c) | d"))) == "((b | a | d) & (c | a | d))";

@test to_conjunctive_normal_form(expr("A & (B | (D & E))")) == expr("&(A, (D | B), (E | B))");

@test repr(to_conjunctive_normal_form(expr("A & (B | (D & E))"))) == "(A & (D | B) & (E | B))";

@test to_conjunctive_normal_form(expr("A | (B | (C | (D & E)))")) == expr("|(D, A, B, C) & |(E, A, B, C)");

@test repr(to_conjunctive_normal_form(expr("A | (B | (C | (D & E)))"))) == "((D | A | B | C) & (E | A | B | C))";

prop_kb = PropositionalKnowledgeBase();

@test count((function(item)
                if (typeof(item) <: Bool)
                    return item;
                else
                    return true;
                end
            end), collect(ask(prop_kb, e) for e in map(expr, ["A", "C", "D", "E", "Q"]))) == 0;

tell(prop_kb, expr("A & E"));

@test ask(prop_kb, expr("A")) == Dict([]);

@test ask(prop_kb, expr("E")) == Dict([]);

tell(prop_kb, expr("E ==> C"));

@test ask(prop_kb, expr("C")) == Dict([]);

retract(prop_kb, expr("E"));

@test ask(prop_kb, expr("E")) == false;

@test ask(prop_kb, expr("C")) == false;

plr_results = pl_resolve(to_conjunctive_normal_form(expr("A | B | C")),
                        to_conjunctive_normal_form(expr("~B | ~C | F")));

@test pretty_set(Set{Expression}(disjuncts(plr_results[1]))) == "Set(Expression[A, C, F, ~(C)])";

@test pretty_set(Set{Expression}(disjuncts(plr_results[2]))) == "Set(Expression[A, B, F, ~(B)])";

# Use PropositionalKnowledgeBase to represent the Wumpus World (Fig. 7.4)

kb_wumpus = PropositionalKnowledgeBase();
tell(kb_wumpus, expr("~P11"));
tell(kb_wumpus, expr("B11 <=> (P12 | P21)"));
tell(kb_wumpus, expr("B21 <=> (P11 | P22 | P31)"));
tell(kb_wumpus, expr("~B11"));
tell(kb_wumpus, expr("B21"));

# Can't find a pit at location (1, 1).
@test ask(kb_wumpus, expr("~P11")) == Dict([]);

# Can't find a pit at location (1, 2).
@test ask(kb_wumpus, expr("~P12")) == Dict([]);

# Found pit at location (2, 2).
@test ask(kb_wumpus, expr("P22")) == false;

# Found pit at location (3, 1).
@test ask(kb_wumpus, expr("P31")) == false;

# Locations (1, 2) and (2, 1) do not contain pits.
@test ask(kb_wumpus, expr("~P12 & ~P21")) == Dict([]);

# Found a pit in either (3, 1) or (2,2).
@test ask(kb_wumpus, expr("P22 | P31")) == Dict([]);

@test pl_fc_entails(aima.horn_clauses_kb, Expression("Q")) == true;

@test pl_fc_entails(aima.horn_clauses_kb, Expression("SomethingSilly")) == false;

# ask on a definite clause knowledge base runs forward chaining on the knowledge base
@test ask(aima.horn_clauses_kb, Expression("Q")) == Dict([]);

@test ask(aima.horn_clauses_kb, Expression("SomethingSilly")) == false;

@test inspect_literal(Expression("P")) == (Expression("P"), true);

@test inspect_literal(Expression("~", Expression("P"))) == (Expression("P"), false);

@test unit_clause_assign(expr("A | B | C"), Dict([Pair(Expression("A"), true)])) == (nothing, nothing);

@test unit_clause_assign(expr("B | ~C"), Dict([Pair(Expression("A"), true)])) == (nothing, nothing);

@test unit_clause_assign(expr("B | C"), Dict([Pair(Expression("A"), true)])) == (nothing, nothing);

@test unit_clause_assign(expr("~A | ~B"), Dict([Pair(Expression("A"), true)])) == (Expression("B"), false);

@test unit_clause_assign(expr("B | ~A"), Dict([Pair(Expression("A"), true)])) == (Expression("B"), true);

@test find_unit_clause(map(expr, ["A | B | C", "B | ~C", "~A | ~B"]), Dict([Pair(Expression("A"), true)])) == (Expression("B"), false);

@test find_pure_symbol(map(expr, ["A", "B", "C"]), map(expr, ["A | ~B", "~B | ~C", "C | A"])) == (Expression("A"), true);

@test find_pure_symbol(map(expr, ["A", "B", "C"]), map(expr, ["~A | ~B", "~B | ~C", "C | A"])) == (Expression("B"), false);

@test find_pure_symbol(map(expr, ["A", "B", "C"]), map(expr, ["~A | B", "~B | ~C", "C | A"])) == (nothing, nothing);

@test dpll_satisfiable(expr("A & ~B")) == Dict([Pair(Expression("A"), true),
                                                Pair(Expression("B"), false),]);

@test dpll_satisfiable(expr("P & ~P")) == false;

@test (dpll_satisfiable(expr("A & ~B & C & (A | ~D) & (~E | ~D) & (C | ~D) & (~A | ~F) & (E | ~F) & (~D | ~F) & (B | ~C | D) & (A | ~E | F) & (~A | E | D)"))
        == Dict([Pair(Expression("A"), true),
                Pair(Expression("B"), false),
                Pair(Expression("C"), true),
                Pair(Expression("D"), true),
                Pair(Expression("E"), false),
                Pair(Expression("F"), false),]));

# CDCL, the branching heuristics of DPLL and the restart strategies of CDCL (from aima-python)

@test cdcl_satisfiable(expr("A & ~B")) == Dict([Pair(Expression("A"), true), Pair(Expression("B"), false)]);

@test cdcl_satisfiable(expr("A & B & ~C & D")) == Dict([Pair(Expression("A"), true), Pair(Expression("B"), true),
                                                        Pair(Expression("C"), false), Pair(Expression("D"), true)]);

@test cdcl_satisfiable(expr("P & ~P")) == false;

@test (cdcl_satisfiable(expr("A & ~B & C & (A | ~D) & (~E | ~D) & (C | ~D) & (~A | ~F) & (E | ~F) & (~D | ~F) & (B | ~C | D) & (A | ~E | F) & (~A | E | D)"))
        == Dict([Pair(Expression("A"), true),
                Pair(Expression("B"), false),
                Pair(Expression("C"), true),
                Pair(Expression("D"), true),
                Pair(Expression("E"), false),
                Pair(Expression("F"), false),]));

let model = cdcl_satisfiable(expr("A <=> B"));
    @test model != false && pl_true(expr("A <=> B"), model=model);
end

dpll_heuristics_sentence = expr("(A | B | C) & (~A | ~B) & (~B | ~C) & (A | C)");

for heuristic in (no_branching_heuristic, moms, momsf, posit, dlis, dlcs, jw, jw2, zm)
    local model = dpll_satisfiable(dpll_heuristics_sentence, branching_heuristic=heuristic);
    @test model != false && pl_true(dpll_heuristics_sentence, model=model) == true;
    @test dpll_satisfiable(expr("P & ~P"), branching_heuristic=heuristic) == false;
end

@test moms(map(expr, ["A", "B"]), map(expr, ["A | B", "~A | C", "B | C | D"]))[1] == Expression("A");

@test dlcs(map(expr, ["A", "B"]), map(expr, ["~A | B", "~A | C", "~A | D"])) == (Expression("A"), false);

cdcl_restart_sentence = expr("(A | B | C) & (~A | ~B) & (~B | ~C) & (A | C) & (D | ~A) & (~D | B)");

# with unit=1, and with x=1 and k=2, the Luby and the Glucose strategies restart at the first conflict
for restart_strategy in (no_restart, luby, glucose,
                        (c, r, q, s) -> luby(c, r, q, s, unit=1),
                        (c, r, q, s) -> glucose(c, r, q, s, x=1, k=2.0))
    local model = cdcl_satisfiable(cdcl_restart_sentence, restart_strategy=restart_strategy);
    @test model != false && pl_true(cdcl_restart_sentence, model=model) == true;
    @test cdcl_satisfiable(expr("P & ~P"), restart_strategy=restart_strategy) == false;
end

cdcl_pigeonhole_sentence = expr("(P11 | P12) & (P21 | P22) & (P31 | P32) & (~P11 | ~P21) & (~P11 | ~P31) & (~P21 | ~P31) & (~P12 | ~P22) & (~P12 | ~P32) & (~P22 | ~P32)");

cdcl_sat_sentence = expr("(A | B | C) & (~A | ~B) & (~B | ~C) & (A | C) & (D | ~A | E) & (~D | B | E) & (~E | C | F) & (~F | ~C | A)");

for restart_strategy in (no_restart, (c, r, q, s) -> luby(c, r, q, s, unit=1),
                        (c, r, q, s) -> glucose(c, r, q, s, x=1, k=2.0))
    @test cdcl_satisfiable(cdcl_pigeonhole_sentence, restart_strategy=restart_strategy) == false;
    local model = cdcl_satisfiable(cdcl_sat_sentence, restart_strategy=restart_strategy);
    @test model != false && pl_true(cdcl_sat_sentence, model=model) == true;
end

@test [aima.luby_sequence(i) for i in 1:15] == [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8];

@test Set(disjuncts(pl_binary_resolution(expr("A | B"), expr("~A | C")))) == Set(map(expr, ["B", "C"]));

function walksat_test(clauses::Array{Expression, 1}; solutions::Dict=Dict())
    local sln = walksat(clauses);
    if (!(typeof(sln) <: Nothing)) #found a satisfiable solution
        @test all(collect(pl_true(clause, model=sln) for clause in clauses));
        if (length(solutions) != 0)
            @test all(collect(pl_true(clause, model=solutions) for clause in clauses));
            @test sln == solutions;
        end
    end
    nothing;
end

walksat_test(map(expr, ["A & B", "A & C"]));

walksat_test(map(expr, ["A | B", "P & Q", "P & B"]));

walksat_test(map(expr, ["A & B", "C | D", "~(D | P)"]), solutions=Dict([Pair(Expression("A"), true),
                                                            Pair(Expression("B"), true),
                                                            Pair(Expression("C"), true),
                                                            Pair(Expression("D"), false),
                                                            Pair(Expression("P"), false),]));

@test (typeof(walksat(map(expr, ["A & ~A"]), p=0.5, max_flips=100)) <: Nothing);

@test (typeof(walksat(map(expr, ["A | B", "~A", "~(B | C)", "C | D", "P | Q"]), p=0.5, max_flips=100)) <: Nothing);

@test (typeof(walksat(map(expr, ["A | B", "B & C", "C | D", "D & A", "P", "~P"]), p=0.5, max_flips=100)) <: Nothing);

transition = Dict([Pair("A", Dict([Pair("Left", "A"), Pair("Right", "B")])),
                    Pair("B", Dict([Pair("Left", "A"), Pair("Right", "C")])),
                    Pair("C", Dict([Pair("Left", "B"), Pair("Right", "C")]))]);

# T_max is inclusive (Fig. 7.22, for t = 0 to T_max): C is two moves from A
@test (typeof(sat_plan("A", transition,"C", 1)) <: Nothing);

@test sat_plan("A", transition, "C", 2) == ["Right", "Right"];

@test sat_plan("A", transition, "B", 2) == ["Right"];

@test sat_plan("C", transition, "A", 3) == ["Left", "Left"];

# Satisfiable only with both symbols false, so the P = true branch fails whichever symbol comes first
@test dpll_satisfiable(expr("(~A | ~B) & (~A | B) & (A | ~B)")) == Dict([Pair(Expression("A"), false), Pair(Expression("B"), false)]);

transition = Dict([Pair((0, 0), Dict([Pair("Right", (0, 1)), Pair("Down", (1, 0))])),
                    Pair((0, 1), Dict([Pair("Left", (1, 0)), Pair("Down", (1, 1))])),
                    Pair((1, 0), Dict([Pair("Right", (1, 0)), Pair("Up", (1, 0)), Pair("Left", (1, 0)), Pair("Down", (1, 0))])),
                    Pair((1, 1), Dict([Pair("Left", (1, 0)), Pair("Up", (0, 1))]))]);

@test sat_plan((0, 0), transition, (1, 1), 4) == ["Right", "Down"];

@test unify(expr("x + y"), expr("y + C"), Dict([])) == Dict([Pair(Expression("x"), Expression("y")),
                                                            Pair(Expression("y"), Expression("C"))]);

@test unify(expr("x"), expr("3"), Dict([])) == Dict([Pair(Expression("x"), Expression("3"))]);

@test unify(expr("x"), expr("x"), Dict([])) == Dict([]);

@test extend(Dict([Pair(Expression("x"), 1)]), Expression("y"), 2) == Dict([Pair(Expression("x"), 1),
                                                                            Pair(Expression("y"), 2)]);

@test repr(substitute(Dict([Pair(Expression("x"), Expression("42")),
                            Pair(Expression("y"), Expression("0"))]),
                    expr("F(x) + y"))) == "(F(42) + 0)";

function fol_bc_ask_query(q::Expression; kb::Union{Nothing, AbstractKnowledgeBase}=nothing)
    local answers::Tuple;
    if (typeof(kb) <: Nothing)
        answers = fol_bc_ask(aima.test_fol_kb, q);
    else
        answers = fol_bc_ask(kb, q);
    end
    local test_vars = variables(q);
    return sort(collect(Dict(collect(Pair(k, v) for (k, v) in answer if (k in test_vars))) for answer in answers),
            lt=(function(d1::Dict, d2::Dict)
                    return isless(repr(d1), repr(d2));
                end));
end

@test fol_bc_ask_query(expr("Farmer(x)")) == [Dict([Pair(Expression("x"), Expression("Mac"))])];

@test fol_bc_ask_query(expr("Human(x)")) == [Dict([Pair(Expression("x"), Expression("Mac"))]),
                                            Dict([Pair(Expression("x"), Expression("MrsMac"))])];

@test fol_bc_ask_query(expr("Rabbit(x)")) == [Dict([Pair(Expression("x"), Expression("MrsRabbit"))]),
                                            Dict([Pair(Expression("x"), Expression("Pete"))])];

@test fol_bc_ask_query(expr("Criminal(x)"), kb=aima.crime_kb) == [Dict([Pair(Expression("x"), Expression("West"))])];

@test differentiate(expr("x * x"), expr("x")) == expr("(x * 1) + (x * 1)");

@test differentiate_simplify(expr("x * x"), expr("x")) == expr("2 * x");

@test (constant_symbols(expr("x & y & z | A")) == Set([expr("A")]));

@test (constant_symbols(expr("(x & B(z)) & Father(John) ==> Farmer(y) | A")) == Set(map(expr, ["A", "John"])));

@test (predicate_symbols(expr("x & y & z | A")) == Set());

@test (predicate_symbols(expr("(x & B(z)) & Father(John) ==> Farmer(y) | A")) == Set([("B", 1), ("Father", 1), ("Farmer", 1)]));

@test (predicate_symbols(expr("(x & B(x, y, z)) & F(G(x, y), x) ==> P(Q(R(x, y)), x, y, z)")) == Set([("G", 2), ("P", 4), ("R", 2), ("B", 3), ("Q", 1), ("F", 2)]));


# [Figure 9.8] the compiled Append: every way of splitting [1, 2, 3], found by backtracking over the trail
let x = LogicVariable(), y = LogicVariable()
    @test append_solutions(x, y, [1, 2, 3]) == [([], [1, 2, 3], [1, 2, 3]), ([1], [2, 3], [1, 2, 3]),
                                                ([1, 2], [3], [1, 2, 3]), ([1, 2, 3], [], [1, 2, 3])];
end

let z = LogicVariable()
    @test append_solutions([1, 2], [3], z) == [([1, 2], [3], [1, 2, 3])];
end

@test append_solutions([1], [2], [1, 3]) == [];

@test isempty(LOGIC_TRAIL);     # every binding was undone

# Martelli-Montanari unification (from the aima-python tests of unify_mm)

@test unify_mm(expr("x"), expr("x")) == Dict();

@test unify_mm(expr("x"), expr("3")) == Dict(expr("x") => expr("3"));

@test unify_mm(expr("x & 4 & y"), expr("6 & y & 4")) == Dict(expr("x") => expr("6"), expr("y") => expr("4"));

@test unify_mm(expr("A(x)"), expr("A(B)")) == Dict(expr("x") => expr("B"));

@test unify_mm(expr("American(x) & Weapon(B)"), expr("American(A) & Weapon(y)")) == Dict(expr("x") => expr("A"), expr("y") => expr("B"));

@test unify_mm(expr("P(F(x,z), G(u, z))"), expr("P(F(y,a), y)")) == Dict(expr("x") => expr("G(u, a)"), expr("z") => expr("a"),
                                                                        expr("y") => expr("G(u, a)"));

@test unify_mm(expr("P(A, x, F(G(y)))"), expr("P(z, F(z), F(u))")) == Dict(expr("z") => expr("A"), expr("x") => expr("F(A)"),
                                                                            expr("u") => expr("G(y)"));

@test unify_mm(expr("P(x, A, F(G(y)))"), expr("P(F(z), z, F(u))")) == Dict(expr("x") => expr("F(A)"), expr("z") => expr("A"),
                                                                            expr("u") => expr("G(y)"));

@test unify_mm(expr("P(x)"), expr("Q(x)")) === nothing;

@test unify_mm(expr("x"), expr("F(x)")) === nothing;

# first-order resolution, demodulation and paramodulation (from the aima-python tests)

# [Figure 9.12] Curiosity killed the cat, in conjunctive normal form
cat_clauses = map(expr, ["Animal(F(x)) | Loves(G(x), x)", "~Loves(x, F(x)) | Loves(G(x), x)",
                        "~Loves(y, x) | ~Animal(z) | ~Kills(x, z)", "~Animal(x) | Loves(Jack, x)",
                        "Kills(Jack, Tuna) | Kills(Curiosity, Tuna)", "Cat(Tuna)", "~Cat(x) | Animal(x)"]);

@test fol_resolution(cat_clauses, expr("Kills(Curiosity, Tuna)"));

@test !fol_resolution(cat_clauses, expr("Kills(Jack, Tuna)"), max_clauses=800);

# [Figure 9.11] the crime KB: the query may have a variable, read existentially
west_clauses = map(expr, ["~American(x) | ~Weapon(y) | ~Sells(x, y, z) | ~Hostile(z) | Criminal(x)",
                        "~Missile(x) | ~Owns(Nono, x) | Sells(West, x, Nono)", "~Enemy(x, America) | Hostile(x)",
                        "~Missile(x) | Weapon(x)", "Owns(Nono, M1)", "Missile(M1)", "American(West)",
                        "Enemy(Nono, America)"]);

@test fol_resolution(west_clauses, expr("Criminal(West)")) && fol_resolution(west_clauses, expr("Criminal(x)"));

@test !fol_resolution(west_clauses, expr("Criminal(Nono)"));

# [Section 9.5.5] the examples of the book
@test demodulate(expr("Equal(Father(Father(x)), PaternalGrandfather(x))"),
                expr("Birthdate(Father(Father(Bella)), 1926)")) == expr("Birthdate(PaternalGrandfather(Bella), 1926)");

@test Set(map(expr, ["P(B, A)", "Q(A)", "R(B)"])) in [Set(disjuncts(p)) for p in paramodulate(expr("Equal(F(A, y), y) | R(y)"),
                                                                                            expr("P(F(x, B), x) | Q(x)"))];

@test !fol_resolution(map(expr, ["Equal(F(A), B)", "P(F(A))"]), expr("P(B)"));

@test fol_resolution(map(expr, ["Equal(F(A), B)", "P(F(A))"]), expr("P(B)"), equality=true);

# The wumpus world knowledge base, ported from the aima-python tests of logic.py
let kb = WumpusKnowledgeBase(2)
    make_percept_sentence(kb, ["Stench", "Breeze"], 0);
    @test percept_stench(0) in kb.clauses && percept_breeze(0) in kb.clauses;
    @test Expression("~", percept_glitter(0)) in kb.clauses;
end

let kb = WumpusKnowledgeBase(2)
    # [1, 1] is safe at time 0, and with no breeze and no stench in [1, 1] so are [1, 2] and [2, 1]
    @test ask_if_true(kb, ok_to_move(1, 1, 0));
    @test !ask_if_true(kb, ok_to_move(2, 1, 0));
    make_percept_sentence(kb, nothing, 0);
    @test ask_if_true(kb, ok_to_move(2, 1, 0)) && ask_if_true(kb, ok_to_move(1, 2, 0));
    # with only [2, 2] left for the wumpus, it is there
    @test ask_if_true(kb, wumpus(2, 2));
    # after moving forward the agent still faces east and has the arrow
    make_action_sentence(kb, move_forward(0), 0);
    add_temporal_sentences(kb, 1);
    @test ask_if_true(kb, facing_east(1)) && ask_if_true(kb, have_arrow(1)) && !ask_if_true(kb, facing_north(1));
end

# [Figure 7.1] a knowledge-based agent tells its knowledge base the percepts and asks it for the actions
let kb = FirstOrderLogicKnowledgeBase(map(expr, ["Percept(Dirty, t) ==> ShouldDo(Suck, t)",
                                                "Percept(Clean, t) ==> ShouldDo(Right, t)"])),
    program = KnowledgeBaseAgentProgram(kb)
    @test execute(program, expr("Dirty")) == expr("Suck");
    @test execute(program, expr("Clean")) == expr("Right");
    @test program.t == 2 && expr("Did(Suck, 0)") in kb.clauses && expr("Percept(Clean, 1)") in kb.clauses;
end

# [Figure 7.12] propositional resolution on the wumpus world knowledge base of Fig. 7.4
@test pl_resolution(kb_wumpus, expr("~P11"));
@test pl_resolution(kb_wumpus, expr("~P12"));
@test pl_resolution(kb_wumpus, expr("P22 | P31"));
@test !pl_resolution(kb_wumpus, expr("P22"));
@test !pl_resolution(PropositionalKnowledgeBase(expr("A | B")), expr("A"));

# [Figure 9.3] forward chaining derives Criminal(West) (section 9.3.1) and the facts of the rabbits
fol_fc_ask_query(q::Expression, kb::FirstOrderLogicKnowledgeBase) =
    sort([Dict(k=>v for (k, v) in answer if (k in variables(q))) for answer in fol_fc_ask(kb, q)], by=repr);

@test fol_fc_ask_query(expr("Criminal(x)"), aima.crime_kb) == [Dict(expr("x")=>expr("West"))];
@test fol_fc_ask_query(expr("Hostile(x)"), aima.crime_kb) == [Dict(expr("x")=>expr("Nono"))];
@test fol_fc_ask_query(expr("Farmer(x)"), aima.test_fol_kb) == [Dict(expr("x")=>expr("Mac"))];
@test fol_fc_ask_query(expr("Human(x)"), aima.test_fol_kb) == [Dict(expr("x")=>expr("Mac")), Dict(expr("x")=>expr("MrsMac"))];
@test fol_fc_ask_query(expr("Rabbit(x)"), aima.test_fol_kb) == [Dict(expr("x")=>expr("MrsRabbit")), Dict(expr("x")=>expr("Pete"))];
@test isempty(fol_fc_ask(aima.crime_kb, expr("Criminal(Nono)")));
# the knowledge base is not changed by forward chaining
@test length(aima.crime_kb.clauses) == 8;

# [Figure 9.8] append called with a continuation for each solution of Append([1, 2], [3], z)
let z = LogicVariable(), solutions = []
    append(prolog_list([1, 2]), prolog_list([3]), z, () -> push!(solutions, resolve_term(z)));
    @test solutions == [[1, 2, 3]];
    local x, y, splits = LogicVariable(), LogicVariable(), [];
    append(x, y, prolog_list([1, 2]), () -> push!(splits, (resolve_term(x), resolve_term(y))));
    @test splits == [([], [1, 2]), ([1], [2]), ([1, 2], [])];
end

# [Section 9.5.1] the conversion to CNF of "everyone who loves all animals is loved by someone",
# where F1 and F2 are the Skolem functions F and G of the book
let cnf = fol_to_conjunctive_normal_form(expr("All(x, All(y, Animal(y) ==> Loves(x, y)) ==> Exists(y, Loves(y, x)))"))
    @test Set(canonical_clause(c) for c in conjuncts(cnf)) ==
            Set(canonical_clause(expr(c)) for c in ["Animal(F1(x)) | Loves(F2(x), x)", "~Loves(x, F1(x)) | Loves(F2(x), x)"]);
end

@test fol_to_conjunctive_normal_form(expr("Exists(x, P(x))")) == expr("P(F1)");
@test fol_to_conjunctive_normal_form(expr("~All(x, P(x) | Q(x))")) == expr("~P(F1) & ~Q(F1)");

# [Section 9.5.6] subsumption: P(x) subsumes P(A) and P(A) | Q(B), but not Q(A)
@test subsumes(expr("P(x)"), expr("P(A)")) && subsumes(expr("P(x)"), expr("P(A) | Q(B)"));
@test !subsumes(expr("P(A)"), expr("P(x)")) && !subsumes(expr("P(x)"), expr("Q(A)"));
@test !subsumes(expr("P(x) | Q(x)"), expr("P(A) | Q(B)")) && subsumes(expr("P(x) | Q(y)"), expr("P(A) | Q(B)"));
@test subsumption(map(expr, ["P(A) | Q(B)", "P(x)", "Q(A)", "P(A)"])) == map(expr, ["P(x)", "Q(A)"]);

# [Figure 7.20] the hybrid wumpus agent: routes, shots and a whole run in a 2x2 cave
let all_squares = [(1, 1), (2, 1), (1, 2), (2, 2)]
    @test plan_route((1, 1, "RIGHT"), [(2, 1)], all_squares, 2) == ["Forward"];
    @test length(plan_route((1, 1, "RIGHT"), [(1, 2)], all_squares, 2)) == 2;
    @test plan_route((1, 1, "RIGHT"), [(2, 2)], [(1, 1)], 2) == String[];
    local shot = plan_shot((1, 1, "RIGHT"), [(2, 2)], all_squares, 2);
    @test last(shot) == "Shoot" && length(shot) == 3;
    @test plan_shot((1, 1, "RIGHT"), [(2, 1)], all_squares, 2) == ["Shoot"];
end

# the agent finds the gold in [2, 1], next to the wumpus in [2, 2], takes it home and climbs out
let env = WumpusEnvironment(dimrow=2, wumpus=(2, 2), gold=(2, 1), pits=[]),
    explorer = Explorer(HybridWumpusAgentProgram(2))
    add_object(env, explorer);
    run(env, steps=10);
    @test is_done(env) && explorer.alive && any(x -> x isa Gold, explorer.holding);
    @test explorer.performance == 1000 - 6;
end

# Edge cases

# TT-ENTAILS: FALSE entails everything, everything entails TRUE, and a sentence without symbols
@test tt_entails(Expression("FALSE"), expr("P & ~P"));
@test tt_entails(expr("P"), Expression("TRUE"));
@test tt_true(Expression("TRUE")) && !tt_true(Expression("FALSE"));

# PL-RESOLUTION: the empty knowledge base proves only valid sentences, an inconsistent one proves anything
@test pl_resolution(PropositionalKnowledgeBase(), expr("P | ~P"));
@test !pl_resolution(PropositionalKnowledgeBase(), expr("P"));
@test pl_resolution(PropositionalKnowledgeBase(expr("P")), expr("P"));
@test pl_resolution(PropositionalKnowledgeBase(expr("P & ~P")), expr("Q"));

# PL-FC-ENTAILS?: an empty knowledge base entails nothing, a known fact is entailed at once
@test !pl_fc_entails(PropositionalDefiniteKnowledgeBase(), expr("Q"));
@test pl_fc_entails(PropositionalDefiniteKnowledgeBase(expr("Q")), expr("Q"));

# DPLL-SATISFIABLE? and CDCL on a single literal
@test dpll_satisfiable(expr("P")) == Dict(expr("P") => true) && dpll_satisfiable(expr("~P")) == Dict(expr("P") => false);
@test cdcl_satisfiable(expr("P")) == Dict(expr("P") => true) && cdcl_satisfiable(expr("~P")) == Dict(expr("P") => false);
let model = dpll_satisfiable(expr("P | ~P"))
    @test model != false && pl_true(expr("P | ~P"), model=model);
end

# DPLL-Branching-Heuristics on a single symbol
for heuristic in (moms, momsf, posit, dlis, dlcs, jw, jw2, zm)
    @test first(heuristic([expr("A")], [expr("A")])) == expr("A");
end

# Restart-Strategies: the Luby sequence starts at 1
@test aima.luby_sequence(1) == 1;

# WALKSAT: no clauses give the empty model, no flips give no model
@test walksat(Expression[]) == Dict();
@test walksat([expr("P")], max_flips=0) === nothing;
let model = walksat([expr("P")])
    @test model == Dict(expr("P") => true);
end

# SATPLAN: the goal is the initial state, so the plan is empty
@test isempty(sat_plan("A", Dict("A" => Dict("Left" => "A", "Right" => "B"), "B" => Dict("Left" => "A", "Right" => "B")), "A", 3));

# Convert-to-CNF of a literal and of a clause
@test to_conjunctive_normal_form(expr("P")) == expr("P");
@test to_conjunctive_normal_form(expr("~P")) == expr("~P");
@test to_conjunctive_normal_form(expr("A | B")) == expr("A | B");

# Propositional-Logic-Sentence: TRUE and FALSE in the empty model, a symbol without a value
@test pl_true(Expression("TRUE")) == true && pl_true(Expression("FALSE")) == false;
@test pl_true(expr("P")) === nothing;

# UNIFY: occurs check, different predicates, different arities, failure carried over
@test unify(expr("x"), expr("F(x)"), Dict()) === nothing;
@test unify(expr("P(x)"), expr("Q(x)"), Dict()) === nothing;
@test unify(expr("P(x, y)"), expr("P(A)"), Dict()) === nothing;
@test unify(expr("x"), expr("A"), nothing) === nothing;

# Unify-MM: different arities
@test unify_mm(expr("P(x, y)"), expr("P(A)")) === nothing;

# Subst: the empty substitution changes nothing
@test substitute(Dict(), expr("P(x, F(y))")) == expr("P(x, F(y))");

# FOL-FC-ASK and FOL-BC-ASK on an empty knowledge base, and on a known ground fact
@test isempty(fol_fc_ask(FirstOrderLogicKnowledgeBase(), expr("P(x)")));
@test isempty(fol_bc_ask(FirstOrderLogicKnowledgeBase(), expr("P(x)")));
@test fol_bc_ask(FirstOrderLogicKnowledgeBase([expr("P(A)")]), expr("P(A)")) == (Dict(),);
@test length(fol_fc_ask(FirstOrderLogicKnowledgeBase([expr("P(A)")]), expr("P(A)"))) == 1;

# APPEND of two empty lists
@test append_solutions([], [], LogicVariable()) == [([], [], [])];

# Convert-to-CNF-FOL of a ground literal
@test fol_to_conjunctive_normal_form(expr("P(A)")) == expr("P(A)");

# FOL-Resolution: no clauses prove nothing, a clause proves its own instances
@test !fol_resolution(Expression[], expr("P(A)"));
@test fol_resolution([expr("P(A)")], expr("P(A)")) && fol_resolution([expr("P(x)")], expr("P(A)"));

# Demodulation without a match, and Paramodulation without an equation
@test demodulate(expr("Equal(F(x), x)"), expr("P(A)")) == expr("P(A)");
@test isempty(paramodulate(expr("P(A)"), expr("Q(B)")));

# Subsumption of no clause and of one clause
@test isempty(subsumption(Expression[]));
@test subsumption([expr("P(A)")]) == [expr("P(A)")];

# KB: telling a first-order knowledge base a sentence that is not a definite clause is an error
@test_throws ErrorException tell(FirstOrderLogicKnowledgeBase(), expr("P(A) | Q(A)"));

# KB-AGENT: no rule for the percept, so the agent does nothing and the time still advances
let program = KnowledgeBaseAgentProgram(FirstOrderLogicKnowledgeBase(map(expr, ["Percept(Dirty, t) ==> ShouldDo(Suck, t)"])))
    @test execute(program, expr("Clean")) === nothing;
    @test program.t == 1 && execute(program, expr("Dirty")) == expr("Suck");
end

# symbolic differentiation: the power rule, x ^ 1 and the unary minus
@test differentiate_simplify(expr("x ^ 3"), expr("x")) == expr("3 * (x ^ (3 - 1))");
@test simplify(expr("x ^ 1")) == expr("x");
@test simplify(Expression("-", expr("a - b"))) == Expression("-", expr("a - b"));
@test differentiate_simplify(expr("x - 1"), expr("x")) == expr("1");
@test is_number("1.5") && !is_number("x");

# HYBRID-WUMPUS-AGENT: the gold is in the start square, so the agent grabs it and climbs out at once
let env = WumpusEnvironment(dimrow=2, wumpus=(2, 2), gold=(1, 1), pits=[]),
    explorer = Explorer(HybridWumpusAgentProgram(2))
    add_object(env, explorer);
    run(env, steps=5);
    @test is_done(env) && explorer.alive && any(x -> x isa Gold, explorer.holding);
    @test explorer.performance == 1000 - 2;
end

# [Section 7.7.3] the literals that wumpus_entailed_literals() gives are those that a SAT solver
# proves from the atemporal physics of a 3 x 3 cave and the same percepts
let n = 3, rng = MersenneTwister(7)
    local squares = [(x, y) for x in 1:n for y in 1:n];
    local axioms = Expression[aima.logic_or([wumpus(s...) for s in squares])];
    append!(axioms, [Expression("|", aima.logic_not(wumpus(a...)), aima.logic_not(wumpus(b...))) for a in squares for b in squares if a < b]);
    for s in squares
        push!(axioms, aima.logic_equiv(breeze(s...), aima.logic_or([pit(m...) for m in wumpus_neighbours(s, n)])));
        push!(axioms, aima.logic_equiv(stench(s...), aima.logic_or([wumpus(m...) for m in wumpus_neighbours(s, n)])));
    end
    for trial in 1:2
        local pits = Set(s for s in squares[2:end] if rand(rng) < 0.3);
        local w = squares[2 + floor(Int64, rand(rng) * (length(squares) - 1))];
        local literals = Dict{Expression, Bool}(pit(1, 1)=>false, wumpus(1, 1)=>false);
        for s in squares[sortperm([rand(rng) for s in squares])][1:3]
            literals[breeze(s...)] = any(m in pits for m in wumpus_neighbours(s, n));
            literals[stench(s...)] = w in wumpus_neighbours(s, n);
        end
        local kb = vcat(axioms, [v ? l : aima.logic_not(l) for (l, v) in literals]);
        local entailed = wumpus_entailed_literals(n, literals);
        for s in squares, q in (pit(s...), wumpus(s...))
            if (cdcl_satisfiable(associate("&", Tuple(vcat(kb, aima.logic_not(q))))) === false)
                @test get(entailed, q, nothing) === true;
            elseif (cdcl_satisfiable(associate("&", Tuple(vcat(kb, q)))) === false)
                @test get(entailed, q, nothing) === false;
            else
                @test !haskey(entailed, q);
            end
        end
    end
end

# the 1-CNF wumpus agent: nothing in [1, 1] makes [2, 1] and [1, 2] safe, and the breeze in [2, 1]
# gives P(3, 1) | P(2, 2), which a 1-CNF belief state loses unless it keeps B(2, 1)
let agent = OneCNFWumpusAgentProgram(4)
    @test execute(agent, String[]) == "Forward";
    @test agent.location == (2, 1) && aima.safe(agent, (1, 2));
    execute(agent, ["Breeze"]);
    @test !haskey(agent.belief, pit(3, 1)) && !haskey(agent.belief, pit(2, 2));
    agent = OneCNFWumpusAgentProgram(4, extra_symbols=true);
    execute(agent, String[]);
    execute(agent, ["Breeze"]);
    @test agent.belief[breeze(2, 1)] === true;
end

# inconsistent literals: a breeze with no pit possible around it
@test_throws ArgumentError wumpus_models(2, Dict(breeze(1, 1)=>true, pit(1, 2)=>false, pit(2, 1)=>false));

# TT-ENTAILS: the empty knowledge base (TRUE) entails only valid sentences
@test tt_entails(Expression("TRUE"), expr("P | ~P")) && !tt_entails(Expression("TRUE"), expr("P"));

# DPLL and CDCL: no clauses are satisfied by the empty model, the empty clause by none, with every
# branching heuristic
for heuristic in (no_branching_heuristic, moms, momsf, posit, dlis, dlcs, jw, jw2, zm)
    @test dpll_satisfiable(Expression("TRUE"), branching_heuristic=heuristic) == Dict();
    @test dpll_satisfiable(Expression("FALSE"), branching_heuristic=heuristic) === false;
end
@test cdcl_satisfiable(Expression("TRUE")) == Dict() && cdcl_satisfiable(Expression("FALSE")) === false;
for strategy in (no_restart, luby, glucose)
    @test cdcl_satisfiable(Expression("TRUE"), restart_strategy=strategy) == Dict();
    @test cdcl_satisfiable(expr("P & ~P"), restart_strategy=strategy) === false;
end

# Restart-Strategies: with no clause learnt since the last restart glucose does not restart
@test !glucose(0, 0, Int64[], 0) && !no_restart(0, 0, Int64[], 0);

# DPLL-Branching-Heuristics: ties go to the first of the symbols
@test moms([expr("A"), expr("B")], [expr("A | B")]) == (expr("A"), true);
@test moms([expr("B"), expr("A")], [expr("A | B")]) == (expr("B"), true);
@test first(dlis([expr("B"), expr("A")], [expr("A | B")])) == expr("B");

# WALKSAT with p = 1 flips a random symbol of an unsatisfied clause at every step, and still finds
# the only model of these clauses
for seed in 1:10
    @test walksat([expr("A | B"), expr("~A")], p=1.0, max_flips=1000, rng=MersenneTwister(seed)) ==
            Dict(expr("A")=>false, expr("B")=>true);
end

# [Figure 7.22] SATPLAN: T_max = 0 tries the empty plan, a solution when the goal holds initially
let transition = Dict("A" => Dict("Right" => "B"), "B" => Dict("Left" => "A"))
    @test sat_plan("A", transition, "A", 0) == [];
    @test sat_plan("A", transition, "B", 0) === nothing;
    @test sat_plan("A", transition, "B", 1) == ["Right"];
end

# the map coloring of a single region with a single color, and of no region at all
@test cdcl_satisfiable(MapColoringSAT(["R"], Dict("A"=>[]))) == Dict(expr("A_R")=>true);
@test MapColoringSAT(["R"], Dict{String, Vector{String}}()) == Expression("TRUE");

# FOL-BC-ASK proves nothing that the knowledge base does not entail
@test isempty(fol_bc_ask(FirstOrderLogicKnowledgeBase([expr("P(A)")]), expr("P(B)")));
@test isempty(fol_bc_ask(FirstOrderLogicKnowledgeBase(map(expr, ["P(x) ==> Q(x)", "P(A)"])), expr("Q(B)")));

# Subst leaves the variables that the substitution does not bind
@test substitute(Dict(expr("x")=>expr("A")), expr("P(y)")) == expr("P(y)");
@test substitute(Dict(expr("x")=>expr("A")), expr("P(x, y)")) == expr("P(A, y)");

# Convert-to-CNF-FOL of a sentence already in CNF leaves it as it is
@test fol_to_conjunctive_normal_form(expr("P(A) & (Q(B) | R(C))")) == expr("P(A) & (Q(B) | R(C))");
@test to_conjunctive_normal_form(expr("P & (Q | R)")) == expr("P & (Q | R)");

# FOL-Resolution: a contradictory knowledge base entails every sentence, also one unrelated to it
@test fol_resolution([expr("P(A)"), expr("~P(A)")], expr("P(A)"));
@test fol_resolution([expr("P(A)"), expr("~P(A)")], expr("Q(B)"));
@test fol_resolution([expr("P(x)"), expr("~P(A) | R(y)"), expr("~R(B)")], expr("Q(B)"));
@test !fol_resolution([expr("P(A)"), expr("~P(B)")], expr("Q(B)"));

# Subsumption keeps the first of two variants, and a clause that does not subsume a longer one
@test subsumption([expr("P(x)"), expr("P(y)")]) == [expr("P(x)")];
@test subsumption([expr("P(x) | Q(x)"), expr("P(A)")]) == [expr("P(x) | Q(x)"), expr("P(A)")];
@test subsumption([expr("P(A) | Q(A)"), expr("P(x)")]) == [expr("P(x)")];

# Propositional-Logic-Sentence: a single symbol is its own only proposition symbol, without variables
@test proposition_symbols(expr("P")) == [expr("P")] && isempty(variables(expr("P")));
@test pl_true(expr("P"), model=Dict(expr("P")=>false)) == false;

# CDCL with repeated literals and tautologies in a clause: (A | A | B) is a clause of 2 literals,
# (A | ~A) is always true, and the model found satisfies the sentence whenever DPLL finds one
for s in ["A | A | B", "A | ~A", "(A | A | B) & ~B", "(A | ~A) & B", "(A | A) & ~A", "(A | ~A | B) & (~B | ~B) & (B | C)",
          "(A | A) & (~A | ~A)", "(A | ~A) & (B | B | ~C) & ~B & C"]
    local model = cdcl_satisfiable(expr(s));
    @test (model == false) == (dpll_satisfiable(expr(s)) == false);
    (model == false) || @test pl_true(expr(s), model=merge(Dict(x=>false for x in proposition_symbols(expr(s))), model));
end
@test cdcl_satisfiable(expr("(A | A) & ~A")) == false && cdcl_satisfiable(expr("(A | A) & (~A | ~A)")) == false;
@test cdcl_satisfiable(expr("(A | ~A) & B & ~B")) == false;

# the constants TRUE and FALSE inside a sentence are truth values, not symbols: FALSE and A & FALSE
# are unsatisfiable, while A | FALSE, A | TRUE and ~FALSE are satisfiable, for the CNF conversion
# (which keeps the sentence equivalent), DPLL, CDCL, WALKSAT and PL-RESOLUTION alike
for (s, satisfiable) in [("FALSE", false), ("TRUE", true), ("A & FALSE", false), ("A | FALSE", true), ("A | TRUE", true), ("~FALSE", true)]
    local sentence = expr(s);
    local cnf = to_conjunctive_normal_form(sentence);
    @test tt_entails(sentence, cnf) && tt_entails(cnf, sentence);
    @test pl_resolution(PropositionalKnowledgeBase(sentence), Expression("FALSE")) == !satisfiable;
    for model in (dpll_satisfiable(sentence), cdcl_satisfiable(sentence), walksat(conjuncts(cnf), max_flips=100, rng=MersenneTwister(1)))
        @test (model !== false && model !== nothing) == satisfiable;
        satisfiable && @test pl_true(sentence, model=merge(Dict(x=>false for x in proposition_symbols(sentence)), model));
    end
end
