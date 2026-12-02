using Test;

using Random;

using aima;

# Exercises of chapter 8 (First-Order Logic), checked by forward and backward chaining

E(s::String) = expr(s);

# the values bound to the variable v by the answers of a query
bound_values(answers, v::Expression) = Set(aima.full_substitute(theta, v) for theta in answers);

answers_bc(kb, q::String, v::String) = bound_values(fol_bc_ask(kb, E(q)), E(v));

answers_fc(kb, q::String, v::String) = bound_values(fol_fc_ask(kb, E(q)), E(v));

@testset "ch08_ex17" begin
    # 8-First-Order-Logic/ex_17
    local parents = [("George", "Elizabeth"), ("Mum", "Elizabeth"), ("George", "Margaret"), ("Mum", "Margaret"),
                    ("Spencer", "Diana"), ("Kydd", "Diana"),
                    ("Elizabeth", "Charles"), ("Philip", "Charles"), ("Elizabeth", "Anne"), ("Philip", "Anne"),
                    ("Elizabeth", "Andrew"), ("Philip", "Andrew"), ("Elizabeth", "Edward"), ("Philip", "Edward"),
                    ("Diana", "William"), ("Charles", "William"), ("Diana", "Harry"), ("Charles", "Harry"),
                    ("Anne", "Peter"), ("Mark", "Peter"), ("Anne", "Zara"), ("Mark", "Zara"),
                    ("Andrew", "Beatrice"), ("Sarah", "Beatrice"), ("Andrew", "Eugenie"), ("Sarah", "Eugenie"),
                    ("Edward", "Louise"), ("Sophie", "Louise"), ("Edward", "James"), ("Sophie", "James")];
    local kb = FirstOrderLogicKnowledgeBase(vcat([E("Parent($p, $c)") for (p, c) in parents],
                                                map(E, ["(Parent(g, p) & Parent(p, c)) ==> Grandchild(c, g)",
                                                        "(Parent(g, p) & Grandchild(c, p)) ==> Greatgrandchild(c, g)",
                                                        "Parent(a, c) ==> Ancestor(a, c)",
                                                        "(Parent(a, p) & Ancestor(p, c)) ==> Ancestor(a, c)"])));
    for (q, v) in (("Grandchild(c, Elizabeth)", "c"), ("Greatgrandchild(Zara, g)", "g"), ("Ancestor(a, Eugenie)", "a"))
        @test answers_bc(kb, q, v) == answers_fc(kb, q, v);
    end
    # Elizabeth has 8 grandchildren, Louise and James included, as in the community answer
    @test answers_bc(kb, "Grandchild(c, Elizabeth)", "c") ==
            Set(map(E, ["William", "Harry", "Peter", "Zara", "Beatrice", "Eugenie", "Louise", "James"]));
    @test answers_bc(kb, "Greatgrandchild(Zara, g)", "g") == Set(map(E, ["George", "Mum"]));
    @test answers_bc(kb, "Ancestor(a, Eugenie)", "a") == Set(map(E, ["Andrew", "Sarah", "Elizabeth", "Philip", "George", "Mum"]));
end

# the truth tables of the gates, as facts Gate(inputs..., output)
gate_facts() = vcat([E("And($a, $b, $(a & b))") for a in 0:1 for b in 0:1],
                    [E("Or($a, $b, $(a | b))") for a in 0:1 for b in 0:1],
                    [E("Xor($a, $b, $(a ⊻ b))") for a in 0:1 for b in 0:1]);

# the one-bit full adder of Figure 8.6: sum s and carry c of a, b and the carry in i
const FULL_ADDER = E("(Xor(a, b, x) & Xor(x, i, s) & And(a, b, y) & And(x, i, z) & Or(z, y, c)) ==> Adder(a, b, i, s, c)");

# the four-bit adder: x and y with their least significant bit first, the carry in, the sum and the carry out
const FOUR_BIT_ADDER = E("(Adder(x1, y1, c0, z1, c1) & Adder(x2, y2, c1, z2, c2) & Adder(x3, y3, c2, z3, c3) & Adder(x4, y4, c3, z4, c4)) ==> Adder4(x1, x2, x3, x4, y1, y2, y3, y4, c0, z1, z2, z3, z4, c4)");

bits(n::Int64) = [(n >> k) & 1 for k in 0:3];

function check_four_bit_adder(kb, inputs)
    for (x, y, c) in inputs
        local query = E("Adder4($(join(bits(x), ", ")), $(join(bits(y), ", ")), $c, z1, z2, z3, z4, c4)");
        local answers = fol_bc_ask(kb, query);
        @test length(answers) == 1;
        local value(v) = parse(Int64, aima.full_substitute(answers[1], E(v)).operator);
        @test sum(value("z$k") << (k - 1) for k in 1:4) + (value("c4") << 4) == x + y + c;
    end
end

@testset "ch08_ex33" begin
    # 8-First-Order-Logic/ex_33
    local kb = FirstOrderLogicKnowledgeBase(vcat(gate_facts(), [FULL_ADDER, FOUR_BIT_ADDER]));
    check_four_bit_adder(kb, [(x, y, c) for x in 0:15 for y in 0:15 for c in 0:1]);
    # as in the community answer: 11 + 6 = 17, with the bits 1, 0, 0, 0 and the carry 1
    local answer = only(fol_bc_ask(kb, E("Adder4(1, 1, 0, 1, 0, 1, 1, 0, 0, z1, z2, z3, z4, c4)")));
    @test [aima.full_substitute(answer, E(v)) for v in ("z1", "z2", "z3", "z4", "c4")] == map(E, ["1", "0", "0", "0", "1"]);
end

@testset "ch08_ex34" begin
    # 8-First-Order-Logic/ex_34
    local kb = FirstOrderLogicKnowledgeBase(vcat(gate_facts(), [E("Not(0, 1)"), E("Not(1, 0)"),
                                                                E("(And(i, j, a) & Not(a, o)) ==> Nand(i, j, o)"),
                                                                FULL_ADDER]));
    # the NAND composed of AND and NOT
    for a in 0:1, b in 0:1
        @test answers_bc(kb, "Nand($a, $b, o)", "o") == answers_fc(kb, "Nand($a, $b, o)", "o") == Set([E(string(1 - (a & b)))]);
    end
    # the one-bit adder by backward and by forward chaining
    for a in 0:1, b in 0:1, i in 0:1
        local q = "Adder($a, $b, $i, s, c)";
        for v in ("s", "c")
            @test answers_bc(kb, q, v) == answers_fc(kb, q, v);
        end
        @test answers_bc(kb, q, "s") == Set([E(string((a + b + i) & 1))]);
        @test answers_bc(kb, q, "c") == Set([E(string((a + b + i) >> 1))]);
    end
    # the four-bit adder on a seeded sample of the inputs
    local rng = MersenneTwister(34);
    tell(kb, FOUR_BIT_ADDER);
    check_four_bit_adder(kb, [(rand(rng, 0:15), rand(rng, 0:15), rand(rng, 0:1)) for _ in 1:20]);
end

@testset "ch08_ex6" begin
    # 8-First-Order-Logic/ex_6
    # D^c times, for each predicate of arity k, 2^(D^k) and, for each partial function of arity k,
    # (D + 1)^(D^k) models
    formula(D, c, p, f) = D^c * prod(2^(p[k] * D^k) * (D + 1)^(f[k] * D^k) for k in keys(p));
    function enumerate_models(D, c, p, f)
        local relations = [Iterators.product(fill((true, false), D^k)...) for k in keys(p) for _ in 1:p[k]];
        local functions = [Iterators.product(fill(vcat(collect(1:D), [nothing]), D^k)...) for k in keys(f) for _ in 1:f[k]];
        return count(_ -> true, Iterators.product(Iterators.product(fill(1:D, c)...), relations..., functions...));
    end
    for (D, c, p, f) in ((2, 1, Dict(1=>1), Dict(1=>1)), (2, 2, Dict(1=>1, 2=>1), Dict(1=>0, 2=>0)),
                        (3, 1, Dict(1=>1), Dict(1=>1)), (2, 0, Dict(1=>0, 2=>1), Dict(1=>1, 2=>0)))
        @test enumerate_models(D, c, p, f) == formula(D, c, p, f);     # as in the community answer
    end
end

@testset "ch08_ex13" begin
    # 8-First-Order-Logic/ex_13
    # as in the community answer: the one-directional sentence (b) gives understanding both ways,
    # and with mutual understanding leading to friendship and transitivity, friendship propagates
    local kb = FirstOrderLogicKnowledgeBase(map(E, ["(SpeaksLanguage(x, l) & SpeaksLanguage(y, l)) ==> Understands(x, y)",
                                                    "(Understands(x, y) & Understands(y, x)) ==> Friend(x, y)",
                                                    "(Friend(x, y) & Friend(y, z)) ==> Friend(x, z)",
                                                    "SpeaksLanguage(Ann, Italian)", "SpeaksLanguage(Bob, Italian)",
                                                    "SpeaksLanguage(Bob, Greek)", "SpeaksLanguage(Cid, Greek)"]));
    @test !isempty(fol_fc_ask(kb, E("Understands(Bob, Ann)"))) && !isempty(fol_fc_ask(kb, E("Understands(Ann, Bob)")));
    @test !isempty(fol_fc_ask(kb, E("Friend(Ann, Cid)")));
    @test isempty(fol_fc_ask(kb, E("Understands(Ann, Cid)")));
end

@testset "ch08_ex18" begin
    # 8-First-Order-Logic/ex_18
    # the counter-model of the community answer, restricted to a finite slice: naturals ("n", k)
    # and extra numbers ("a", k), all NatNum
    local N = 12;
    S(x) = (x[1], x[2] + 1);
    function plus(x, y)
        x[1] == "a" && return x;
        for _ in 1:x[2]
            y = S(y);
        end
        return y;
    end
    local domain = [(kind, k) for kind in ("n", "a") for k in 0:(N - 1)];
    local zero = ("n", 0);
    @test all(S(x) != zero for x in domain);
    @test all(S(x) != S(y) for x in domain for y in domain if (x != y));
    @test all(plus(zero, m) == m for m in domain);
    @test all(plus(S(m), n) == S(plus(m, n)) for m in domain for n in domain);
    local one, a0 = ("n", 1), ("a", 0);
    @test plus(a0, one) == a0 && plus(one, a0) == ("a", 1);    # as in the community answer
end
