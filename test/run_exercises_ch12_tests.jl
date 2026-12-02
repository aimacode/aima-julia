using Test;

using aima;

# Exercises of chapter 12 (Knowledge Representation), by the ids of aima-exercises

# the cards game with 4 aces and 4 kings: a possible world gives the hands of Alice (1), Bob (2)
# and Carlos (3), and a player knows his hand in a world when all the worlds he still considers
# possible, i.e., with the same hands of the other two players, give him the same hand
const card_hands = ["AA", "AK", "KK"];

card_worlds() = [(a, b, c) for a in card_hands for b in card_hands for c in card_hands
                if (count(==('A'), a * b * c) <= 4 && count(==('K'), a * b * c) <= 4)];

indistinguishable(i, w, v) = all(w[j] == v[j] for j in 1:3 if j != i);

knows(i, w, worlds) = all(v[i] == w[i] for v in worlds if indistinguishable(i, w, v));

# the public announcement of player i that he does not know his hand
dont_know(i, worlds) = [w for w in worlds if !knows(i, w, worlds)];

# the hands that player i considers possible in the world w
possible_hands(i, w, worlds) = Set(v[i] for v in worlds if indistinguishable(i, w, v));

@testset "ch12_ex22" begin
    # 12-Knowledge-Representation/ex_22
    @test length(card_worlds()) == 27 - 8;
    # game 1: Alice and Bob do not know; Alice holds A-A, Bob K-K, and Carlos knows he holds A-K
    local worlds = dont_know(2, dont_know(1, card_worlds()));
    @test possible_hands(3, ("AA", "KK", "AK"), worlds) == Set(["AK"]);
    # the other two hands of Carlos were ruled out by the announcements
    @test !(("AA", "KK", "AA") in worlds) && !(("AA", "KK", "KK") in worlds);
    # game 2: Carlos, Alice and Bob do not know; Alice holds K-K, Bob A-K, and Carlos knows
    # on his second turn that he holds A-K
    worlds = dont_know(2, dont_know(1, dont_know(3, card_worlds())));
    @test possible_hands(3, ("KK", "AK", "AK"), worlds) == Set(["AK"]);
    # before the announcements Carlos could not know it
    @test length(possible_hands(3, ("KK", "AK", "AK"), card_worlds())) > 1;
    # in every deal, the players taking turns in the order Alice, Bob, Carlos, someone wins:
    # an announcement either is "I know" or removes worlds
    for w in card_worlds()
        local worlds, turn, winner = card_worlds(), 0, nothing;
        while (winner === nothing && turn < 3 * length(card_worlds()))
            local i = turn % 3 + 1;
            if (knows(i, w, worlds))
                winner = i;
            else
                worlds = dont_know(i, worlds);
            end
            turn = turn + 1;
        end
        @test winner !== nothing;
    end
    # as in the community answer: 19 deals, and in every order of play someone knows his hand at
    # the latest on the 5th turn
    @test length(card_worlds()) == 19;
    local longest = 0;
    for order in ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)), w in card_worlds()
        local worlds, turn = card_worlds(), 0;
        while (!knows(order[turn % 3 + 1], w, worlds))
            worlds = dont_know(order[turn % 3 + 1], worlds);
            turn = turn + 1;
        end
        longest = max(longest, turn + 1);
    end
    @test longest == 5;
end

@testset "ch12_ex16" begin
    # 12-Knowledge-Representation/ex_16
    local roads = [(a, b) for a in aima.get_nodes(aima.romania) for b in keys(aima.get_linked_nodes(aima.romania, a))];
    # Path(x, y, p, n): p is a path of at most n roads from x to y, n in successor notation; the
    # cities of the map are their initials, A for Arad and B for Bucharest
    local kb = FirstOrderLogicKnowledgeBase(vcat([expr(string("Road(", a, ", ", b, ")")) for (a, b) in roads],
                                                [expr("Path(x, x, Cons(x, Nil), n)"),
                                                expr("(Road(x, y) & Path(y, z, p, n)) ==> Path(x, z, Cons(x, p), Succ(n))")]));
    local answers = fol_bc_ask(kb, expr("Path(A, B, p, Succ(Succ(Succ(Zero))))"));
    @test !isempty(answers);
    for theta in answers
        local path, cities = aima.full_substitute(theta, expr("p")), String[];
        while (path.operator == "Cons")
            push!(cities, path.arguments[1].operator);
            path = path.arguments[2];
        end
        @test first(cities) == "A" && last(cities) == "B" && length(cities) <= 4;
        local miles = [aima.get_linked_nodes(aima.romania, a, b=b) for (a, b) in zip(cities[1:(end - 1)], cities[2:end])];
        @test all(m !== nothing for m in miles);
        # 0.02 gallons per mile from a 20-gallon tank
        @test 0.02 * sum(miles) <= 20;
    end
    # as in the community answer: the roads out of Arad, a path the query returns, and a
    # 1000-mile range
    @test Dict(aima.get_linked_nodes(aima.romania, "A")) == Dict("Z"=>75, "S"=>140, "T"=>118);
    @test !isempty(fol_bc_ask(kb, expr("Path(A, B, Cons(A, Cons(S, Cons(F, Cons(B, Nil)))), Succ(Succ(Succ(Zero))))")));
    @test 20 / 0.02 == 1000 >= 140 + 80 + 97 + 101;
end

# Description -> Category [Connector Modifier]*, Modifier -> Attribute [Op Value]
function parse_description(text::String)
    local tokens = [strip(m.match) for m in eachmatch(r"with|and|,|=|>|<|\$?[\d.]+\s*(?:GHz|GB)?|[A-Za-z]+", text)];
    local category, rest, modifiers = tokens[1], tokens[2:end], Tuple[];
    while (!isempty(rest))
        local connector, attribute = rest[1], rest[2];
        @test connector in ("with", "and", ",");
        rest = rest[3:end];
        if (!isempty(rest) && rest[1] in ("=", ">", "<"))
            push!(modifiers, (attribute, rest[1], parse(Float64, replace(rest[2], r"[^\d.]" => ""))));
            rest = rest[3:end];
        else
            push!(modifiers, (attribute, nothing, nothing));
        end
    end
    return category, modifiers;
end

function matches(product::Dict, modifiers)
    local ops = Dict("=" => (==), ">" => (>), "<" => (<));
    return all(haskey(product, attribute) && (op === nothing || ops[op](product[attribute], value))
                for (attribute, op, value) in modifiers);
end

@testset "ch12_ex29" begin
    # 12-Knowledge-Representation/ex_29
    local category, modifiers = parse_description("computer with CPU > 2.5 GHz and price < \$500");
    @test category == "computer";
    @test modifiers == [("CPU", ">", 2.5), ("price", "<", 500.0)];
    local offers = [Dict("CPU"=>3.0, "price"=>450), Dict("CPU"=>2.0, "price"=>300), Dict("CPU"=>3.2, "price"=>700)];
    @test [o for o in offers if matches(o, modifiers)] == [offers[1]];
    @test parse_description("laptop with memory") == ("laptop", [("memory", nothing, nothing)]);
    # as in the community answer: only the first computer, and a modifier may be a bare attribute
    @test parse_description("computer with CPU") == ("computer", [("CPU", nothing, nothing)]);
end

@testset "ch12_ex15" begin
    # 12-Knowledge-Representation/ex_15
    # as in the community answer: Allen's relations between the six intervals, from their dates
    local intervals = Dict("LK"=>((1917, 5, 29), (1963, 11, 22)), "IK"=>((1917, 5, 29), (1919, 5, 29)),
                            "PK"=>((1961, 1, 20), (1963, 11, 22)), "LJ"=>((1908, 8, 27), (1973, 1, 22)),
                            "PJ"=>((1963, 11, 22), (1969, 1, 20)), "LO"=>((1961, 8, 4), (2026, 12, 1)));
    function relation(i, j)
        local (bi, ei), (bj, ej) = intervals[i], intervals[j];
        ei < bj && return "Before";
        ei == bj && return "Meet";
        (bi == bj && ei == ej) && return "Equals";
        (bi == bj && ei < ej) && return "Starts";
        (ei == ej && bi > bj) && return "Finishes";
        (bj < bi && ei < ej) && return "During";
        (bi < bj < ei < ej) && return "Overlap";
        return nothing;
    end
    local expected = [("Starts", "IK", "LK"), ("Finishes", "PK", "LK"), ("During", "LK", "LJ"), ("Meet", "LK", "PJ"),
                        ("Overlap", "LK", "LO"), ("Before", "IK", "PK"), ("During", "IK", "LJ"), ("Before", "IK", "PJ"),
                        ("Before", "IK", "LO"), ("During", "PK", "LJ"), ("Meet", "PK", "PJ"), ("Overlap", "PK", "LO"),
                        ("During", "PJ", "LJ"), ("Overlap", "LJ", "LO"), ("During", "PJ", "LO")];
    @test length(Set(Set([i, j]) for (_, i, j) in expected)) == 15;
    for (rel, i, j) in expected
        @test relation(i, j) == rel;
    end
end

@testset "ch12_ex28" begin
    # 12-Knowledge-Representation/ex_28
    # as in the community answer: compatibility through interfaces, conflicts and replacements
    local kb = FirstOrderLogicKnowledgeBase(map(expr, ["(Accepts(x, k, i) & Provides(y, k, i)) ==> Compatible(y, x)",
                                                    "(InOrder(o, x) & InOrder(o, y) & Accepts(x, k, j) & Provides(y, k, i) & Different(i, j)) ==> Conflict(o, y, x)",
                                                    "(Conflict(o, y, x) & Provides(y, k, i) & Accepts(x, k, j) & Provides(z, k, j)) ==> Replacement(o, y, z)"]));
    for fact in ["Accepts(CamA, Battery, BT40)", "Accepts(CamA, Card, SD)", "Accepts(CamB, Battery, BT60)",
                "Accepts(CamB, Card, CFexpress)", "Provides(Bat1, Battery, BT40)", "Provides(Bat2, Battery, BT60)",
                "Provides(Card1, Card, SD)", "Provides(Card2, Card, CFexpress)", "Different(BT40, BT60)",
                "Different(BT60, BT40)", "Different(SD, CFexpress)", "Different(CFexpress, SD)",
                "InOrder(O1, CamA)", "InOrder(O1, Bat2)"]
        tell(kb, expr(fact));
    end
    answers(q, v) = Set(aima.full_substitute(theta, expr(v)) for theta in fol_bc_ask(kb, expr(q)));
    @test answers("Compatible(y, CamA)", "y") == Set(map(expr, ["Bat1", "Card1"]));
    @test answers("Conflict(O1, y, x)", "y") == Set([expr("Bat2")]);
    @test answers("Replacement(O1, Bat2, z)", "z") == Set([expr("Bat1")]);
end
