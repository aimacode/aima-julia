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
end
