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
