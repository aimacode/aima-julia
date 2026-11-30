include("../aima.jl");

using Test;

using Main.aima;

# The following game theory tests are ported from the aima-python tests of game_theory.py

# the prisoner's dilemma, rows and columns 1 = testify and 2 = refuse, as [Ali (row), Bo (column)]
ali = [-5 0; -10 -1];
bo = [-5 -10; 0 -1];
pennies = [1 -1; -1 1];

@test dominates(ali, 1, 2) && !dominates(ali, 2, 1);
@test dominant_strategy(ali) == 1 && dominant_strategy(permutedims(bo)) == 1;
@test dominant_strategy(pennies) === nothing;
@test iterated_dominance(ali, bo) == ([1], [1]);
@test iterated_dominance(pennies, -pennies) == ([1, 2], [1, 2]);

@test pure_nash_equilibria(ali, bo) == [(1, 1)];
@test pure_nash_equilibria(pennies, -pennies) == [];
@test pure_nash_equilibria([2 0; 0 1], [2 0; 0 1]) == [(1, 1), (2, 2)];
@test pure_nash_equilibria([2 0; 0 1], [1 0; 0 2]) == [(1, 1), (2, 2)];
@test pure_nash_equilibria([3 0; 2 2], [3 2; 0 2]) == [(1, 1), (2, 2)];

# two-finger Morra: the value is -1/12 with the mixed strategy [7/12, 5/12]
let (value, row_strategy, col_strategy) = solve_zero_sum_game([2 -3; -3 4])
    @test value ≈ -1/12 && row_strategy ≈ [7/12, 5/12] && col_strategy ≈ [7/12, 5/12];
end

let (value, row_strategy, col_strategy) = solve_zero_sum_game(pennies)
    @test isapprox(value, 0, atol=1e-9) && row_strategy ≈ [0.5, 0.5] && col_strategy ≈ [0.5, 0.5];
end

# Exercise 17.17 of the 3rd edition: rock, paper, scissors, fire and water
let (value, row_strategy, col_strategy) = solve_zero_sum_game([0 -1 1 -1 1; 1 0 -1 -1 1; -1 1 0 -1 1; 1 1 1 0 -1; -1 -1 -1 1 0])
    @test isapprox(value, 0, atol=1e-9);
    @test row_strategy ≈ [1/9, 1/9, 1/9, 1/3, 1/3] && col_strategy ≈ [1/9, 1/9, 1/9, 1/3, 1/3];
end

# a saddle point: the value 3 is attained by row 1 against column 2
let (value, row_strategy, col_strategy) = solve_zero_sum_game([4 3; 2 1])
    @test value ≈ 3 && row_strategy ≈ [1, 0] && col_strategy ≈ [0, 1];
end

# the glove market: players 1 and 2 hold a left glove, player 3 a right glove
gloves(coalition) = min(length(intersect(Set([1, 2]), coalition)), length(intersect(Set([3]), coalition)));

let phi = shapley_value([1, 2, 3], gloves)
    @test phi[1] ≈ 1/6 && phi[2] ≈ 1/6 && phi[3] ≈ 2/3;
    @test sum(values(phi)) ≈ gloves(Set([1, 2, 3]));
end

@test is_in_core([1, 2, 3], gloves, Dict(1=>0, 2=>0, 3=>1));
@test !is_in_core([1, 2, 3], gloves, Dict(1=>0.5, 2=>0, 3=>0.5));

condorcet_paradox = [["a", "b", "c"], ["c", "a", "b"], ["b", "c", "a"]];
election = vcat(fill(["a", "b", "c"], 4), fill(["b", "c", "a"], 3), fill(["c", "b", "a"], 2));

@test plurality_winner(election) == "a";
@test borda_winner(election) == "b";
@test condorcet_winner(election) == "b";
@test condorcet_winner(condorcet_paradox) === nothing;

@test vickrey_auction(Dict("a"=>10, "b"=>8, "c"=>5)) == ("a", 8);

let costs = Dict(("painter", "paint")=>10, ("painter", "wire")=>nothing,
                ("cheap_painter", "paint")=>7, ("cheap_painter", "wire")=>nothing,
                ("electrician", "paint")=>nothing, ("electrician", "wire")=>5)
    @test contract_net(["paint", "wire"], ["painter", "cheap_painter", "electrician"], ((a, t) -> costs[(a, t)])) ==
            Dict("paint"=>("cheap_painter", 7), "wire"=>("electrician", 5));
    @test contract_net(["fly"], ["painter"], ((a, t) -> nothing)) == Dict("fly"=>nothing);
end

@test all(alternating_offers_bargaining(0.5, 0.5) .≈ (1/1.5, 0.5/1.5));
@test all(alternating_offers_bargaining(0.0, 0.0) .≈ (1, 0));
let (share_a, share_b) = alternating_offers_bargaining(0.9, 0.5)
    @test share_a > share_b && share_a + share_b ≈ 1;
end
