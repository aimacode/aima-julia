using Test;

using aima;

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

# MIXED-NASH-EQUILIBRIA: the prisoner's dilemma has only (testify, testify)
let equilibria = mixed_nash_equilibria(ali, bo)
    @test length(equilibria) == 1 && equilibria[1][1] ≈ [1, 0] && equilibria[1][2] ≈ [1, 0];
end

# two-finger Morra as a general-sum game, with the payoff of O the negation of that of E: the
# unique equilibrium is the maximin one, [7/12, 5/12] for both
let equilibria = mixed_nash_equilibria([2 -3; -3 4], -[2 -3; -3 4])
    @test length(equilibria) == 1;
    @test equilibria[1][1] ≈ [7/12, 5/12] && equilibria[1][2] ≈ [7/12, 5/12];
end

# the coordination game: the two pure equilibria and a mixed one, in which each player is
# indifferent, 2 y_1 = y_2 and 2 x_1 = x_2; every equilibrium found is one, as no pure deviation pays
let A = [2 0; 0 1], equilibria = mixed_nash_equilibria(A, A)
    @test length(equilibria) == 3;
    @test equilibria[1] == ([1.0, 0.0], [1.0, 0.0]) && equilibria[2] == ([0.0, 1.0], [0.0, 1.0]);
    @test equilibria[3][1] ≈ [1/3, 2/3] && equilibria[3][2] ≈ [1/3, 2/3];
    for (x, y) in equilibria
        @test maximum(A * y) ≈ x' * A * y && maximum(A' * x) ≈ x' * A * y;
    end
end

# CORE: in the glove market the core is the single point that gives everything to player 3
let x = core_point([1, 2, 3], gloves)
    @test all(isapprox(x[i], v, atol=1e-9) for (i, v) in Dict(1=>0, 2=>0, 3=>1));
    @test is_in_core([1, 2, 3], gloves, x) && !is_core_empty([1, 2, 3], gloves);
end

# in the three-player majority game some pair always gets less than 1, so the core is empty
majority(coalition) = (length(coalition) >= 2) ? 1 : 0;

@test core_point([1, 2, 3], majority) === nothing && is_core_empty([1, 2, 3], majority);

# a superadditive game with a large core: the point found is in it
let v = (c -> length(c)^2)
    @test is_in_core(["a", "b", "c"], v, core_point(["a", "b", "c"], v));
end

# BACKWARD-INDUCTION: [Fig. 5.2] on a zero-sum game backward induction is minimax, MAX plays A1 for
# the value 3 and MIN answers B1, C1 and D3
function as_tree(game::AbstractGame, state)
    if (aima.terminal_test(game, state))
        return (aima.utility(game, state, "MAX"), aima.utility(game, state, "MIN"));
    end
    local player = (aima.to_move(game, state) == "MAX") ? 1 : 2;
    return (player, [a=>as_tree(game, aima.result(game, state, a)) for a in aima.actions(game, state)]);
end

let game = Figure52Game(), (payoffs, strategy) = backward_induction(as_tree(game, game.initial))
    @test payoffs == (3, -3);
    @test strategy == Dict(()=>"A1", ("A1",)=>"B1", ("A2",)=>"C1", ("A3",)=>"D3");
end

# the prisoner's dilemma played in turn, Ali first: refusing never pays
let tree = (1, ["testify"=>(2, ["testify"=>(-5, -5), "refuse"=>(0, -10)]),
                "refuse"=>(2, ["testify"=>(-10, 0), "refuse"=>(-1, -1)])])
    local payoffs, strategy = backward_induction(tree);
    @test payoffs == (-5, -5);
    @test strategy == Dict(()=>"testify", ("testify",)=>"testify", ("refuse",)=>"testify");
end

# a leaf is its own solution
@test backward_induction((1, 2)) == ((1, 2), Dict());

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

# Edge cases

# a game with a single strategy for each player
let one = reshape([5], 1, 1)
    @test dominant_strategy(one) == 1 && iterated_dominance(one, one) == ([1], [1]);
    @test pure_nash_equilibria(one, -one) == [(1, 1)];
    local value, row_strategy, col_strategy = solve_zero_sum_game(one);
    @test value ≈ 5 && row_strategy ≈ [1] && col_strategy ≈ [1];
end

# equal rows dominate each other neither strongly nor weakly, and every cell of a constant game is an equilibrium
let ties = [1 1; 1 1]
    @test !dominates(ties, 1, 2) && !dominates(ties, 1, 2, strongly=false);
    @test dominant_strategy(ties) === nothing && dominant_strategy(ties, strongly=false) === nothing;
    @test pure_nash_equilibria(ties, ties) == [(1, 1), (1, 2), (2, 1), (2, 2)];
end

# a single player gets the value of the grand coalition, which is the only payoff in the core
@test shapley_value([1], (c -> 7.0 * length(c)))[1] ≈ 7;
@test is_in_core([1], (c -> 7.0 * length(c)), Dict(1=>7.0)) && !is_in_core([1], (c -> 7.0 * length(c)), Dict(1=>6.0));

# a single ballot, and a single candidate
@test plurality_winner([["b", "a"]]) == "b" && borda_winner([["b", "a"]]) == "b" && condorcet_winner([["b", "a"]]) == "b";
@test condorcet_winner([["a"], ["a"]]) == "a";

# no agent bids for a task when there are no agents
@test contract_net(["paint"], [], ((a, t) -> 1)) == Dict("paint"=>nothing);

# a player with no patience (discount 0) gets nothing when he does not move first
@test all(alternating_offers_bargaining(0.5, 0.0) .≈ (1, 0));

# two equal strategies dominate each other in no way, so iterated dominance keeps both, and a
# constant zero-sum game has its value with some mixed strategies
let payoff = [3 1; 3 1; 0 0]
    @test iterated_dominance(payoff, -payoff) == ([1, 2], [2]);
    local value, row_strategy, col_strategy = solve_zero_sum_game([2 2; 2 2]);
    @test value ≈ 2 && sum(row_strategy) ≈ 1 && sum(col_strategy) ≈ 1 && all(row_strategy .>= 0) && all(col_strategy .>= 0);
end

# a game where every coalition is worth nothing gives every player a Shapley value of 0, and a
# dummy player that adds nothing to any coalition gets 0 too
@test all(v == 0 for v in values(shapley_value([1, 2, 3], (c -> 0.0))));
@test shapley_value([1, 2], (c -> (1 in c) ? 4.0 : 0.0)) == Dict(1=>4.0, 2=>0.0);

# the three-player majority game (a coalition of two or more is worth 1) has an empty core: no division
# of the grand coalition gives every pair at least 1
let majority(c) = (length(c) >= 2) ? 1.0 : 0.0
    @test !is_in_core([1, 2, 3], majority, Dict(1=>1 / 3, 2=>1 / 3, 3=>1 / 3));
    @test !is_in_core([1, 2, 3], majority, Dict(1=>1.0, 2=>0.0, 3=>0.0));
    @test !is_in_core([1, 2, 3], majority, Dict(1=>0.5, 2=>0.5, 3=>0.0));
end

# contract net: a tie between two bids goes to the first agent
@test contract_net(["paint"], ["ann", "bob"], ((a, t) -> 5)) == Dict("paint"=>("ann", 5));
@test contract_net(["paint"], ["bob", "ann"], ((a, t) -> 5), select=argmax) == Dict("paint"=>("bob", 5));

# the Vickrey auction: a single bidder pays the reserve price, 0 by default, a bid below the
# reserve is not taken, a tie goes to the first bidder in sorted order at the tied price, and
# without bids nothing is sold
@test vickrey_auction(Dict("ann"=>10)) == ("ann", 0);
@test vickrey_auction(Dict("ann"=>10), reserve=5) == ("ann", 5);
@test vickrey_auction(Dict("ann"=>4), reserve=5) == (nothing, nothing);
@test vickrey_auction(Dict("ann"=>10, "bob"=>3), reserve=5) == ("ann", 5);
@test vickrey_auction(Dict("ann"=>10, "bob"=>8), reserve=5) == ("ann", 8);
@test vickrey_auction(Dict("bob"=>10, "ann"=>10)) == ("ann", 10);
@test vickrey_auction(Dict()) == (nothing, nothing);

# voting: no ballots elect nobody, and ties go to the candidate seen first
@test plurality_winner([]) === nothing && borda_winner([]) === nothing && condorcet_winner([]) === nothing;
@test plurality_winner([["a", "b"], ["b", "a"]]) == "a" && plurality_winner([["b", "a"], ["a", "b"]]) == "b";
@test borda_winner([["a", "b"], ["b", "a"]]) == "a";
@test condorcet_winner([["a", "b"], ["b", "a"]]) === nothing;
