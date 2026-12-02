using Test;

using Random;

using aima;

#The following game tests are from the aima-python doctest

@test minimax_decision("A", Figure52Game()) == "A1";

@test alphabeta_full_search("A", Figure52Game()) == "A1";

@test alphabeta_search("A", Figure52Game()) == "A1";

@test play_game(Figure52Game(), alphabeta_player, alphabeta_player) == 3;

# [Figure 5.11] Monte Carlo tree search finds the winning move (X: (1, 1), (3, 3); O: (1, 2), (3, 2))
let ttt = TicTacToeGame(), state = ttt.initial
    for move in [(1, 1), (1, 2), (3, 3), (3, 2)]
        state = aima.result(ttt, state, move);
    end
    @test monte_carlo_tree_search(state, ttt) == (2, 2);
    # O to move after X plays (3, 1): O wins by completing the middle row (1, 2), (2, 2), (3, 2)
    state = aima.result(ttt, state, (3, 1));
    @test monte_carlo_tree_search(state, ttt) == (2, 2);
end

# deep enough, iterative deepening agrees with the full alpha-beta search
for (state, move) in (("A", "A1"), ("B", "B1"), ("C", "C1"), ("D", "D3"))
    @test iterative_deepening_alphabeta_search(state, Figure52Game(), max_depth=3) == move;
end

let ttt = TicTacToeGame(), state = ttt.initial
    for move in [(1, 1), (1, 2), (3, 3), (3, 2)]
        state = aima.result(ttt, state, move);
    end
    # X wins with (2, 2) at once, or later with another move of the same utility (ties go to the first move)
    @test iterative_deepening_alphabeta_search(state, ttt, max_depth=9) == alphabeta_search(state, ttt, d=9);
    # with no time left it still returns the move of the depth-1 search
    @test iterative_deepening_alphabeta_search(state, ttt, time_limit=0) in actions(ttt, state);
end

# a Monte Carlo tree search player never loses to a random player
@test play_game(TicTacToeGame(), monte_carlo_tree_search_player, random_player) >= 0;

#=

    The following tests may fail sometimes because the tests run on random behavior.

    However, the results of tests that fail does not imply something is wrong.

=#

randf52_result = play_game(Figure52Game(), random_player, random_player);
@test randf52_result in (3, 12, 8, 2, 4, 6, 14, 5);

randttt_result = play_game(TicTacToeGame(), random_player, random_player);
@test randttt_result in (-1, 0, 1);

# The following tests are ported from the aima-python tests of games.py

for (state, move) in (("A", "A1"), ("B", "B1"), ("C", "C1"), ("D", "D3"))
    @test minimax_decision(state, Figure52Game()) == move;
    @test alphabeta_full_search(state, Figure52Game()) == move;
    @test alphabeta_search(state, Figure52Game()) == move;
end

let ttt = TicTacToeGame(), state = ttt.initial
    for move in [(1, 1), (1, 2), (3, 3), (3, 2)]
        state = aima.result(ttt, state, move);
    end
    @test minimax_decision(state, ttt) == (2, 2);
    @test alphabeta_full_search(state, ttt) == (2, 2);
    @test minimax_player(ttt, state) == (2, 2);
    # X never loses when it plays first with the full alpha-beta search
    @test play_game(TicTacToeGame(), ((g, s) -> alphabeta_full_search(s, g)), random_player) >= 0;
end

# Connect Four drops the pieces from the top: the first legal moves are the 7 squares of the
# bottom row, and a piece there opens the square above it
let c4 = ConnectFourGame()
    @test sort(aima.actions(c4, c4.initial)) == [(x, 6) for x in 1:7];
    local state = aima.result(c4, c4.initial, (4, 6));
    @test (4, 5) in aima.actions(c4, state) && !((4, 4) in aima.actions(c4, state));
end

let gomoku = GomokuGame()
    @test (gomoku.h, gomoku.v, gomoku.k) == (15, 16, 5) && length(aima.actions(gomoku, gomoku.initial)) == 240;
end

# the extended tree of Fig. 5.2, with the utilities of its 27 leaves
let game = Figure52ExtendedGame(Dict(i=>Float64((7 * i) % 11) for i in 13:39))
    @test minimax_decision(0, game) == alphabeta_full_search(0, game);
    @test minimax_decision(0, game) in ["l", "m", "r"];
end

# [Section 5.5] a stochastic game: MAX plays "safe" (utility 2), "risky" (a fair coin gives 10 or -10)
# or "gamble" (a fair coin gives the MIN node G1, with the leaves 9 and 8, or G0, with -1 and -1.5)
struct CoinGame <: AbstractStochasticGame
    initial::String
end

coin_moves = Dict("S"=>Dict("safe"=>"T2", "risky"=>"R", "gamble"=>"G"),
                "G1"=>Dict("low"=>"T8", "high"=>"T9"), "G0"=>Dict("low"=>"Tm1.5", "high"=>"Tm1"));
coin_outcomes = Dict(("R", "H")=>"T10", ("R", "T")=>"Tm10", ("G", "H")=>"G1", ("G", "T")=>"G0");
coin_utilities = Dict("T2"=>2.0, "T10"=>10.0, "Tm10"=>-10.0, "T8"=>8.0, "T9"=>9.0, "Tm1.5"=>-1.5, "Tm1"=>-1.0);

aima.actions(game::CoinGame, state::String) = sort(collect(keys(get(coin_moves, state, Dict()))));
aima.result(game::CoinGame, state::String, move::String) = coin_moves[state][move];
aima.terminal_test(game::CoinGame, state::String) = haskey(coin_utilities, state);
aima.utility(game::CoinGame, state::String, player::String) = (player == "MAX") ? coin_utilities[state] : -coin_utilities[state];
aima.to_move(game::CoinGame, state::String) = startswith(state, "G") ? "MIN" : "MAX";
aima.chances(game::CoinGame, state::String) = ["H", "T"];
aima.outcome(game::CoinGame, state::String, chance::String) = get(coin_outcomes, (state, chance), state);
aima.probability(game::CoinGame, chance::String) = 0.5;

let game = CoinGame("S")
    # safe is worth 2, risky 0 and gamble 0.5 * min(8, 9) + 0.5 * min(-1.5, -1) = 3.25
    @test expectiminimax("S", game) == "gamble";
    @test expectiminimax_player(game, "S") == "gamble";
end

# Backgammon: the 21 rolls of two dice, and the moves for a roll
let bg = BackgammonGame()
    @test length(chances(bg, bg.initial)) == 21;
    @test isapprox(sum(probability(bg, c) for c in chances(bg, bg.initial)), 1.0);
    @test sum(p["W"] for p in bg.initial.board) == 15 && sum(p["B"] for p in bg.initial.board) == 15;
    local state = outcome(bg, bg.initial, (6, 5));
    @test state.chance == (-6, -5);
    local moves = aima.actions(bg, state);
    # white can move a checker from 24 to 18 and one from 13 to 8, but not from 24 to 19,
    # which holds 5 black checkers
    @test (24, 13) in moves && !((13, 24) in moves);
    local next = aima.result(bg, state, (24, 13));
    @test next.board[18]["W"] == 1 && next.board[8]["W"] == 4 && next.board[13]["W"] == 4 && next.board[24]["W"] == 1;
    @test aima.to_move(bg, next) == "B" && !aima.terminal_test(bg, next);
    @test checkers_at_home(bg, next.board, "W") == 5;
    @test is_point_open(bg, "W", Dict("W"=>0, "B"=>1)) && !is_point_open(bg, "W", Dict("W"=>0, "B"=>2));
end

# [Section 5.1] a game is defined by implementing the methods of AbstractGame: here the take-away game,
# where the players take 1 or 2 of the stones in turn and the one who takes the last stone wins;
# the state is the string "<stones>,<player to move>"
struct TakeAwayGame <: AbstractGame
    initial::String
end

take_away_stones(state::String) = parse(Int64, split(state, ",")[1]);
aima.to_move(game::TakeAwayGame, state::String) = String(split(state, ",")[2]);
aima.actions(game::TakeAwayGame, state::String) = [string(k) for k in 1:min(2, take_away_stones(state))];
aima.result(game::TakeAwayGame, state::String, move::String) =
    string(take_away_stones(state) - parse(Int64, move), ",", (aima.to_move(game, state) == "MAX") ? "MIN" : "MAX");
aima.terminal_test(game::TakeAwayGame, state::String) = (take_away_stones(state) == 0);
# when no stone is left, the player to move has lost
aima.utility(game::TakeAwayGame, state::String, player::String) =
    (take_away_stones(state) == 0) ? ((aima.to_move(game, state) == player) ? -1 : 1) : 0;

let game = TakeAwayGame("4,MAX")
    @test game isa AbstractGame;
    # from 4 stones MAX takes 1 and leaves a multiple of 3, a lost position for MIN
    @test minimax_decision("4,MAX", game) == "1" && alphabeta_full_search("4,MAX", game) == "1";
    @test minimax_decision("5,MAX", game) == "2";
    @test play_game(game, alphabeta_player, alphabeta_player) == 1;
    # from 3 stones every move loses
    @test play_game(TakeAwayGame("3,MAX"), alphabeta_player, alphabeta_player) == -1;
end

# Edge cases

# a single legal move is the decision of every search, and wins at once
let game = TakeAwayGame("1,MAX")
    @test minimax_decision("1,MAX", game) == "1" && alphabeta_full_search("1,MAX", game) == "1";
    @test alphabeta_search("1,MAX", game) == "1" && random_player(game, "1,MAX") == "1";
    @test play_game(game, random_player, random_player) == 1;
end

# when every move loses, the ties go to the first move
let game = TakeAwayGame("3,MAX")
    @test minimax_decision("3,MAX", game) == "1" && alphabeta_full_search("3,MAX", game) == "1";
    @test iterative_deepening_alphabeta_search("3,MAX", game, max_depth=1) == "1";
end

# a tic-tac-toe board with one square left (no line is complete): every search plays it, and
# the game is a draw
let ttt = TicTacToeGame(), state = ttt.initial
    for move in [(1, 1), (1, 2), (1, 3), (2, 2), (2, 1), (2, 3), (3, 2), (3, 1)]
        state = aima.result(ttt, state, move);
    end
    @test aima.actions(ttt, state) == [(3, 3)] && !aima.terminal_test(ttt, state);
    @test minimax_decision(state, ttt) == (3, 3) && alphabeta_search(state, ttt, d=0) == (3, 3);
    @test monte_carlo_tree_search(state, ttt, N=10, rng=MersenneTwister(1)) == (3, 3);
    local final = aima.result(ttt, state, (3, 3));
    @test aima.terminal_test(ttt, final) && aima.utility(ttt, final, "X") == 0 && aima.utility(ttt, final, "O") == 0;
end

# the empty board is not terminal and worth 0; a move on an occupied square leaves the state unchanged
let ttt = TicTacToeGame(), state = aima.result(ttt, ttt.initial, (2, 2))
    @test !aima.terminal_test(ttt, ttt.initial) && aima.utility(ttt, ttt.initial, "X") == 0;
    @test aima.result(ttt, state, (2, 2)) === state;
end

# with no move left, expectiminimax returns nothing
let game = CoinGame("S")
    @test expectiminimax("T2", game) === nothing;
end

# at a terminal state no move is defined: every search and the random player return nothing, and a
# game that starts at a terminal state is over before any move
let game = TakeAwayGame("0,MAX")
    @test minimax_decision("0,MAX", game) === nothing && alphabeta_full_search("0,MAX", game) === nothing;
    @test alphabeta_search("0,MAX", game) === nothing && iterative_deepening_alphabeta_search("0,MAX", game) === nothing;
    @test monte_carlo_tree_search("0,MAX", game, N=10, rng=MersenneTwister(1)) === nothing;
    @test random_player(game, "0,MAX") === nothing;
    @test play_game(game, random_player, random_player) == -1;
end
let ttt = TicTacToeGame(), state = ttt.initial
    for move in [(1, 1), (2, 1), (1, 2), (2, 2), (1, 3)]
        state = aima.result(ttt, state, move);
    end
    @test aima.terminal_test(ttt, state) && aima.utility(ttt, state, "X") == 1;
    @test minimax_decision(state, ttt) === nothing && alphabeta_search(state, ttt) === nothing;
    @test random_player(ttt, state, rng=MersenneTwister(1)) === nothing;
end

# MCTS with no playouts expands no move, and with a single legal move plays it whatever the seed
let game = TakeAwayGame("1,MAX")
    @test monte_carlo_tree_search("1,MAX", game, N=0, rng=MersenneTwister(1)) === nothing;
    @test all(monte_carlo_tree_search("1,MAX", game, N=5, rng=MersenneTwister(seed)) == "1" for seed in 1:10);
    @test iterative_deepening_alphabeta_search("1,MAX", game) == "1";
end

# the random player draws every legal move and only legal moves
let game = TakeAwayGame("5,MAX"), rng = MersenneTwister(2)
    @test Set(random_player(game, "5,MAX", rng=rng) for _ in 1:50) == Set(["1", "2"]);
end

# expectiminimax: a single move is the decision, ties keep the first move, and a chance event of
# probability 1 makes the chance node worth its outcome alone
struct SureCoinGame <: AbstractStochasticGame
    initial::String
    p_heads::Float64
end
aima.actions(game::SureCoinGame, state::String) = aima.actions(CoinGame("S"), state);
aima.result(game::SureCoinGame, state::String, move::String) = coin_moves[state][move];
aima.terminal_test(game::SureCoinGame, state::String) = haskey(coin_utilities, state);
aima.utility(game::SureCoinGame, state::String, player::String) = aima.utility(CoinGame("S"), state, player);
aima.to_move(game::SureCoinGame, state::String) = startswith(state, "G") ? "MIN" : "MAX";
aima.chances(game::SureCoinGame, state::String) = ["H", "T"];
aima.outcome(game::SureCoinGame, state::String, chance::String) = get(coin_outcomes, (state, chance), state);
aima.probability(game::SureCoinGame, chance::String) = (chance == "H") ? game.p_heads : 1 - game.p_heads;
let sure = SureCoinGame("S", 1.0), never = SureCoinGame("S", 0.0)
    # heads for sure: risky is worth 10, more than gamble (8) and safe (2)
    @test expectiminimax("S", sure) == "risky";
    # tails for sure: risky is worth -10 and gamble -1.5, so safe (2) is best
    @test expectiminimax("S", never) == "safe";
    # from the MIN node G1 the only moves lead to the leaves 8 and 9
    @test expectiminimax("G1", sure) == "low";
    # with tails for sure the game ends at a tails leaf whatever MAX plays
    @test all(play_game(never, random_player, random_player, rng=MersenneTwister(seed)) in (2.0, -10.0, -1.5, -1.0) for seed in 1:10);
end
let game = TakeAwayGame("3,MAX")
    # every move loses: the tie goes to the first move, as for minimax
    @test alphabeta_search("3,MAX", game) == "1";
end

# [Section 5.5] expectiminimax on a game whose chance event is certain: a single move is the
# decision, and two moves of the same expected value give the first one in the order of the actions
struct TableStochasticGame <: AbstractStochasticGame
    initial::String
    moves::Dict{String, Dict{String, String}}
    utilities::Dict{String, Float64}
end
aima.actions(game::TableStochasticGame, state::String) = sort(collect(keys(get(game.moves, state, Dict{String, String}()))));
aima.result(game::TableStochasticGame, state::String, move::String) = game.moves[state][move];
aima.terminal_test(game::TableStochasticGame, state::String) = haskey(game.utilities, state);
aima.utility(game::TableStochasticGame, state::String, player::String) = game.utilities[state];
aima.to_move(game::TableStochasticGame, state::String) = "MAX";
aima.chances(game::TableStochasticGame, state::String) = ["sure"];
aima.outcome(game::TableStochasticGame, state::String, chance::String) = state;
aima.probability(game::TableStochasticGame, chance::String) = 1.0;
let single = TableStochasticGame("S", Dict("S"=>Dict("only"=>"T")), Dict("T"=>-3.0)),
    tied = TableStochasticGame("S", Dict("S"=>Dict("a"=>"Ta", "b"=>"Tb", "c"=>"Tc")), Dict("Ta"=>1.0, "Tb"=>4.0, "Tc"=>4.0))
    @test expectiminimax("S", single) == "only";
    @test expectiminimax("S", tied) == "b";
end
