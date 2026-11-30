include("../aima.jl");

using Test;

using Main.aima;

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

function colorize_testv_doctest_results(result::Bool)
    if (result)
        printstyled("Test Passed\n", color=:green, bold=true);
    else
        printstyled("Test Failed\n", color=:red, bold=true);
    end
end

randf52_result = play_game(Figure52Game(), random_player, random_player);
colorize_testv_doctest_results(randf52_result == 6);
println("Expression: play_game(Figure52Game(), random_player, random_player) == 6");
println("Evaluated: ", randf52_result, " == 6");

randttt_result = play_game(TicTacToeGame(), random_player, random_player);
colorize_testv_doctest_results(randttt_result == 0);
println("Expression: play_game(TicTacToeGame(), random_player, random_player) == 0");
println("Evaluated: ", randttt_result, " == 0");
