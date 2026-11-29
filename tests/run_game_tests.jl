include("../aimajulia.jl");

using Test;

using Main.aimajulia;

#The following game tests are from the aima-python doctest

@test minimax_decision("A", Figure52Game()) == "A1";

@test alphabeta_full_search("A", Figure52Game()) == "A1";

@test alphabeta_search("A", Figure52Game()) == "A1";

@test play_game(Figure52Game(), alphabeta_player, alphabeta_player) == 3;

# [Figure 5.11] Monte Carlo tree search finds the winning move (X: (1, 1), (3, 3); O: (1, 2), (3, 2))
let ttt = TicTacToeGame(), state = ttt.initial
    for move in [(1, 1), (1, 2), (3, 3), (3, 2)]
        state = aimajulia.result(ttt, state, move);
    end
    @test monte_carlo_tree_search(state, ttt) == (2, 2);
    # O to move after X plays (3, 1): O wins by completing the middle row (1, 2), (2, 2), (3, 2)
    state = aimajulia.result(ttt, state, (3, 1));
    @test monte_carlo_tree_search(state, ttt) == (2, 2);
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
