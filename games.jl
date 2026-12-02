
import Base.display;

using Random;

export AbstractGame, Figure52Game, TicTacToeGame, ConnectFourGame,
        TicTacToeState, ConnectFourState,
        minimax_decision, alphabeta_full_search, alphabeta_search, iterative_deepening_alphabeta_search,
        MonteCarloTreeSearchNode, ucb, monte_carlo_tree_search, monte_carlo_tree_search_player,
        display,
        random_player, alphabeta_player, play_game,
        GomokuGame, Figure52ExtendedGame,
        AbstractStochasticGame, chances, outcome, probability, expectiminimax,
        BackgammonState, BackgammonGame, get_all_moves, checkers_at_home, is_point_open,
        move_checker, is_legal_move,
        minimax_player, expectiminimax_player, query_player;

abstract type AbstractGame end;

#=

    Game is an abstract game that contains an initial state.

    Games have a corresponding utility function, terminal test, set of legal moves, and transition model.

=#

struct Game <: AbstractGame
    initial::String

    function Game(initial_state::String)
        return new(initial_state);
    end
end

function actions(game::T, state::String) where {T <: AbstractGame}
    println("actions() is not implemented yet for ", typeof(game), "!");
    nothing;
end

function result(game::T, state::String, move::String) where {T <: AbstractGame}
    println("result() is not implemented yet for ", typeof(game), "!");
    nothing;
end

function utility(game::T, state::String, player::String) where {T <: AbstractGame}
    println("utility() is not implemented yet for ", typeof(game), "!");
    nothing;
end

function terminal_test(game::T, state::String) where {T <: AbstractGame}
    if (length(actions(game, state)) == 0)
        return true;
    else
        return false;
    end
end

function to_move(game::T, state::String) where {T <: AbstractGame}
    println("to_move() is not implemented yet for ", typeof(game), "!");
    nothing;
end

function display(game::T, state::String) where {T <: AbstractGame}
    println(state);
end

#=

    Figure52Game is the game represented by the game tree in Fig. 5.2.

=#
struct Figure52Game <: AbstractGame
    initial::String
    nodes::Dict
    utilities::Dict

    function Figure52Game()
        return new("A", Dict([
                            Pair("A", Dict("A1"=>"B",  "A2"=>"C",  "A3"=>"D")),
                            Pair("B", Dict("B1"=>"B1", "B2"=>"B2", "B3"=>"B3")),
                            Pair("C", Dict("C1"=>"C1", "C2"=>"C2", "C3"=>"C3")),
                            Pair("D", Dict("D1"=>"D1", "D2"=>"D2", "D3"=>"D3")),
                            ]),
                        Dict([
                            Pair("B1", 3),
                            Pair("B2", 12),
                            Pair("B3", 8),
                            Pair("C1", 2),
                            Pair("C2", 4),
                            Pair("C3", 6),
                            Pair("D1", 14),
                            Pair("D2", 5),
                            Pair("D3", 2),
                            ]));
    end
end

function actions(game::Figure52Game, state::String)
    # sorted, so the order of the moves does not depend on how a Dict hashes its keys
    return sort(collect(keys(get(game.nodes, state, Dict()))));
end

function result(game::Figure52Game, state::String, move::String)
    return game.nodes[state][move];
end

function utility(game::Figure52Game, state::String, player::String)
    if (player == "MAX")
        return game.utilities[state];
    else
        return -game.utilities[state];
    end
end

function terminal_test(game::Figure52Game, state::String)
    return !(state in ["A", "B", "C", "D"]);
end

function to_move(game::Figure52Game, state::String)
    return if_((state in ["B", "C", "D"]), "MIN", "MAX");
end

struct TicTacToeState
    turn::String
    utility::Int64
    board::Dict
    moves::AbstractVector

    function TicTacToeState(turn::String, utility::Int64, board::Dict, moves::AbstractVector)
        return new(turn, utility, board, moves);
    end
end

#=

    TicTacToeGame is a AbstractGame implementation of the Tic-tac-toe game.

=#
struct TicTacToeGame <: AbstractGame
    initial::TicTacToeState
    h::Int64
    v::Int64
    k::Int64

    function TicTacToeGame(initial::TicTacToeState)
        return new(initial, 3, 3, 3);
    end

    function TicTacToeGame()
        return new(TicTacToeState("X", 0, Dict(), collect((x, y) for x in 1:3 for y in 1:3)), 3, 3, 3);
    end

    function TicTacToeGame(h::Int64, v::Int64, k::Int64)
        return new(TicTacToeState("X", 0, Dict(), collect((x, y) for x in 1:h for y in 1:v)), h, v, k);
    end
end

function actions(game::TicTacToeGame, state::TicTacToeState)
    return state.moves;
end

function result(game::TicTacToeGame, state::TicTacToeState, move::Tuple{Signed, Signed})
    if (!(move in state.moves))
        return state;
    end
    local board::Dict = copy(state.board);
    board[move] = state.turn;
    local moves::Array{eltype(state.moves), 1} = collect(state.moves);
    for (i, element) in enumerate(moves)
        if (element == move)
            deleteat!(moves, i);
            break;
        end
    end
    return TicTacToeState(if_((state.turn == "X"), "O", "X"), compute_utility(game, board, move, state.turn), board, moves);
end

function utility(game::TicTacToeGame, state::TicTacToeState, player::String)
    return if_((player == "X"), state.utility, -state.utility);
end

function terminal_test(game::TicTacToeGame, state::TicTacToeState)
    return ((state.utility != 0) || (length(state.moves) == 0));
end

function to_move(game::TicTacToeGame, state::TicTacToeState)
    return state.turn;
end

function display(game::TicTacToeGame, state::TicTacToeState)
    for x in 1:game.h
        for y in 1:game.v
            print(get(state.board, (x, y), "."));
        end
        println();
    end
end

function compute_utility(game::TicTacToeGame, board::Dict, move::Tuple{Signed, Signed}, player::String)
    if (k_in_row(game, board, move, player, (0, 1)) ||
        k_in_row(game, board, move, player, (1, 0)) ||
        k_in_row(game, board, move, player, (1, -1)) ||
        k_in_row(game, board, move, player, (1, 1)))
        return if_((player == "X"), 1, -1);
    else
        return 0;
    end
end

function k_in_row(game::TicTacToeGame, board::Dict, move::Tuple{Signed, Signed}, player::String, delta::Tuple{Signed, Signed})
    local delta_x::Int64 = Int64(getindex(delta, 1));
    local delta_y::Int64 = Int64(getindex(delta, 2));
    local x::Int64 = Int64(getindex(move, 1));
    local y::Int64 = Int64(getindex(move, 2));
    local n::Int64 = Int64(0);
    while (get(board, (x,y), nothing) == player)
        n = n + 1;
        x = x + delta_x;
        y = y + delta_y;
    end
    x = Int64(getindex(move, 1));
    y = Int64(getindex(move, 2));
    while (get(board, (x,y), nothing) == player)
        n = n + 1;
        x = x - delta_x;
        y = y - delta_y;
    end
    n = n - 1;  #remove the duplicate check on get(board, move, nothing)
    return n >= game.k;
end

const ConnectFourState = TicTacToeState;

#=

    ConnectFourGame is a AbstractGame implementation of the Connect Four game.

=#
struct ConnectFourGame <: AbstractGame
    initial::ConnectFourState
    h::Int64
    v::Int64
    k::Int64

    function ConnectFourGame(initial::ConnectFourState)
        return new(initial, 7, 6, 4);
    end

    function ConnectFourGame()
        return new(ConnectFourState("X", 0, Dict(), collect((x, y) for x in 1:7 for y in 1:6)), 7, 6, 4);
    end
end

function actions(game::ConnectFourGame, state::ConnectFourState)
    return collect((x, y) for (x, y) in state.moves if ((y == game.v) || haskey(state.board, (x, y + 1))));
end

function result(game::ConnectFourGame, state::ConnectFourState, move::Tuple{Signed, Signed})
    if (!(move in state.moves))
        return state;
    end
    local board::Dict = copy(state.board);
    board[move] = state.turn;
    local moves::Array{eltype(state.moves), 1} = collect(state.moves);
    for (i, element) in enumerate(moves)
        if (element == move)
            deleteat!(moves, i);
            break;
        end
    end
    return ConnectFourState(if_((state.turn == "X"), "O", "X"), compute_utility(game, board, move, state.turn), board, moves);
end

function utility(game::ConnectFourGame, state::ConnectFourState, player::String)
    return if_((player == "X"), state.utility, -state.utility);
end

function terminal_test(game::ConnectFourGame, state::ConnectFourState)
    return ((state.utility != 0) || (length(state.moves) == 0));
end

function to_move(game::ConnectFourGame, state::ConnectFourState)
    return state.turn;
end

function display(game::ConnectFourGame, state::ConnectFourState)
    for x in 1:game.h
        for y in 1:game.v
            print(get(state.board, (x, y), "."));
        end
        println();
    end
end

function compute_utility(game::ConnectFourGame, board::Dict, move::Tuple{Signed, Signed}, player::String)
    if (k_in_row(game, board, move, player, (0, 1)) ||
        k_in_row(game, board, move, player, (1, 0)) ||
        k_in_row(game, board, move, player, (1, -1)) ||
        k_in_row(game, board, move, player, (1, 1)))
        return if_((player == "X"), 1, -1);
    else
        return 0;
    end
end

function k_in_row(game::ConnectFourGame, board::Dict, move::Tuple{Signed, Signed}, player::String, delta::Tuple{Signed, Signed})
    local delta_x::Int64 = Int64(getindex(delta, 1));
    local delta_y::Int64 = Int64(getindex(delta, 2));
    local x::Int64 = Int64(getindex(move, 1));
    local y::Int64 = Int64(getindex(move, 2));
    local n::Int64 = Int64(0);
    while (get(board, (x,y), nothing) == player)
        n = n + 1;
        x = x + delta_x;
        y = y + delta_y;
    end
    x = Int64(getindex(move, 1));
    y = Int64(getindex(move, 2));
    while (get(board, (x,y), nothing) == player)
        n = n + 1;
        x = x - delta_x;
        y = y - delta_y;
    end
    n = n - 1;  #remove the duplicate check on get(board, move, nothing)
    return n >= game.k;
end

function minimax_max_value(game::T, player::String, state) where {T <: AbstractGame}
    if (terminal_test(game, state))
        return utility(game, state, player)
    end
    local v::Float64 = -Inf64;
    v = reduce(max, vcat(v, collect(minimax_min_value(game, player, result(game, state, action))
                                    for action in actions(game, state))));
    return v;
end

function minimax_min_value(game::T, player::String, state) where {T <: AbstractGame}
    if (terminal_test(game, state))
        return utility(game, state, player);
    end
    local v::Float64 = Inf64;
    v = reduce(min, vcat(v, collect(minimax_max_value(game, player, result(game, state, action))
                                    for action in actions(game, state))));
    return v;
end

"""
    minimax_decision(state, game)

Calculate the best move by searching through moves, all the way to the leaves (terminal states) (Fig 5.3).
"""
function minimax_decision(state, game::T) where {T <: AbstractGame}
    if (terminal_test(game, state))
        return nothing;     # no move is defined at a terminal state
    end
    local player = to_move(game, state);
    return argmax(collect(actions(game, state)),
                    (action -> minimax_min_value(game, player, result(game, state, action))));
end

function alphabeta_full_search_max_value(game::T, player::String, state, alpha::Number, beta::Number) where {T <: AbstractGame}
	if (terminal_test(game, state))
		return utility(game, state, player)
	end
	local v::Float64 = -Inf64;
	for action in actions(game, state)
		v = max(v, alphabeta_full_search_min_value(game, player, result(game, state, action), alpha, beta));
        if (v >= beta)
            return v;
        end
        alpha = max(alpha, v);
	end
	return v;
end

function alphabeta_full_search_min_value(game::T, player::String, state, alpha::Number, beta::Number) where {T <: AbstractGame}
    if (terminal_test(game, state))
        return utility(game, state, player);
    end
    local v::Float64 = Inf64;
    for action in actions(game, state)
        v = min(v, alphabeta_full_search_max_value(game, player, result(game, state, action), alpha, beta));
        if (v <= alpha)
            return v;
        end
        beta = min(beta, v);
    end
    return v;
end

"""
    alphabeta_full_search(state, game)

Search the given game to find the best action using alpha-beta pruning (Fig 5.7).
"""
function alphabeta_full_search(state, game::T) where {T <: AbstractGame}
    if (terminal_test(game, state))
        return nothing;     # no move is defined at a terminal state
    end
    local player::String = to_move(game, state);
    # the root is a MAX node whose alpha grows with the best value found, as in MAX-VALUE, so that
    # the later moves are searched with the window (best, +inf); a tie keeps the first move
    local best_action, best_value = nothing, -Inf64;
    for action in actions(game, state)
        local v = alphabeta_full_search_min_value(game, player, result(game, state, action), best_value, Inf64);
        if (best_action === nothing || v > best_value)
            best_action, best_value = action, v;
        end
    end
    return best_action;
end

function alphabeta_search_max_value(game::T, player::String, cutoff_test_fn::Function, evaluation_fn::Function, state::String, alpha::Number, beta::Number, depth::Int64) where {T <: AbstractGame}
    if (cutoff_test_fn(state, depth))
        return evaluation_fn(state);
    end
    local v::Float64 = -Inf64;
    for action in actions(game, state)
        v = max(v, alphabeta_search_min_value(game, player, cutoff_test_fn, evaluation_fn, result(game, state, action), alpha, beta, depth + 1));
        if (v >= beta)
            return v;
        end
        alpha = max(alpha, v);
    end
    return v;
end

function alphabeta_search_max_value(game::T, player::String, cutoff_test_fn::Function, evaluation_fn::Function, state::TicTacToeState, alpha::Number, beta::Number, depth::Int64) where {T <: AbstractGame}
    if (cutoff_test_fn(state, depth))
        return evaluation_fn(state);
    end
    local v::Float64 = -Inf64;
    for action in actions(game, state)
        v = max(v, alphabeta_search_min_value(game, player, cutoff_test_fn, evaluation_fn, result(game, state, action), alpha, beta, depth + 1));
        if (v >= beta)
            return v;
        end
        alpha = max(alpha, v);
    end
    return v;
end

function alphabeta_search_min_value(game::T, player::String, cutoff_test_fn::Function, evaluation_fn::Function, state::String, alpha::Number, beta::Number, depth::Int64) where {T <: AbstractGame}
    if (cutoff_test_fn(state, depth))
        return evaluation_fn(state);
    end
    local v::Float64 = Inf64;
    for action in actions(game, state)
        v = min(v, alphabeta_search_max_value(game, player, cutoff_test_fn, evaluation_fn, result(game, state, action), alpha, beta, depth + 1));
        if (v <= alpha)
            return v;
        end
        beta = min(beta, v);
    end
    return v;
end

function alphabeta_search_min_value(game::T, player::String, cutoff_test_fn::Function, evaluation_fn::Function, state::TicTacToeState, alpha::Number, beta::Number, depth::Int64) where {T <: AbstractGame}
    if (cutoff_test_fn(state, depth))
        return evaluation_fn(state);
    end
    local v::Float64 = Inf64;
    for action in actions(game, state)
        v = min(v, alphabeta_search_max_value(game, player, cutoff_test_fn, evaluation_fn, result(game, state, action), alpha, beta, depth + 1));
        if (v <= alpha)
            return v;
        end
        beta = min(beta, v);
    end
    return v;
end

"""
    alphabeta_search(state, game)

Search the given game to find the best action using alpha-beta pruning. However, this function also uses a
cutoff test to cut off the search early and apply a heuristic evaluation function to turn nonterminal
states into terminal states.
"""
function alphabeta_search(state::String, game::T; d::Int64=4, cutoff_test_fn::Union{Nothing, Function}=nothing, evaluation_fn::Union{Nothing, Function}=nothing) where {T <: AbstractGame}
    if (terminal_test(game, state))
        return nothing;     # no move is defined at a terminal state
    end
    local player::String = to_move(game, state);
    if (typeof(cutoff_test_fn) <: Nothing)
        cutoff_test_fn = (function(state::String, depth::Int64; dvar::Int64=d, relevant_game::AbstractGame=game)
                            return ((depth > dvar) || terminal_test(relevant_game, state));
                        end);
    end
    if (typeof(evaluation_fn) <: Nothing)
        evaluation_fn = (function(state::String, ; relevant_game::AbstractGame=game, relevant_player::String=player)
                            return utility(relevant_game, state, relevant_player);
                        end);
    end
    return argmax(actions(game, state),
                    (function(action::String,; relevant_game::AbstractGame=game, relevant_state::String=state, relevant_player::String=player, cutoff_test::Function=cutoff_test_fn, eval_fn::Function=evaluation_fn)
                        return alphabeta_search_min_value(relevant_game, relevant_player, cutoff_test, eval_fn, result(relevant_game, relevant_state, action), -Inf64, Inf64, 0);
                    end));
end

function alphabeta_search(state::TicTacToeState, game::T; d::Int64=4, cutoff_test_fn::Union{Nothing, Function}=nothing, evaluation_fn::Union{Nothing, Function}=nothing) where {T <: AbstractGame}
    if (terminal_test(game, state))
        return nothing;     # no move is defined at a terminal state
    end
    local player::String = to_move(game, state);
    if (typeof(cutoff_test_fn) <: Nothing)
        cutoff_test_fn = (function(state::TicTacToeState, depth::Int64; dvar::Int64=d, relevant_game::AbstractGame=game)
                            return ((depth > dvar) || terminal_test(relevant_game, state));
                        end);
    end
    if (typeof(evaluation_fn) <: Nothing)
        evaluation_fn = (function(state::TicTacToeState, ; relevant_game::AbstractGame=game, relevant_player::String=player)
                            return utility(relevant_game, state, relevant_player);
                        end);
    end
    return argmax(actions(game, state),
                    (function(action::Tuple{Signed, Signed},; relevant_game::AbstractGame=game, relevant_state::TicTacToeState=state, relevant_player::String=player, cutoff_test::Function=cutoff_test_fn, eval_fn::Function=evaluation_fn)
                        return alphabeta_search_min_value(relevant_game, relevant_player, cutoff_test, eval_fn, result(relevant_game, relevant_state, action), -Inf64, Inf64, 0);
                    end));
end

"""
    iterative_deepening_alphabeta_search(state, game; time_limit=1.0, max_depth=50, evaluation_fn=nothing)

Run alphabeta_search with the depth limits 1, 2, 3, ... and return the move of the deepest
search completed when time_limit seconds have passed (or when max_depth is reached), so that
the program always has a move ready, however much time it is given (Section 5.3.2).
"""
function iterative_deepening_alphabeta_search(state, game::T; time_limit::Real=1.0, max_depth::Int64=50,
                                            evaluation_fn::Union{Nothing, Function}=nothing) where {T <: AbstractGame}
    local start::Float64 = time();
    local best_action = nothing;
    for d in 1:max_depth
        best_action = alphabeta_search(state, game, d=d, evaluation_fn=evaluation_fn);
        if (time() - start > time_limit)
            break;
        end
    end
    return best_action;
end

#=

    MonteCarloTreeSearchNode is a node of the Monte Carlo search tree: it keeps the state, the

    parent node, the number of wins 'U' (from the point of view of the player who moved into it)

    out of 'N' playouts, and the children nodes with the moves that lead to them.

=#
mutable struct MonteCarloTreeSearchNode
    state::Any
    parent::Union{Nothing, MonteCarloTreeSearchNode}
    U::Float64
    N::Int64
    children::Vector{Pair{MonteCarloTreeSearchNode, Any}}

    function MonteCarloTreeSearchNode(state; parent::Union{Nothing, MonteCarloTreeSearchNode}=nothing)
        return new(state, parent, 0.0, 0, Vector{Pair{MonteCarloTreeSearchNode, Any}}());
    end
end

"""
    ucb(n::MonteCarloTreeSearchNode; C::Float64=1.4)

Return the UCB1 score of the node 'n' (exploitation plus C-weighted exploration term); an
unvisited node scores infinity, so that it is selected first.
"""
function ucb(n::MonteCarloTreeSearchNode; C::Float64=1.4)
    if (n.N == 0)
        return Inf;
    end
    return (n.U / n.N) + (C * sqrt(log(n.parent.N) / n.N));
end

"""
    monte_carlo_tree_search(state, game::T; N::Int64=1000, rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractGame}

Choose a move by running 'N' iterations of the Monte Carlo tree search (Fig. 5.11) from the
given state: select a leaf by UCB, expand it, simulate a random playout from one of its
children, and back the result up to the root. Return the move whose node has the highest
number of playouts, or 'nothing' when no move was expanded (a terminal state, or N = 0).
"""
function monte_carlo_tree_search(state, game::T; N::Int64=1000, rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractGame}
    local select = (function(n::MonteCarloTreeSearchNode)   # select a leaf node in the tree
                        while (!isempty(n.children))
                            local best::MonteCarloTreeSearchNode = first(n.children[1]);
                            for (child, move) in n.children
                                if (ucb(child) > ucb(best))
                                    best = child;
                                end
                            end
                            n = best;
                        end
                        return n;
                    end);
    local expand = (function(n::MonteCarloTreeSearchNode)   # add all the children of the leaf node
                        if (isempty(n.children) && !terminal_test(game, n.state))
                            for move in actions(game, n.state)
                                push!(n.children, Pair{MonteCarloTreeSearchNode, Any}(MonteCarloTreeSearchNode(result(game, n.state, move), parent=n), move));
                            end
                        end
                        return select(n);
                    end);
    local simulate = (function(s)     # the utility of a random playout for the player who moved into s
                        local player::String = to_move(game, s);
                        while (!terminal_test(game, s))
                            s = result(game, s, rand(rng, collect(actions(game, s))));
                        end
                        return -utility(game, s, player);
                    end);
    local back_propagate = (function(n::Union{Nothing, MonteCarloTreeSearchNode}, u::Number)
                                while (!(n === nothing))
                                    if (u > 0)
                                        n.U = n.U + u;
                                    end
                                    n.N = n.N + 1;
                                    n = n.parent;
                                    u = -u;
                                end
                                nothing;
                            end);
    local root::MonteCarloTreeSearchNode = MonteCarloTreeSearchNode(state);
    for i in 1:N
        local leaf::MonteCarloTreeSearchNode = select(root);
        local child::MonteCarloTreeSearchNode = expand(leaf);
        local u::Number = simulate(child.state);
        back_propagate(child, u);
    end
    if (isempty(root.children))
        return nothing;     # a terminal state, or N = 0: no move was expanded
    end
    local best::Pair = root.children[1];
    for p in root.children
        if (first(p).N > first(best).N)
            best = p;
        end
    end
    return last(best);
end

function monte_carlo_tree_search_player(game::T, state) where {T <: AbstractGame}
    return monte_carlo_tree_search(state, game);
end

function alphabeta_player(game::T, state::String) where {T <: AbstractGame}
    return alphabeta_search(state, game);
end

function alphabeta_player(game::T, state::TicTacToeState) where {T <: AbstractGame}
    return alphabeta_search(state, game);
end

function play_game(game::T, players::Vararg{Function}) where {T <: AbstractGame}
    state = game.initial;
    if (terminal_test(game, state))
        return utility(game, state, to_move(game, game.initial));
    end
    while (true)
        for player in players
            move = player(game, state);
            state = result(game, state, move);
            if (terminal_test(game, state))
                return utility(game, state, to_move(game, game.initial));
            end
        end
    end
end


"""
    GomokuGame(;h::Int64=15, v::Int64=16, k::Int64=5)

Return the Gomoku game (five in a row), a TicTacToeGame on a 'h'x'v' board with 'k' in a row.
"""
GomokuGame(;h::Int64=15, v::Int64=16, k::Int64=5) = TicTacToeGame(h, v, k);

#=

    Figure52ExtendedGame is a game tree like the one of Fig. 5.2 but one ply deeper: the nodes

    0 to 12 have the moves "l", "m" and "r" to the nodes 3i + 1, 3i + 2 and 3i + 3, and the

    utilities of the leaves 13 to 39 are given by the dictionary 'utilities'.

=#
struct Figure52ExtendedGame <: AbstractGame
    initial::Int64
    utilities::Dict{Int64, Float64}

    function Figure52ExtendedGame(utilities::Dict=Dict{Int64, Float64}())
        return new(0, Dict{Int64, Float64}(utilities));
    end
end

actions(game::Figure52ExtendedGame, state::Int64) = (0 <= state <= 12) ? ["l", "m", "r"] : String[];

result(game::Figure52ExtendedGame, state::Int64, move::String) = 3 * state + Dict("l"=>1, "m"=>2, "r"=>3)[move];

utility(game::Figure52ExtendedGame, state::Int64, player::String) = (player == "MAX") ? game.utilities[state] : -game.utilities[state];

terminal_test(game::Figure52ExtendedGame, state::Int64) = !(0 <= state <= 12);

to_move(game::Figure52ExtendedGame, state::Int64) = (state in (1, 2, 3)) ? "MIN" : "MAX";

#=

    AbstractStochasticGame is a game whose moves depend on chance events (section 5.5), e.g.,

    the roll of the dice: its implementations define chances(), outcome() and probability()

    besides the methods of AbstractGame.

=#
abstract type AbstractStochasticGame <: AbstractGame end;

"""
    chances(game::AbstractStochasticGame, state)

Return the array of the chance events that can occur in the given state.
"""
function chances(game::AbstractStochasticGame, state)
    error("chances() is not implemented yet for ", typeof(game), "!");
end

"""
    outcome(game::AbstractStochasticGame, state, chance)

Return the state that results from the chance event 'chance' in the given state.
"""
function outcome(game::AbstractStochasticGame, state, chance)
    error("outcome() is not implemented yet for ", typeof(game), "!");
end

"""
    probability(game::AbstractStochasticGame, chance)

Return the probability of the chance event 'chance'.
"""
function probability(game::AbstractStochasticGame, chance)
    error("probability() is not implemented yet for ", typeof(game), "!");
end

"""
    expectiminimax(state, game::AbstractStochasticGame)

Return the best move for the player to move in the given state, which already holds the
outcome of the chance event (e.g., the dice), by the expectiminimax value (section 5.5,
Fig. 5.11): the chance nodes after each move are worth the expected value of their outcomes.
"""
function expectiminimax(state, game::AbstractStochasticGame)
    local player = to_move(game, state);
    local max_value, min_value, chance_node;
    max_value = function(s)
        if (terminal_test(game, s))
            return utility(game, s, player);
        end
        return reduce(max, (chance_node(s, a) for a in actions(game, s)), init=-Inf64);
    end
    min_value = function(s)
        if (terminal_test(game, s))
            return utility(game, s, player);
        end
        return reduce(min, (chance_node(s, a) for a in actions(game, s)), init=Inf64);
    end
    chance_node = function(s, action)
        local res = result(game, s, action);
        if (terminal_test(game, res))
            return utility(game, res, player);
        end
        local expected_value::Float64 = 0.0;
        for chance in chances(game, res)
            local out = outcome(game, res, chance);
            local value = (to_move(game, out) == player) ? max_value(out) : min_value(out);
            expected_value = expected_value + value * probability(game, chance);
        end
        return expected_value;
    end
    local moves = collect(actions(game, state));
    return isempty(moves) ? nothing : argmax(moves, (a -> chance_node(state, a)));
end

"""
    play_game(game::AbstractStochasticGame, players::Vararg{Function}; rng::AbstractRNG=RandomDeviceInstance)

Play the stochastic game: before each move a chance event is drawn with its probability, then the
player moves. Return the utility of the final state for the player who moves first.
"""
function play_game(game::AbstractStochasticGame, players::Vararg{Function}; rng::AbstractRNG=RandomDeviceInstance)
    local state = game.initial;
    if (terminal_test(game, state))
        return utility(game, state, to_move(game, game.initial));
    end
    while (true)
        for player in players
            # the chance event is drawn with its probability, so an event of probability 0 never occurs
            local events = collect(chances(game, state));
            local r::Float64 = rand(rng) * sum(probability(game, c) for c in events);
            local i = findfirst(>(r), cumsum([probability(game, c) for c in events]));
            state = outcome(game, state, events[(i === nothing) ? findlast(c -> probability(game, c) > 0, events) : i]);
            if (terminal_test(game, state))
                return utility(game, state, to_move(game, game.initial));
            end
            local move = player(game, state);
            state = result(game, state, move);
            if (terminal_test(game, state))
                return utility(game, state, to_move(game, game.initial));
            end
        end
    end
end

struct BackgammonState
    turn::String
    utility::Int64
    board::Vector{Dict{String, Int64}}
    moves::Vector{Tuple}
    chance::Union{Nothing, Tuple{Int64, Int64}}
end

#=

    BackgammonGame is the game of backgammon (section 5.5): each player moves his 15 checkers

    by the numbers on two dice and wins by moving all of them off the board. The points of the

    board are numbered from 1 to 24, a move is the tuple of the points of the two checkers to

    move, and white ("W") moves towards point 1 while black ("B") moves towards point 24.

=#
struct BackgammonGame <: AbstractStochasticGame
    initial::BackgammonState
    allow_bear_off::Dict{String, Bool}
    direction::Dict{String, Int64}

    function BackgammonGame()
        local board = [Dict("W"=>0, "B"=>0) for _ in 1:24];
        board[1]["B"] = board[24]["W"] = 2;
        board[6]["W"] = board[19]["B"] = 5;
        board[8]["W"] = board[17]["B"] = 3;
        board[12]["B"] = board[13]["W"] = 5;
        local game = new(BackgammonState("W", 0, board, Tuple[], nothing),
                        Dict("W"=>false, "B"=>false), Dict("W"=>-1, "B"=>1));
        return new(BackgammonState("W", 0, board, get_all_moves(game, board, "W"), nothing),
                    game.allow_bear_off, game.direction);
    end
end

"""
    get_all_moves(game::BackgammonGame, board::AbstractVector, player::String)

Return all the ways of choosing the points of two checkers of 'player' to move.
"""
function get_all_moves(game::BackgammonGame, board::AbstractVector, player::String)
    local taken = [i for (i, point) in enumerate(board) if (point[player] > 0)];
    if (checkers_at_home(game, board, player) == 1)
        return Tuple[(first(taken),)];
    end
    local moves = Tuple[(i, j) for i in taken for j in taken if (i != j)];
    return vcat(moves, Tuple[(i, i) for (i, point) in enumerate(board) if (point[player] >= 2)]);
end

"""
    checkers_at_home(game::BackgammonGame, board::AbstractVector, player::String)

Return the number of checkers of 'player' in his home board.
"""
function checkers_at_home(game::BackgammonGame, board::AbstractVector, player::String)
    return sum(board[i][player] for i in ((player == "W") ? (1:7) : (18:24)));
end

"""
    is_point_open(game::BackgammonGame, player::String, point::Dict)

Return whether 'player' can move a checker to the point, i.e., whether it holds at most one
checker of the opponent.
"""
is_point_open(game::BackgammonGame, player::String, point::Dict) = point[(player == "W") ? "B" : "W"] <= 1;

"""
    move_checker(game::BackgammonGame, board::AbstractVector, start::Int64, steps::Int64, player::String)

Move a checker of 'player' from the point 'start' by 'steps' points, off the board if the
destination is not a point of the board.
"""
function move_checker(game::BackgammonGame, board::AbstractVector, start::Int64, steps::Int64, player::String)
    local dest = start + steps;
    board[start][player] = board[start][player] - 1;
    if (1 <= dest <= 24)
        board[dest][player] = board[dest][player] + 1;
        if (checkers_at_home(game, board, player) == 15)
            game.allow_bear_off[player] = true;
        end
    end
    nothing;
end

"""
    is_legal_move(game::BackgammonGame, board::AbstractVector, start::Tuple, steps::Tuple, player::String)

Return whether moving the checkers at the points 'start' by the dice 'steps' is legal: each
destination must be open, and a checker may leave the board only when all the checkers of the
player are in his home board.
"""
function is_legal_move(game::BackgammonGame, board::AbstractVector, start::Tuple, steps::Tuple, player::String)
    for (i, (s, d)) in enumerate(zip(start, steps))
        local dest = s + d;
        if ((1 <= dest <= 24) ? !is_point_open(game, player, board[dest]) : !game.allow_bear_off[player])
            return false;
        end
        if (i < length(start))
            move_checker(game, board, s, d, player);
        end
    end
    return true;
end

function actions(game::BackgammonGame, state::BackgammonState)
    if (length(state.moves) == 1 && length(first(state.moves)) == 1)
        return state.moves;
    end
    return [move for move in state.moves if is_legal_move(game, deepcopy(state.board), move, state.chance, state.turn)];
end

function result(game::BackgammonGame, state::BackgammonState, move::Tuple)
    local board = deepcopy(state.board);
    local player = state.turn;
    for (i, point) in enumerate(move)
        move_checker(game, board, point, state.chance[i], player);
    end
    local next_player = (player == "W") ? "B" : "W";
    local u = all(board[i][player] == 0 for i in 1:24) ? ((player == "W") ? 1 : -1) : 0;
    return BackgammonState(next_player, u, board, get_all_moves(game, board, next_player), nothing);
end

utility(game::BackgammonGame, state::BackgammonState, player::String) = (player == "W") ? state.utility : -state.utility;

terminal_test(game::BackgammonGame, state::BackgammonState) = (state.utility != 0);

to_move(game::BackgammonGame, state::BackgammonState) = state.turn;

"""
    chances(game::BackgammonGame, state::BackgammonState)

Return the 21 distinct rolls of two dice.
"""
chances(game::BackgammonGame, state::BackgammonState) = [(i, j) for i in 1:6 for j in i:6];

function outcome(game::BackgammonGame, state::BackgammonState, chance::Tuple)
    local d = game.direction[state.turn];
    return BackgammonState(state.turn, state.utility, state.board, state.moves, (d * chance[1], d * chance[2]));
end

probability(game::BackgammonGame, chance::Tuple) = (chance[1] == chance[2]) ? 1/36 : 1/18;

function display(game::BackgammonGame, state::BackgammonState)
    println("current state : ");
    for (i, point) in enumerate(state.board)
        println("point : ", i, "\tW : ", point["W"], "    B : ", point["B"]);
    end
    println("to play : ", state.turn);
end

"""
    random_player(game::AbstractGame, state; rng::AbstractRNG=RandomDeviceInstance)

Return a random legal move, or 'nothing' if there is none or the state is terminal.
"""
function random_player(game::AbstractGame, state; rng::AbstractRNG=RandomDeviceInstance)
    local moves = terminal_test(game, state) ? [] : collect(actions(game, state));
    return isempty(moves) ? nothing : rand(rng, moves);
end

"""
    minimax_player(game::AbstractGame, state)

Return the move of the full minimax search (Fig. 5.3).
"""
minimax_player(game::AbstractGame, state) = minimax_decision(state, game);

"""
    expectiminimax_player(game::AbstractStochasticGame, state)

Return the move of the expectiminimax search (section 5.5).
"""
expectiminimax_player(game::AbstractStochasticGame, state) = expectiminimax(state, game);

"""
    query_player(game::AbstractGame, state)

Return the move typed on the standard input, after displaying the state and the legal moves.
"""
function query_player(game::AbstractGame, state)
    println("current state:");
    display(game, state);
    local moves = collect(actions(game, state));
    println("available moves: ", moves);
    if (isempty(moves))
        println("no legal moves: passing turn to next player");
        return nothing;
    end
    while (true)
        local line = strip(readline());
        for move in moves
            if (string(move) == line)
                return move;
            end
        end
        println("illegal move, try again");
    end
end
