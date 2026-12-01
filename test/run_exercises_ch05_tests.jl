using Test;

using Random;

using aima;

# Exercises of chapter 5 (Adversarial Search), by the ids of aima-exercises

# a pursuit-evasion game on a small graph: the pursuer P (MAX) and the evader E move in turn
# along an edge; the state is "<P node>,<E node>,<depth>" and the game ends at the capture,
# which is worth more to P the sooner it happens, or at the depth bound, which is worth 0
struct PursuitEvasionGame <: AbstractGame
    initial::String
    graph::Dict{String, Vector{String}}
    bound::Int64
end

pursuit_split(state::String) = (s = split(state, ","); (String(s[1]), String(s[2]), parse(Int64, s[3])));
aima.to_move(game::PursuitEvasionGame, state::String) = iseven(pursuit_split(state)[3]) ? "P" : "E";
aima.terminal_test(game::PursuitEvasionGame, state::String) =
    (((p, e, d) = pursuit_split(state)); p == e || d == game.bound);
function aima.actions(game::PursuitEvasionGame, state::String)
    local p, e, d = pursuit_split(state);
    return sort(game.graph[iseven(d) ? p : e]);
end
function aima.result(game::PursuitEvasionGame, state::String, move::String)
    local p, e, d = pursuit_split(state);
    return iseven(d) ? string(move, ",", e, ",", d + 1) : string(p, ",", move, ",", d + 1);
end
function aima.utility(game::PursuitEvasionGame, state::String, player::String)
    local p, e, d = pursuit_split(state);
    local value = (p == e) ? Float64(game.bound - d + 1) : 0.0;
    return (player == "P") ? value : -value;
end

@testset "ch05_ex3" begin
    # 5-Adversarial-Search/ex_3
    local graph = Dict("a"=>["b", "d"], "b"=>["a", "c"], "c"=>["b", "d"], "d"=>["a", "c", "e"], "e"=>["d"]);
    for bound in 2:6
        local game = PursuitEvasionGame("a,e,0", graph, bound);
        local minimax_value = aima.minimax_max_value(game, "P", game.initial);
        @test aima.alphabeta_full_search_max_value(game, "P", game.initial, -Inf64, Inf64) == minimax_value;
        @test minimax_decision(game.initial, game) == alphabeta_full_search(game.initial, game);
    end
    # with 4 plies the pursuer catches the evader cornered in e
    @test aima.minimax_max_value(PursuitEvasionGame("a,e,0", graph, 4), "P", "a,e,0") > 0;
end

@testset "ch05_ex7" begin
    # 5-Adversarial-Search/ex_7
    # MAX plays the minimax decisions against a MIN that plays at random, with a seeded generator
    local function play_against_random(game, rng, max_decision)
        local state = game.initial;
        local max_player = aima.to_move(game, state);
        while (!aima.terminal_test(game, state))
            local move = (aima.to_move(game, state) == max_player) ? max_decision(state, game) : rand(rng, aima.actions(game, state));
            state = aima.result(game, state, move);
        end
        return aima.utility(game, state, max_player);
    end
    local f52 = Figure52Game();
    local root_value = aima.minimax_max_value(f52, "MAX", f52.initial);
    @test root_value == 3;
    for seed in 1:10
        @test play_against_random(f52, MersenneTwister(seed), minimax_decision) >= root_value;
    end
    # alpha-beta takes the same decisions as minimax, much faster from the empty board
    local ttt = TicTacToeGame();
    root_value = aima.alphabeta_full_search_max_value(ttt, "X", ttt.initial, -Inf64, Inf64);
    @test root_value == 0;
    for seed in 1:3
        @test play_against_random(ttt, MersenneTwister(seed), alphabeta_full_search) >= root_value;
    end
end

# the line game on n squares: A starts on square 1 and B on square n, and each moves to an open
# adjacent square or jumps over the adjacent opponent; A wins (+1) on reaching n and B wins
# (-1) on reaching 1; the state is "<A square>,<B square>,<player to move>"
struct LineGame <: AbstractGame
    initial::String
    n::Int64
end

LineGame(n::Int64) = LineGame(string(1, ",", n, ",A"), n);
line_split(state::String) = (s = split(state, ","); (parse(Int64, s[1]), parse(Int64, s[2]), String(s[3])));
aima.to_move(game::LineGame, state::String) = line_split(state)[3];
aima.terminal_test(game::LineGame, state::String) = (((a, b, p) = line_split(state)); a == game.n || b == 1);
aima.utility(game::LineGame, state::String, player::String) =
    (((a, b, p) = line_split(state)); v = (a == game.n) ? 1 : ((b == 1) ? -1 : 0); (player == "A") ? v : -v);
function aima.actions(game::LineGame, state::String)
    local a, b, p = line_split(state);
    local (x, y) = (p == "A") ? (a, b) : (b, a);
    local moves = String[];
    for dir in (-1, 1)
        local t = (x + dir == y) ? x + 2 * dir : x + dir;
        if (1 <= t <= game.n)
            push!(moves, string(t));
        end
    end
    return moves;
end
function aima.result(game::LineGame, state::String, move::String)
    local a, b, p = line_split(state);
    return (p == "A") ? string(move, ",", b, ",B") : string(a, ",", move, ",A");
end

# minimax that gives the value 0 ("?") to a state already on the path from the root:
# the max and min of the ? with +1 or -1 are the values of the reasoning with loops
function loop_minimax(game, state, player, path::Set)
    if (aima.terminal_test(game, state))
        return aima.utility(game, state, player);
    end
    if (state in path)
        return 0;
    end
    local values = [loop_minimax(game, aima.result(game, state, m), player, union(path, Set([state])))
                    for m in aima.actions(game, state)];
    return (aima.to_move(game, state) == player) ? maximum(values) : minimum(values);
end

@testset "ch05_ex8" begin
    # 5-Adversarial-Search/ex_8
    for n in 3:8
        local game = LineGame(n);
        @test loop_minimax(game, game.initial, "A", Set()) == (iseven(n) ? 1 : -1);
    end
end

# the evaluation 3 X2 + X1 - (3 O2 + O1) of tic-tac-toe, where Xn (On) is the number of lines
# with n X's (O's) and no O (X), and a won game is worth +-100
const ttt_lines = vcat([[(x, y) for y in 1:3] for x in 1:3], [[(x, y) for x in 1:3] for y in 1:3],
                        [[(i, i) for i in 1:3]], [[(i, 4 - i) for i in 1:3]]);

function ttt_evaluation(state::TicTacToeState)
    if (state.utility != 0)
        return 100.0 * state.utility;
    end
    local value = 0.0;
    for line in ttt_lines
        local xs = count(c -> get(state.board, c, nothing) == "X", line);
        local os = count(c -> get(state.board, c, nothing) == "O", line);
        if (os == 0)
            value = value + ((xs == 2) ? 3 : ((xs == 1) ? 1 : 0));
        elseif (xs == 0)
            value = value - ((os == 2) ? 3 : ((os == 1) ? 1 : 0));
        end
    end
    return value;
end

function count_games(game, state, counts::Dict)
    if (aima.terminal_test(game, state))
        counts[state.utility] = get(counts, state.utility, 0) + 1;
        return counts;
    end
    for move in aima.actions(game, state)
        count_games(game, aima.result(game, state, move), counts);
    end
    return counts;
end

@testset "ch05_ex9" begin
    # 5-Adversarial-Search/ex_9
    local ttt = TicTacToeGame();
    # depth-2 minimax with the evaluation: X moves, O replies, then the evaluation
    local function depth2_minimax_move(state)
        local value(move) = (s = aima.result(ttt, state, move);
                            aima.terminal_test(ttt, s) ? ttt_evaluation(s) :
                            minimum(ttt_evaluation(aima.result(ttt, s, reply)) for reply in aima.actions(ttt, s)));
        local moves = aima.actions(ttt, state);
        return moves[findmax(map(value, moves))[2]];
    end
    local cutoff = (s, depth) -> (depth >= 1 || aima.terminal_test(ttt, s));
    local state = ttt.initial;
    for move in [nothing, (2, 2), (1, 1)]
        if (move !== nothing)
            state = aima.result(ttt, state, move);
        end
        if (aima.to_move(ttt, state) == "X")
            @test alphabeta_search(state, ttt, cutoff_test_fn=cutoff, evaluation_fn=ttt_evaluation) == depth2_minimax_move(state);
        end
    end
    # from the empty board, X's best first move by the depth-2 evaluation is the center
    @test alphabeta_search(ttt.initial, ttt, cutoff_test_fn=cutoff, evaluation_fn=ttt_evaluation) == (2, 2);
    # the complete game tree: 255168 games, 131184 won by X, 77904 by O and 46080 drawn
    local counts = count_games(ttt, ttt.initial, Dict());
    @test counts[1] == 131184 && counts[-1] == 77904 && counts[0] == 46080;
    @test sum(values(counts)) == 255168;
end

function count_nodes(game, state)
    return aima.terminal_test(game, state) ? 1 : 1 + sum(count_nodes(game, aima.result(game, state, m)) for m in aima.actions(game, state));
end

@testset "ch05_ex10" begin
    # 5-Adversarial-Search/ex_10
    # with k in a row longer than the board there is no winning set, and every order of the
    # N squares is played to the end: sum over k of N!/(N - k)! nodes
    for (h, v) in ((1, 3), (2, 2), (1, 5), (2, 3))
        local game = TicTacToeGame(h, v, h * v + 1);
        local n = h * v;
        @test count_nodes(game, game.initial) == sum(factorial(n) ÷ factorial(n - k) for k in 0:n);
    end
end

# a game that plays another one with the moves in reverse order
struct ReversedGame{G <: AbstractGame} <: AbstractGame
    game::G
    initial::TicTacToeState
end

aima.actions(g::ReversedGame, s::TicTacToeState) = reverse(collect(aima.actions(g.game, s)));
aima.result(g::ReversedGame, s::TicTacToeState, m::Tuple{Signed, Signed}) = aima.result(g.game, s, m);
aima.terminal_test(g::ReversedGame, s::TicTacToeState) = aima.terminal_test(g.game, s);
aima.utility(g::ReversedGame, s::TicTacToeState, p::String) = aima.utility(g.game, s, p);
aima.to_move(g::ReversedGame, s::TicTacToeState) = aima.to_move(g.game, s);

@testset "ch05_ex11" begin
    # 5-Adversarial-Search/ex_11
    # pieces near the center are worth more, and a won game is worth +-1000
    local function evaluation(game)
        local cx, cy = (game.h + 1) / 2, (game.v + 1) / 2;
        return function(s::TicTacToeState)
            if (s.utility != 0)
                return 1000.0 * s.utility;
            end
            return sum(((p == "X") ? 1 : -1) * (game.h + game.v - abs(x - cx) - abs(y - cy)) for ((x, y), p) in s.board; init=0.0);
        end
    end
    local function minimax_value(game, s, depth, d, eval)
        if (depth > d || aima.terminal_test(game, s))
            return eval(s);
        end
        local values = [minimax_value(game, aima.result(game, s, m), depth + 1, d, eval) for m in aima.actions(game, s)];
        return (aima.to_move(game, s) == "X") ? maximum(values) : minimum(values);
    end
    local rng = MersenneTwister(5);
    for (game, d, plies) in ((ConnectFourGame(), 2, 6), (ConnectFourGame(), 2, 9), (TicTacToeGame(5, 5, 4), 1, 4))
        local state = game.initial;
        for i in 1:plies
            state = aima.result(game, state, rand(rng, aima.actions(game, state)));
        end
        if (aima.terminal_test(game, state) || aima.to_move(game, state) != "X")
            state = aima.result(game, state, first(aima.actions(game, state)));
        end
        @test !aima.terminal_test(game, state);
        local eval = evaluation(game);
        local cutoff = (s, depth) -> (depth > d || aima.terminal_test(game, s));
        local expected = minimax_value(game, state, -1, d, eval);
        local player = aima.to_move(game, state);
        @test player == "X";
        for g in (game, ReversedGame(game, state))
            local value = aima.alphabeta_search_max_value(g, player, cutoff, eval, state, -Inf64, Inf64, -1);
            @test value == expected;
        end
    end
end

# a game tree with chance nodes: the decision nodes are in 'moves' (move i leads to the chance
# node moves[s][i]), the chance nodes in 'outcomes' (the next state and its probability) and the
# leaves in 'leaves'; a chance event is the pair (next state, probability)
struct ChanceTreeGame <: AbstractStochasticGame
    initial::Int64
    moves::Dict{Int64, Vector{Int64}}
    outcomes::Dict{Int64, Vector{Tuple{Int64, Float64}}}
    leaves::Dict{Int64, Float64}
    turn::Dict{Int64, String}
end

aima.actions(g::ChanceTreeGame, s::Int64) = collect(1:length(get(g.moves, s, Int64[])));
aima.result(g::ChanceTreeGame, s::Int64, a::Int64) = g.moves[s][a];
aima.terminal_test(g::ChanceTreeGame, s::Int64) = haskey(g.leaves, s);
aima.utility(g::ChanceTreeGame, s::Int64, p::String) = (p == "MAX") ? g.leaves[s] : -g.leaves[s];
aima.to_move(g::ChanceTreeGame, s::Int64) = get(g.turn, s, "MAX");
aima.chances(g::ChanceTreeGame, s::Int64) = g.outcomes[s];
aima.outcome(g::ChanceTreeGame, s::Int64, c::Tuple{Int64, Float64}) = c[1];
aima.probability(g::ChanceTreeGame, c::Tuple{Int64, Float64}) = c[2];

# MAX chooses among 'branching' moves, a chance node gives 2 outcomes, MIN chooses among
# 'branching' moves, and a chance node gives 2 leaves; leaf(i) is the value of the i-th leaf
function chance_tree(branching::Int64, probability::Function, leaf::Function)
    local moves = Dict{Int64, Vector{Int64}}();
    local outcomes = Dict{Int64, Vector{Tuple{Int64, Float64}}}();
    local leaves = Dict{Int64, Float64}();
    local turn = Dict{Int64, String}(1=>"MAX");
    local next = Ref(2);
    local new_node() = (n = next[]; next[] = n + 1; n);
    local function chance(level)
        local c = new_node();
        local p = probability();
        outcomes[c] = Tuple{Int64, Float64}[];
        for q in (p, 1 - p)
            local child = new_node();
            if (level == 1)
                turn[child] = "MIN";
                moves[child] = [chance(2) for i in 1:branching];
            else
                leaves[child] = leaf(length(leaves) + 1);
            end
            push!(outcomes[c], (child, q));
        end
        return c;
    end
    moves[1] = [chance(1) for i in 1:branching];
    return ChanceTreeGame(1, moves, outcomes, leaves, turn);
end

# the expectiminimax value, by a plain recursion on the tree
function chance_tree_value(g::ChanceTreeGame, s::Int64)
    if (haskey(g.leaves, s))
        return g.leaves[s];
    elseif (haskey(g.outcomes, s))
        return sum(p * chance_tree_value(g, c) for (c, p) in g.outcomes[s]);
    end
    local values = [chance_tree_value(g, c) for c in g.moves[s]];
    return (aima.to_move(g, s) == "MAX") ? maximum(values) : minimum(values);
end

@testset "ch05_ex18" begin
    # 5-Adversarial-Search/ex_18
    # a trivial game as in the figure: 2 moves for MAX, fair coins, 2 moves for MIN; the values
    # of the leaves are taken in left-to-right order
    local leaf_values = [2.0, 2.0, 1.0, 2.0, 0.0, 2.0, -1.0, 0.0];
    local game = ChanceTreeGame(1, Dict(1=>[2, 3], 4=>[8, 9], 5=>[10, 11], 6=>[12, 13], 7=>[14, 15]),
                                Dict(2=>[(4, 0.5), (5, 0.5)], 3=>[(6, 0.5), (7, 0.5)],
                                    8=>[(16, 1.0)], 9=>[(17, 1.0)], 10=>[(18, 1.0)], 11=>[(19, 1.0)],
                                    12=>[(20, 1.0)], 13=>[(21, 1.0)], 14=>[(22, 1.0)], 15=>[(23, 1.0)]),
                                Dict(i + 15=>leaf_values[i] for i in 1:8),
                                Dict(1=>"MAX", 4=>"MIN", 5=>"MIN", 6=>"MIN", 7=>"MIN"));
    local values = [chance_tree_value(game, c) for c in game.moves[1]];
    @test values == [1.5, -0.5];
    @test expectiminimax(1, game) == findmax(values)[2];
end

@testset "ch05_ex20" begin
    # 5-Adversarial-Search/ex_20
    local rng = MersenneTwister(20);
    for trial in 1:20
        local leaf_values = randn(rng, 200);
        local probabilities = rand(rng, 100);
        local k = Ref(0);
        local next_probability() = (k[] = k[] + 1; probabilities[k[]]);
        local game = chance_tree(3, next_probability, i -> leaf_values[i]);
        local a, b = 0.1 + 10 * rand(rng), 20 * randn(rng);
        k[] = 0;
        local transformed = chance_tree(3, next_probability, i -> a * leaf_values[i] + b);
        local move = expectiminimax(1, game);
        @test move == findmax([chance_tree_value(game, c) for c in game.moves[1]])[2];
        @test expectiminimax(1, transformed) == move;
    end
end

# Star1-style alpha-beta for trees with chance nodes: a chance node is cut off as soon as the
# outcomes seen so far, with the rest at the bounds [low, high] of the leaves, decide the comparison
# with alpha or beta; 'counter' counts the leaves evaluated.
function star_alpha_beta(g::ChanceTreeGame, s::Int64, alpha::Float64, beta::Float64, low::Float64, high::Float64, counter::Ref{Int64})
    if (haskey(g.leaves, s))
        counter[] = counter[] + 1;
        return g.leaves[s];
    elseif (haskey(g.outcomes, s))
        local done, rest = 0.0, 1.0;
        for (c, p) in g.outcomes[s]
            rest = rest - p;
            done = done + p * star_alpha_beta(g, c, -Inf, Inf, low, high, counter);
            (done + rest * high <= alpha) && return done + rest * high;
            (done + rest * low >= beta) && return done + rest * low;
        end
        return done;
    end
    local maximizing = (aima.to_move(g, s) == "MAX");
    local v = maximizing ? -Inf : Inf;
    for c in g.moves[s]
        local value = star_alpha_beta(g, c, alpha, beta, low, high, counter);
        if (maximizing)
            v = max(v, value);
            (v >= beta) && return v;
            alpha = max(alpha, v);
        else
            v = min(v, value);
            (v <= alpha) && return v;
            beta = min(beta, v);
        end
    end
    return v;
end

@testset "ch05_ex19" begin
    # 5-Adversarial-Search/ex_19
    local rng = MersenneTwister(19);
    local pruned = 0;
    for trial in 1:30
        # fair coins and integer leaves between -2 and 2
        local game = chance_tree(rand(rng, 2:3), () -> 0.5, i -> Float64(rand(rng, -2:2)));
        local counter = Ref(0);
        @test star_alpha_beta(game, 1, -Inf, Inf, -2.0, 2.0, counter) ≈ chance_tree_value(game, 1);
        @test counter[] <= length(game.leaves);
        pruned = pruned + length(game.leaves) - counter[];
    end
    @test pruned > 0;
end
