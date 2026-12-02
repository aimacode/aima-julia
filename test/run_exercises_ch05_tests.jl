using Test;

using Random;

using aima;

# Exercises of chapter 5 (Adversarial Search), by the ids of aima-exercises

# The pursuit-evasion game of the figure: the map is the path a-b-c-d, with e and f attached to d;
# the pursuer P and the evader E move in turn along an edge, the state being "<player to move>,<P
# node>,<E node>,<time>", and P gets minus the time taken to meet, or -100 if E is still free after
# 'bound' moves.
struct PursuitEvasionGame <: AbstractGame
    initial::String
    bound::Int64
end

const pursuit_map = Dict("a"=>["b"], "b"=>["a", "c"], "c"=>["b", "d"], "d"=>["c", "e", "f"], "e"=>["d"], "f"=>["d"]);

PursuitEvasionGame(pursuer::String, evader::String, bound::Int64) = PursuitEvasionGame(string("P,", pursuer, ",", evader, ",0"), bound);
pursuit_split(state::String) = (s = split(state, ","); (String(s[1]), String(s[2]), String(s[3]), parse(Int64, s[4])));
aima.to_move(game::PursuitEvasionGame, state::String) = pursuit_split(state)[1];
aima.terminal_test(game::PursuitEvasionGame, state::String) = (((w, p, e, t) = pursuit_split(state)); p == e || t >= game.bound);
function aima.actions(game::PursuitEvasionGame, state::String)
    local w, p, e, t = pursuit_split(state);
    return sort(pursuit_map[(w == "P") ? p : e]);
end
function aima.result(game::PursuitEvasionGame, state::String, move::String)
    local w, p, e, t = pursuit_split(state);
    return (w == "P") ? string("E,", move, ",", e, ",", t + 1) : string("P,", p, ",", move, ",", t + 1);
end
function aima.utility(game::PursuitEvasionGame, state::String, player::String)
    local w, p, e, t = pursuit_split(state);
    local value = (p == e) ? -Float64(t) : -100.0;
    return (player == "P") ? value : -value;
end

# the plain recursive minimax value of a state for 'player'
function minimax_value(game, state, player)
    aima.terminal_test(game, state) && return aima.utility(game, state, player);
    local values = [minimax_value(game, aima.result(game, state, a), player) for a in aima.actions(game, state)];
    return (aima.to_move(game, state) == player) ? maximum(values) : minimum(values);
end

@testset "ch05_ex3" begin
    # 5-Adversarial-Search/ex_3
    for (pursuer, evader) in (("a", "f"), ("b", "e"), ("a", "d"))
        local game = PursuitEvasionGame(pursuer, evader, 6);
        local root = minimax_value(game, game.initial, "P");
        for search in (minimax_decision, alphabeta_full_search)
            @test minimax_value(game, aima.result(game, game.initial, search(game.initial, game)), "P") == root;
        end
    end
    # P on b, E on d: the root is worth -4 and P moves to c; cc is -2, de and df are -4, as in the
    # community answer
    local game = PursuitEvasionGame("b", "d", 10);
    @test minimax_value(game, game.initial, "P") == -4;
    @test minimax_decision(game.initial, game) == alphabeta_full_search(game.initial, game) == "c";
    @test minimax_value(game, "E,c,d,1", "P") == -4;
    @test aima.utility(game, "P,c,c,2", "P") == -2;
    @test minimax_value(game, "E,d,e,3", "P") == -4 && minimax_value(game, "E,d,f,3", "P") == -4;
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

# The values for A of every state, by retrograde analysis: a state is won for the mover if some
# move wins, lost if every move loses, and stays undecided (nothing) when play can loop forever.
function loop_aware_values(game::LineGame)
    local states = [string(a, ",", b, ",", w) for w in ("A", "B") for a in 1:game.n for b in 1:game.n if (a != b)];
    local value = Dict{String, Any}(st => (aima.terminal_test(game, st) ? aima.utility(game, st, "A") : nothing) for st in states);
    local changed = true;
    while (changed)
        changed = false;
        for st in states
            (value[st] === nothing) || continue;
            local win = (aima.to_move(game, st) == "A") ? 1 : -1;
            local children = [value[aima.result(game, st, m)] for m in aima.actions(game, st)];
            if (win in children)
                value[st] = win;
            elseif (all(c -> c == -win, children))
                value[st] = -win;
            else
                continue;
            end
            changed = true;
        end
    end
    return value;
end

@testset "ch05_ex8" begin
    # 5-Adversarial-Search/ex_8
    for n in 3:8
        local game = LineGame(n);
        @test loop_minimax(game, game.initial, "A", Set()) == (iseven(n) ? 1 : -1);
    end
    for n in 3:11
        @test loop_aware_values(LineGame(n))[LineGame(n).initial] == (iseven(n) ? 1 : -1);
    end
    # the backed-up values of the tree for n = 4, as in the community answer
    local values = loop_aware_values(LineGame(4));
    @test values["1,4,A"] == values["2,4,B"] == values["2,3,A"] == 1;
    @test values["1,3,B"] == values["1,2,A"] == values["3,2,B"] == -1;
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
    # the twelve positions at depth 2, and the values of the first moves of X by depth-2
    # minimax, as in the community answer
    local depth2 = Dict(((2, 2), (1, 1))=>1, ((2, 2), (1, 2))=>2,
                        ((1, 1), (1, 2))=>1, ((1, 1), (1, 3))=>0, ((1, 1), (2, 2))=>-1,
                        ((1, 1), (2, 3))=>1, ((1, 1), (3, 3))=>0,
                        ((1, 2), (1, 1))=>-1, ((1, 2), (2, 2))=>-2, ((1, 2), (2, 1))=>0,
                        ((1, 2), (3, 1))=>-1, ((1, 2), (3, 2))=>0);
    for ((x, o), expected) in depth2
        @test ttt_evaluation(aima.result(ttt, aima.result(ttt, ttt.initial, x), o)) == expected;
    end
    local value(move) = (s = aima.result(ttt, ttt.initial, move); minimum(ttt_evaluation(aima.result(ttt, s, r)) for r in aima.actions(ttt, s)));
    @test (value((2, 2)), value((1, 1)), value((1, 2))) == (1, -1, -2);
end

# tic-tac-toe generalized to N squares and any winning sets; the state is (player to move, utility,
# squares of X, squares of O, free squares)
struct GeneralizedTicTacToe <: AbstractGame
    initial::Tuple
    winning::Vector{Set{Int64}}
end

GeneralizedTicTacToe(n::Int64, winning) = GeneralizedTicTacToe(("X", 0, Set{Int64}(), Set{Int64}(), collect(1:n)), collect(Set{Int64}, winning));
aima.actions(g::GeneralizedTicTacToe, s::Tuple) = s[5];
function aima.result(g::GeneralizedTicTacToe, s::Tuple, m::Int64)
    local mine = union((s[1] == "X") ? s[3] : s[4], Set([m]));
    local won = any(issubset(w, mine) for w in g.winning);
    local u = won ? ((s[1] == "X") ? 1 : -1) : 0;
    local free = [q for q in s[5] if (q != m)];
    return (s[1] == "X") ? ("O", u, mine, s[4], free) : ("X", u, s[3], mine, free);
end
aima.terminal_test(g::GeneralizedTicTacToe, s::Tuple) = (s[2] != 0 || isempty(s[5]));
aima.utility(g::GeneralizedTicTacToe, s::Tuple, p::String) = (p == "X") ? s[2] : -s[2];
aima.to_move(g::GeneralizedTicTacToe, s::Tuple) = s[1];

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
    # as in the community answer: N squares without winning sets give the sum of N!/(N - k)!
    # nodes, and two winning pairs on 5 squares shrink the tree to 262 nodes
    @test [count_nodes(g, g.initial) for g in (GeneralizedTicTacToe(n, Set{Int64}[]) for n in 1:6)] == [2, 5, 16, 65, 326, 1957];
    local winning = GeneralizedTicTacToe(5, [Set([1, 2]), Set([3, 4])]);
    @test count_nodes(winning, winning.initial) == 262;
    # the largest N searched in the time at 2 * 10^9 instructions per second and 100 N instructions
    # per node, visiting all the nodes or their square root
    tree_size(n) = sum(factorial(big(n)) ÷ factorial(big(n - k)) for k in 0:n);
    largest(seconds, visited) = maximum(n for n in 1:39 if visited(tree_size(n)) * 100 * n <= 2e9 * seconds);
    @test [largest(t, identity) for t in (1, 60, 3600)] == [9, 11, 12];
    @test [largest(t, sqrt) for t in (1, 60, 3600)] == [14, 17, 20];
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

# *-alpha-beta (section 5.5): expectiminimax with alpha-beta at the decision nodes and, at a chance
# node, a window for each child derived from the bounds [low, high] of the leaf values; a node is a
# number (a leaf), ("max" or "min", children) or ("chance", [(probability, child), ...]).
function star_alpha_beta(node, alpha, beta, low, high, counter::Ref{Int64})
    if (node isa Number)
        counter[] = counter[] + 1;
        return node;
    end
    local kind, children = node;
    if (kind == "chance")
        local done, rest = 0.0, 1.0;
        for (p, child) in children
            rest = rest - p;
            local lower = (alpha - done - rest * high) / p;
            local upper = (beta - done - rest * low) / p;
            local value = star_alpha_beta(child, max(lower, low), min(upper, high), low, high, counter);
            value <= lower && return done + p * value + rest * high;   # an upper bound, at most alpha
            value >= upper && return done + p * value + rest * low;    # a lower bound, at least beta
            done = done + p * value;
        end
        return done;
    end
    local v = (kind == "max") ? -Inf : Inf;
    for child in children
        local value = star_alpha_beta(child, alpha, beta, low, high, counter);
        if (kind == "max")
            v = max(v, value);
            v >= beta && return v;
            alpha = max(alpha, v);
        else
            v = min(v, value);
            v <= alpha && return v;
            beta = min(beta, v);
        end
    end
    return v;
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
    # as in the community answer: the internal values, and *-alpha-beta with leaf values in
    # [-2, 2], which evaluates the first 5 leaves and prunes the leaves 6, 7 and 8
    @test [chance_tree_value(game, m) for m in (4, 5, 6, 7)] == [2, 1, 0, -1];
    local tree = ("max", [("chance", [(0.5, ("min", [2.0, 2.0])), (0.5, ("min", [1.0, 2.0]))]),
                            ("chance", [(0.5, ("min", [0.0, 2.0])), (0.5, ("min", [-1.0, 0.0]))])]);
    local counter = Ref(0);
    @test star_alpha_beta(tree, -Inf, Inf, -2.0, 2.0, counter) == 1.5;
    @test counter[] == 5;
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

@testset "ch05_ex2" begin
    # 5-Adversarial-Search/ex_2
    local goal = (1, 2, 3, 4, 5, 6, 7, 8, 0);
    local puzzle = EightPuzzle(goal);
    local distance, frontier = Dict(goal => 0), [goal];
    local i = 1;
    while (i <= length(frontier))
        local state = frontier[i];
        i = i + 1;
        for action in aima.actions(puzzle, state)
            local child = aima.get_result(puzzle, state, action);
            if (!haskey(distance, child))
                distance[child] = distance[state] + 1;
                push!(frontier, child);
            end
        end
    end
    @test length(distance) == factorial(9) ÷ 2 == 181440;    # as in the community answer
    @test length(distance)^2 == 32920473600;                 # as in the community answer
    neighbors(state) = [aima.get_result(puzzle, state, a) for a in aima.actions(puzzle, state)];
    # bipartite, as in the community answer
    @test all(abs(distance[n] - d) == 1 for (st, d) in distance for n in neighbors(st));
    # as in the community answer
    @test all(any(distance[n] == 3 for n in neighbors(st)) for (st, d) in distance if (d == 2));
end

# A uniform game tree of branching b and depth m, whose leaves have values drawn at random and whose
# moves are tried from the best to the worst (perfect move ordering); it counts the leaves evaluated.
mutable struct OrderedTree <: AbstractGame
    initial::Tuple
    m::Int64
    value::Dict{Tuple, Float64}
    order::Dict{Tuple, Vector{Int64}}
    leaves::Int64
end

function OrderedTree(b::Int64, m::Int64, rng::AbstractRNG)
    local tree = OrderedTree((), m, Dict{Tuple, Float64}(), Dict{Tuple, Vector{Int64}}(), 0);
    local build;
    build = function(path)
        if (length(path) == m)
            tree.value[path] = rand(rng);
            return tree.value[path];
        end
        local vals = [build((path..., i)) for i in 1:b];
        tree.value[path] = iseven(length(path)) ? maximum(vals) : minimum(vals);
        tree.order[path] = sortperm(vals, rev=iseven(length(path)));
        return tree.value[path];
    end
    build(());
    return tree;
end

aima.actions(g::OrderedTree, s::Tuple) = (length(s) < g.m) ? g.order[s] : Int64[];
aima.result(g::OrderedTree, s::Tuple, a::Int64) = (s..., a);
aima.terminal_test(g::OrderedTree, s::Tuple) = (length(s) == g.m);
aima.utility(g::OrderedTree, s::Tuple, p::String) = (g.leaves = g.leaves + 1; g.value[s]);
aima.to_move(g::OrderedTree, s::Tuple) = iseven(length(s)) ? "MAX" : "MIN";

@testset "ch05_ex15" begin
    # 5-Adversarial-Search/ex_15
    # as in the community answer: with perfect move ordering alpha-beta examines
    # b^ceil(m/2) + b^floor(m/2) - 1 leaves of a uniform tree of branching b and depth m
    for (b, m) in ((2, 3), (3, 4), (3, 5), (4, 4), (2, 8)), seed in 1:3
        local game = OrderedTree(b, m, MersenneTwister(10 * b + m + seed));
        local move = alphabeta_full_search(game.initial, game);
        @test game.value[(move,)] == game.value[()];
        @test game.leaves == b^cld(m, 2) + b^div(m, 2) - 1;
    end
end

@testset "ch05_ex16" begin
    # 5-Adversarial-Search/ex_16
    # as in the community answer: 16-byte entries in 1 GB, nodes in three minutes, evaluations per
    # disk seek
    local entries = 2^30 ÷ 16;
    @test entries == 2^26 && round(entries / 1e7, digits=1) == 6.7;
    local nodes = 5_000_000 * 180;
    @test nodes == 9 * 10^8 && round(nodes / entries) == 13;
    @test 10e-3 * 5_000_000 == 5e4 && round(0.1e-3 * 5_000_000) == 500;
end

@testset "ch05_ex17" begin
    # 5-Adversarial-Search/ex_17
    # as in the community answer: 16-byte entries in 2 GB, nodes in three minutes, evaluations per
    # disk seek
    local entries = 2^31 ÷ 16;
    @test entries == 2^27 && round(entries / 1e8, digits=2) == 1.34;
    local nodes = 10_000_000 * 180;
    @test nodes == 1.8 * 10^9 && round(nodes / entries) == 13;
    @test 10e-3 * 10_000_000 == 1e5 && round(0.1e-3 * 10_000_000) == 1000;
end
