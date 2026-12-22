using Test;

using Random;

using aima;

# Exercises new in the 4th edition, chapter 5 (Adversarial Search and Games), by the ids of
# aima-exercises

# A tree of branching factor B and depth D whose leaves, left to right, carry the given values;
# MAX moves first, a state is the tuple of the moves (0 to B - 1) and every utility call is counted.
mutable struct UniformTree <: AbstractGame
    B::Int64
    D::Int64
    leaves::AbstractVector
    count::Int64
    initial::Tuple
end

UniformTree(B::Int64, D::Int64, leaves::AbstractVector) = UniformTree(B, D, leaves, 0, ());
aima.actions(game::UniformTree, state::Tuple) = (length(state) == game.D) ? Int64[] : collect(0:(game.B - 1));
aima.result(game::UniformTree, state::Tuple, move::Int64) = (state..., move);
aima.terminal_test(game::UniformTree, state::Tuple) = (length(state) == game.D);
aima.to_move(game::UniformTree, state::Tuple) = iseven(length(state)) ? "MAX" : "MIN";
function aima.utility(game::UniformTree, state::Tuple, player::String)
    game.count = game.count + 1;
    local index = 0;
    for a in state
        index = index * game.B + a;
    end
    return game.leaves[index + 1];
end

function evaluated_leaves(B, D, leaves)
    local game = UniformTree(B, D, leaves);
    alphabeta_full_search((), game);
    return game.count;
end

# all the permutations of v, by Heap's algorithm
function permutations_of(v::AbstractVector)
    local a = collect(v);
    local result = [copy(a)];
    local c = zeros(Int64, length(a));
    local i = 1;
    while (i <= length(a))
        if (c[i] < i - 1)
            local j = isodd(i) ? 1 : c[i] + 1;
            a[j], a[i] = a[i], a[j];
            push!(result, copy(a));
            c[i] = c[i] + 1;
            i = 1;
        else
            c[i] = 0;
            i = i + 1;
        end
    end
    return result;
end

# the leaves evaluated by alpha-beta for every ordering of the leaf values 0..B^D-1
const ALL_COUNTS = Dict{Tuple{Int64, Int64}, Vector{Int64}}();
all_counts(B, D) = get!(() -> [evaluated_leaves(B, D, p) for p in permutations_of(0:(B^D - 1))], ALL_COUNTS, (B, D));

# the same tree with the children of every node sorted best first for the player to move (MAX
# descending, MIN ascending), as leaf values left to right
function best_first(B, D, leaves)
    local subtree;
    subtree = function(depth, offset)
        if (depth == D)
            return leaves[offset + 1], [leaves[offset + 1]];
        end
        local size = B^(D - depth - 1);
        local children = [subtree(depth + 1, offset + i * size) for i in 0:(B - 1)];
        sort!(children, by=first, rev=iseven(depth));
        return first(children[1]), vcat((last(c) for c in children)...);
    end
    return last(subtree(0, 0));
end

@testset "ch4e5_ex2" begin
    # 4e/5/MMBD
    # the minimum over all orderings is reached by the best-first ordering, and it prunes
    for (B, D) in ((3, 2), (2, 3))
        local counts = all_counts(B, D);
        @test minimum(counts) < B^D;
        local rng = MersenneTwister(2);
        for _ in 1:200
            local leaves = randperm(rng, B^D) .- 1;
            @test evaluated_leaves(B, D, best_first(B, D, leaves)) == minimum(counts);
        end
    end
end

@testset "ch4e5_ex3" begin
    # 4e/5/MMTD
    local counts = all_counts(3, 2);
    @test 9 - minimum(counts) == 4;     # as in the authors' answer
    @test 9 - maximum(counts) == 0;
end

@testset "ch4e5_ex4" begin
    # 4e/5/ABTF
    local rng = MersenneTwister(4);
    for _ in 1:30
        local leaves = randperm(rng, 100)[1:9] .- 1;
        @test alphabeta_full_search((), UniformTree(3, 2, leaves)) == minimax_decision((), UniformTree(3, 2, leaves));
    end
    # the number of evaluated leaves depends on the order of the children
    local counts = Set(all_counts(3, 2));
    @test length(counts) > 1;
    # and alpha-beta never evaluates more leaves than minimax
    @test maximum(counts) <= 9;
end

full_alphabeta_player(game, state) = alphabeta_full_search(state, game);

@testset "ch4e5_ex6" begin
    # 4e/5/MCTG
    local ttt = TicTacToeGame();
    local rng = MersenneTwister(6);
    local mcts_player(game, state) = monte_carlo_tree_search(state, game, rng=rng);
    for _ in 1:2
        @test play_game(ttt, mcts_player, full_alphabeta_player) >= 0;
        @test play_game(ttt, full_alphabeta_player, mcts_player) <= 0;
    end
end

const SYMMETRIES = [(x, y) -> (x, y), (x, y) -> (4 - x, y), (x, y) -> (x, 4 - y), (x, y) -> (4 - x, 4 - y),
                    (x, y) -> (y, x), (x, y) -> (4 - y, x), (x, y) -> (y, 4 - x), (x, y) -> (4 - y, 4 - x)];

# Tic-tac-toe that counts the expanded states and, if symmetric is set, offers one move for each
# class of moves that the symmetries of the board make equivalent.
mutable struct CountingTicTacToe <: AbstractGame
    game::TicTacToeGame
    initial::TicTacToeState
    symmetric::Bool
    expanded::Int64
end

CountingTicTacToe(symmetric::Bool) = (g = TicTacToeGame(); CountingTicTacToe(g, g.initial, symmetric, 0));
aima.result(g::CountingTicTacToe, state::TicTacToeState, move::Tuple{Signed, Signed}) = aima.result(g.game, state, move);
aima.utility(g::CountingTicTacToe, state::TicTacToeState, player::String) = aima.utility(g.game, state, player);
aima.terminal_test(g::CountingTicTacToe, state::TicTacToeState) = aima.terminal_test(g.game, state);
aima.to_move(g::CountingTicTacToe, state::TicTacToeState) = aima.to_move(g.game, state);
function aima.actions(g::CountingTicTacToe, state::TicTacToeState)
    g.expanded = g.expanded + 1;
    if (!g.symmetric)
        return state.moves;
    end
    local fixing = [s for s in SYMMETRIES if all(get(state.board, s(c...), nothing) == p for (c, p) in state.board)];
    local moves = [];
    local seen = Set();
    for m in state.moves
        if (!(m in seen))
            push!(moves, m);
            union!(seen, Set(s(m...) for s in fixing));
        end
    end
    return moves;
end

# the minimax value of a tic-tac-toe state for X, memoized on the board
const TTT_VALUES = Dict();
function ttt_value(game, state)
    local key = (sort(collect(state.board)), state.turn);
    if (!haskey(TTT_VALUES, key))
        if (aima.terminal_test(game, state))
            TTT_VALUES[key] = aima.utility(game, state, "X");
        else
            local values = [ttt_value(game, aima.result(game, state, m)) for m in state.moves];
            TTT_VALUES[key] = (state.turn == "X") ? maximum(values) : minimum(values);
        end
    end
    return TTT_VALUES[key];
end

@testset "ch4e5_ex13" begin
    # 4e/5/LIMG
    local full = CountingTicTacToe(false);
    local reduced = CountingTicTacToe(true);
    local state = aima.result(full, full.initial, (1, 1));
    local move = alphabeta_full_search(state, full);
    local reduced_move = alphabeta_full_search(state, reduced);
    # the same value with fewer expanded states, as in the authors' answer
    @test ttt_value(full, aima.result(full, state, move)) == ttt_value(full, aima.result(full, state, reduced_move));
    @test reduced.expanded < full.expanded;
end

@testset "ch4e5_ex14" begin
    # 4e/5/MENA
    local game = TicTacToeGame();
    local rng = MersenneTwister(14);
    local boxes = Dict();
    local key(state) = sort(collect(state.board));
    local function menace_move(state)
        local beads = get!(() -> Dict(m => 4 for m in state.moves), boxes, key(state));
        if (all(iszero, values(beads)))     # an empty box is restocked
            for m in keys(beads)
                beads[m] = 1;
            end
        end
        local moves = state.moves;
        local r = rand(rng) * sum(beads[m] for m in moves);
        for m in moves
            r = r - beads[m];
            (r < 0) && return m;
        end
        return last(moves);
    end
    local function optimal_move(state)
        local best = minimum(ttt_value(game, aima.result(game, state, m)) for m in state.moves);
        return first(m for m in state.moves if ttt_value(game, aima.result(game, state, m)) == best);
    end
    local results = Int64[];
    for _ in 1:2000
        local state = game.initial;
        local history = [];
        while (!aima.terminal_test(game, state))
            local m;
            if (state.turn == "X")
                m = menace_move(state);
                push!(history, (key(state), m));
            else
                m = optimal_move(state);
            end
            state = aima.result(game, state, m);
        end
        local outcome = aima.utility(game, state, "X");
        for (k, m) in history
            boxes[k][m] = max(0, boxes[k][m] + Dict(1 => 3, 0 => 1, -1 => -1)[outcome]);
        end
        push!(results, outcome);
    end
    # MENACE can never beat the optimal opponent, and it learns to stop losing: over 20 seeds the
    # last 200 games lose 0 to 2 times, the first 200 games 62 to 127 times
    @test maximum(results) <= 0;
    @test count(==(-1), results[1:50]) > 0;
    @test count(==(-1), results[(end - 199):end]) <= 5;
    @test 10 * count(==(-1), results[(end - 199):end]) < count(==(-1), results[1:200]);
end
