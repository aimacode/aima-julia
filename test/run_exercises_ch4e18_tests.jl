using Test;

using Random;

using aima;

# Exercises new in the 4th edition, chapter 18 (Multiagent Decision Making), by the ids of
# aima-exercises

close_to(x, y; tol=1e-9) = abs(x - y) <= tol;

outcomes(A, B) = [(i, j) for i in 1:size(A, 1) for j in 1:size(A, 2)];

pareto_efficient(A, B, o) = !any(A[i, j] >= A[o...] && B[i, j] >= B[o...] && (A[i, j], B[i, j]) != (A[o...], B[o...])
                                for (i, j) in outcomes(A, B));

function maximizers(A, B, welfare)
    local best = maximum(welfare(A[i, j], B[i, j]) for (i, j) in outcomes(A, B));
    return [(i, j) for (i, j) in outcomes(A, B) if close_to(welfare(A[i, j], B[i, j]), best)];
end

@testset "ch4e18_ex3" begin
    # 4e/18/GLDB
    local A = [50 0; 100 0];    # rows and columns: split, steal
    local B = [50 100; 0 0];
    # as in the authors' answer: steal is (weakly) dominant, and every outcome but (split, split)
    # is a Nash equilibrium
    @test dominant_strategy(A, strongly=false) == 2;
    @test dominant_strategy(permutedims(B), strongly=false) == 2;
    @test dominant_strategy(A) === nothing;
    @test sort(pure_nash_equilibria(A, B)) == [(1, 2), (2, 1), (2, 2)];
    # every outcome but (steal, steal) maximizes the utilitarian social welfare
    @test maximizers(A, B, +) == [(1, 1), (1, 2), (2, 1)];
    # the egalitarian social welfare, the utility of the worse off, is maximized only by (split,
    # split): the authors' answer adds (steal, steal), where both get 0
    @test maximizers(A, B, min) == [(1, 1)];
end

# the truth of the seven statements on the 2 x 2 game (A, B)
function statements(A, B)
    local ne = pure_nash_equilibria(A, B);
    local d1, d2 = dominant_strategy(A), dominant_strategy(permutedims(B));
    local pe = [o for o in outcomes(A, B) if pareto_efficient(A, B, o)];
    local usw = maximizers(A, B, +);
    local prod = maximizers(A, B, *);
    local positive = all(x > 0 for x in vcat(vec(A), vec(B)));
    return [(d1 !== nothing) ? all(i == d1 for (i, j) in ne) : true,
            (d1 !== nothing && d2 !== nothing) ? ((d1, d2) in ne) : true,
            all((i, j) == (d1, d2) for (i, j) in ne),
            all(o in pe for o in usw),
            all(o in usw for o in pe),
            positive ? all(o in pe for o in prod) : true,
            positive ? all(o in prod for o in pe) : true];
end

@testset "ch4e18_ex4" begin
    # 4e/18/SWGT
    local all_hold(games) = [all(s[k] for s in games) for k in 1:7];
    local small = all_hold([statements([a b; c d], [e f; g h]) for (a, b, c, d, e, f, g, h)
                            in Iterators.product(ntuple(_ -> 1:3, 8)...)]);
    # the statements that hold on every game with payoffs 1..3 are those that hold on random
    # games with real payoffs, and some statements fail
    local rng = MersenneTwister(4);
    local games = [(0.1 .+ 4.9 .* rand(rng, 2, 2), 0.1 .+ 4.9 .* rand(rng, 2, 2)) for _ in 1:3000];
    local real = all_hold([statements(A, B) for (A, B) in games]);
    @test small == real && !all(small);
end

# The proposal of the fiercest of n pirates, by backward induction: a pirate votes for it only if
# it gives him more gold than the next proposal (if he is indifferent he votes against, for the
# pleasure of throwing the proposer overboard).
function pirates(n; gold=100)
    (n == 1) && return [gold];
    local following = pirates(n - 1, gold=gold);
    local votes = cld(n, 2) - 1;
    local bribed = sort(collect(2:n), by=i -> following[i - 1])[1:votes];
    local proposal = zeros(Int64, n);
    for i in bribed
        proposal[i] = following[i - 1] + 1;
    end
    proposal[1] = gold - sum(proposal);
    return proposal;
end

@testset "ch4e18_ex5" begin
    # 4e/18/PIRT
    # as in the authors' answer, for 5, 4, 3, 2 and 1 pirates
    @test pirates(5) == [98, 0, 1, 0, 1];
    @test pirates(4) == [99, 0, 1, 0];
    @test pirates(3) == [99, 0, 1];
    @test pirates(2) == [100, 0];
end

@testset "ch4e18_ex6" begin
    # 4e/18/FBPK
    local first_game = [65 80 85; 50 55 90; 90 55 50; 85 80 65];
    local value, S, G = solve_zero_sum_game(first_game);
    # as in the authors' answer: [0.5 LC, 0.5 RC] against [0.5 L, 0.5 R], outcome 75
    @test close_to(value, 75, tol=1e-6);
    @test isapprox(S, [0.5, 0, 0, 0.5], atol=1e-6) && isapprox(G, [0.5, 0, 0.5], atol=1e-6);
    local second_game = [67 80 85; 60 60 94; 94 60 60; 85 80 67];
    value, S, G = solve_zero_sum_game(second_game);
    @test round(value, digits=2) == 76.19;
    # both players use three actions, and the strategies of the authors' answer, rounded to 2
    # digits, guarantee the value within the rounding
    @test count(S .> 1e-6) >= 3 && count(G .> 1e-6) == 3;
    @test minimum(permutedims([0.58, 0, 0.19, 0.23]) * second_game) > value - 0.5;
    @test maximum(second_game * [0.48, 0.04, 0.48]) < value + 0.5;
end

# the equilibria are exactly the profiles where each player plays a best response
function pure_equilibria(A, B, equilibria)
    local best = [(i, j) for (i, j) in outcomes(A, B) if A[i, j] == maximum(A[:, j]) && B[i, j] == maximum(B[i, :])];
    return allunique(equilibria) && Set(equilibria) == Set(best);
end

is_decision(node) = length(node) == 2 && node[2] isa AbstractVector;

# the payoffs of playing strategy from node, reached by history
function follow(node, strategy, history)
    while (is_decision(node))
        local action = strategy[history];
        node, history = last(only(filter(m -> first(m) == action, node[2]))), (history..., action);
    end
    return node;
end

# at each decision node, the action of strategy is a best one for its player
function subgame_perfect(node, strategy, history)
    if (!is_decision(node))
        return true;
    end
    local player, moves = node;
    local value = follow(node, strategy, history)[player];
    return any(first(m) == strategy[history] for m in moves) &&
           all(follow(subtree, strategy, (history..., action))[player] <= value &&
               subgame_perfect(subtree, strategy, (history..., action)) for (action, subtree) in moves);
end

@testset "ch4e18_ex7" begin
    # 4e/18/XFPS
    # the players are 1 and 2
    local tree = (1, ["A"=>(2, 0), "B"=>(2, ["C"=>(3, 1), "D"=>(1, ["E"=>(0, 0), "F"=>(1, 2)])])]);
    # the normal form: rows AE, AF, BE, BF, columns C, D
    local rows, columns = ["AE", "AF", "BE", "BF"], ["C", "D"];
    local function play(row, column)
        local node = tree;
        local choices = Dict(1=>Iterators.Stateful(row), 2=>Iterators.Stateful(column));
        while (node[2] isa AbstractVector)
            local player, moves = node;
            local choice = string(popfirst!(choices[player]));
            node = last(only(filter(m -> first(m) == choice, moves)));
        end
        return node;
    end
    local A = [play(r, c)[1] for r in rows, c in columns];
    local B = [play(r, c)[2] for r in rows, c in columns];
    # the equilibria found are exactly the profiles of mutual best responses
    local equilibria = pure_nash_equilibria(A, B);
    @test pure_equilibria(A, B, equilibria);
    # the plan of backward induction is subgame perfect, and gives the payoffs it returns
    local payoffs, strategy = backward_induction(tree);
    @test subgame_perfect(tree, strategy, ());
    @test payoffs == follow(tree, strategy, ());
    # and, in the normal form, it is a Nash equilibrium
    local plan = (findfirst(isequal(strategy[()] * strategy[("B", "D")]), rows),
                  findfirst(isequal(strategy[("B",)]), columns));
    @test plan in equilibria;
end

@testset "ch4e18_ex8" begin
    # 4e/18/XFTP
    local u = Dict("a"=>(3, 1), "b"=>(2, 2), "c"=>(1, 3));
    local tree = (1, [veto=>(2, [o=>u[o] for o in ("a", "b", "c") if o != veto]) for veto in ("a", "b", "c")]);
    local payoffs, strategy = backward_induction(tree);
    # as in the authors' answer: veto c, then b, with payoffs (2, 2)
    @test strategy[()] == "c" && strategy[("c",)] == "b" && payoffs == (2, 2);
end

@testset "ch4e18_ex9" begin
    # 4e/18/PIRI
    local A = [0 4 5; 5 0 4; 4 5 0];
    local B = [0 5 4; 4 0 5; 5 4 0];
    @test pure_equilibria(A, B, pure_nash_equilibria(A, B));
    local equilibria = mixed_nash_equilibria(A, B);
    @test !isempty(equilibria);
    for (x, y) in equilibria
        # x and y are distributions, each a best response to the other, so that each player is
        # indifferent among the actions it plays
        @test all(x .>= -1e-9) && close_to(sum(x), 1) && all(y .>= -1e-9) && close_to(sum(y), 1);
        local row, column = A * y, permutedims(B) * x;
        @test all(close_to(row[i], maximum(row)) for i in 1:3 if x[i] > 1e-9);
        @test all(close_to(column[j], maximum(column)) for j in 1:3 if y[j] > 1e-9);
        # the value of each player is the expected payoff of the two strategies
        @test close_to(x' * A * y, maximum(row)) && close_to(x' * B * y, maximum(column));
    end
end

@testset "ch4e18_ex10" begin
    # 4e/18/TURO
    local A = [1 0; 0 2];   # Avi, rows and columns: Turf, Rose
    local B = [5 0; 0 1];   # Bailey
    @test sort(pure_nash_equilibria(A, B)) == [(1, 1), (2, 2)];
    local mixed = [(x, y) for (x, y) in mixed_nash_equilibria(A, B) if 0 < x[1] < 1];
    @test length(mixed) == 1;
    local x, y = mixed[1];
    # as in the authors' answer: Avi T with 1/6, Bailey T with 2/3, payoffs 2/3 and 5/6
    @test close_to(x[1], 1 / 6) && close_to(y[1], 2 / 3);
    @test close_to(x' * A * y, 2 / 3) && close_to(x' * B * y, 5 / 6);
end

# every monotone game on n players with values 0 and 1 and v(N) = 1, as a Dict from the Sets of
# players to the values
function simple_games(n)
    local players = 1:n;
    local coalitions = [Set(c) for k in 0:n for c in aima.combinations(collect(players), k)];
    local games = [];
    for bits in Iterators.product(ntuple(_ -> (0, 1), length(coalitions))...)
        local v = Dict(zip(coalitions, bits));
        if (v[Set(players)] == 1 && v[Set()] == 0 && all(v[c] <= v[d] for c in coalitions for d in coalitions if issubset(c, d)))
            push!(games, v);
        end
    end
    return games;
end

@testset "ch4e18_ex11" begin
    # 4e/18/CGNE
    local players = [1, 2, 3];
    local grid = [(a // 6, b // 6, (6 - a - b) // 6) for a in 0:6 for b in 0:(6 - a)];
    local empty = 0;
    for v in simple_games(3)
        # is_core_empty agrees with a search of the payoff vectors on a grid
        local found = any(is_in_core(players, C -> v[Set(C)], Dict(enumerate(p))) for p in grid);
        @test is_core_empty(players, C -> v[Set(C)]) == !found;
        empty = empty + !found;
    end
    @test empty > 0;
end

weighted_voting(q, weights) = C -> (sum((weights[i] for i in C), init=0) >= q) ? 1 : 0;

@testset "ch4e18_ex12" begin
    # 4e/18/WVCG
    for (q, weights, values) in ((13, [7, 7, 3, 3], [1 / 3, 1 / 3, 1 / 6, 1 / 6]),
                                (10, [3, 3, 3, 3, 1, 1], vcat(fill(13 / 60, 4), fill(1 / 15, 2))))
        local players = collect(1:length(weights));
        local v = weighted_voting(q, weights);
        local phi = shapley_value(players, v);
        # as in the authors' answer
        @test all(close_to(phi[i], x) for (i, x) in zip(players, values));
        # the authors' answer does not describe the cores: both are empty, since no player is in
        # every winning coalition
        @test is_core_empty(players, v);
        @test all(v(setdiff(Set(players), Set([i]))) == 1 for i in players);
    end
end

@testset "ch4e18_ex13" begin
    # 4e/18/CGOT
    local singleton(C) = (length(C) == 1) ? 1 : 0;
    local coalitions = [Set(c) for k in 0:2 for c in aima.combinations([1, 2], k)];
    # no quota and weights in -5..5 give the singleton game
    for q in -5:5, w1 in -5:5, w2 in -5:5
        local v = weighted_voting(q, [w1, w2]);
        @test any(v(C) != singleton(C) for C in coalitions);
    end
end

@testset "ch4e18_ex14" begin
    # 4e/18/LOWG
    for (n, f) in ((3, k -> k * k), (4, k -> 2 * k), (3, k -> sqrt(k)))
        local players = vcat(["L"], [string("w", i) for i in 0:(n - 1)]);
        local phi = shapley_value(players, C -> ("L" in C) ? f(length(C) - 1) : 0);
        local landowner = sum(f(k) for k in 0:n) / (n + 1);
        # as in the authors' answer
        @test close_to(phi["L"], landowner);
        @test all(close_to(phi[string("w", i)], (f(n) - landowner) / n) for i in 0:(n - 1));
    end
    local phi = shapley_value(["L", "w0", "w1", "w2"], C -> ("L" in C) ? (length(C) - 1)^2 : 0);
    @test close_to(phi["L"], 3.5) && round(phi["w0"], digits=4) == 1.8333;
end
