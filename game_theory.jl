
using LinearAlgebra;

export dominates, dominant_strategy, iterated_dominance, pure_nash_equilibria, solve_zero_sum_game,
        shapley_value, is_in_core, plurality_winner, borda_winner, condorcet_winner,
        vickrey_auction, contract_net, alternating_offers_bargaining,
        mixed_nash_equilibria, core_point, is_core_empty, backward_induction;

#=

    Multiagent decision making: game theory and social choice (Chapter 18). The payoff matrix of a

    player has its own strategies as rows and the strategies of the opponent as columns.

=#

"""
    dominates(payoff::AbstractMatrix, s::Int64, t::Int64; strongly::Bool=true)

Return whether the strategy 's' dominates the strategy 't' (section 18.2): strongly if it is
strictly better against every strategy of the opponent, weakly if it is never worse and better
against some strategy.
"""
function dominates(payoff::AbstractMatrix, s::Int64, t::Int64; strongly::Bool=true)
    local a, b = payoff[s, :], payoff[t, :];
    return strongly ? all(a .> b) : (all(a .>= b) && any(a .> b));
end

"""
    dominant_strategy(payoff::AbstractMatrix; strongly::Bool=true)

Return the strategy that dominates all the other strategies of the player, or 'nothing' (section
18.2). For the column player, pass the transpose of its payoff matrix.
"""
function dominant_strategy(payoff::AbstractMatrix; strongly::Bool=true)
    local n = size(payoff, 1);
    for s in 1:n
        if (all(dominates(payoff, s, t, strongly=strongly) for t in 1:n if (t != s)))
            return s;
        end
    end
    return nothing;
end

"""
    iterated_dominance(payoff1::AbstractMatrix, payoff2::AbstractMatrix; strongly::Bool=true)

Return the strategies of the row and of the column player that survive the iterated elimination
of the dominated strategies (section 18.2), given the payoff matrices of the two players indexed
by [row, column].
"""
function iterated_dominance(payoff1::AbstractMatrix, payoff2::AbstractMatrix; strongly::Bool=true)
    local rows, cols = collect(1:size(payoff1, 1)), collect(1:size(payoff1, 2));
    local find_dominated = function(payoff, own, opponent)
        for s in own, t in own
            if (s != t)
                local better, worse = payoff[t, opponent], payoff[s, opponent];
                if (strongly ? all(better .> worse) : (all(better .>= worse) && any(better .> worse)))
                    return s;
                end
            end
        end
        return nothing;
    end
    while (true)
        local row = find_dominated(payoff1, rows, cols);
        (row === nothing) || filter!(r -> r != row, rows);
        local col = find_dominated(permutedims(payoff2), cols, rows);
        (col === nothing) || filter!(c -> c != col, cols);
        if (row === nothing && col === nothing)
            return rows, cols;
        end
    end
end

"""
    pure_nash_equilibria(payoff1::AbstractMatrix, payoff2::AbstractMatrix)

Return the pure strategy profiles (i, j) of a two-player game in which each player plays a best
response to the other (section 18.2).
"""
function pure_nash_equilibria(payoff1::AbstractMatrix, payoff2::AbstractMatrix)
    local m, n = size(payoff1);
    return [(i, j) for i in 1:m for j in 1:n
            if (payoff1[i, j] >= maximum(payoff1[:, j]) && payoff2[i, j] >= maximum(payoff2[i, :]))];
end

"""
    mixed_nash_equilibria(payoff1::AbstractMatrix, payoff2::AbstractMatrix; epsilon::Float64=1e-9)

Return the Nash equilibria, in mixed strategies, of a two-player general-sum game with the payoff
matrices 'payoff1' and 'payoff2' of the row and of the column player (section 18.2), by support
enumeration. For each pair of supports I and J of the same size k, the column strategy y on J must
make the row player indifferent among the rows of I (sum_j payoff1[i, j] y_j = u for i in I) and the
row strategy x on I must make the column player indifferent among the columns of J; the solution of
these linear systems is an equilibrium if x and y are positive on I and J and no row (column)
outside I (J) pays more than u (than w). Every equilibrium of a nondegenerate game, where a strategy
with support of size k has at most k pure best responses, has supports of the same size, and so is
found; in a degenerate game the equilibria are found only at the extreme points of the sets where
they lie. The result is a vector of (x, y) pairs, the pure equilibria included.
"""
function mixed_nash_equilibria(payoff1::AbstractMatrix, payoff2::AbstractMatrix; epsilon::Float64=1e-9)
    local A, B = Float64.(payoff1), Float64.(payoff2);
    local m, n = size(A);
    local equilibria = Tuple{Vector{Float64}, Vector{Float64}}[];
    # the mix over 'cols' that makes the player of 'payoff' indifferent among 'rows', and its payoff
    local indifferent = function(payoff, rows, cols)
        local k = length(rows);
        local M = zeros(k + 1, k + 1);
        M[1:k, 1:k] = payoff[rows, cols];
        M[1:k, k + 1] .= -1.0;
        M[k + 1, 1:k] .= 1.0;
        local solution = try
            M \ vcat(zeros(k), 1.0)
        catch err
            (err isa SingularException) || rethrow();
            return nothing, nothing;
        end
        return solution[1:k], solution[k + 1];
    end
    for k in 1:min(m, n), I in combinations(collect(1:m), k), J in combinations(collect(1:n), k)
        local y_J, u = indifferent(A, I, J);
        local x_I, w = indifferent(permutedims(B), J, I);
        if (y_J === nothing || x_I === nothing || min(minimum(y_J), minimum(x_I)) <= epsilon)
            continue;
        end
        local x, y = zeros(m), zeros(n);
        x[I], y[J] = x_I, y_J;
        # no pure strategy outside the supports is a better response
        if (maximum(A * y) <= u + epsilon && maximum(permutedims(B) * x) <= w + epsilon)
            push!(equilibria, (x, y));
        end
    end
    return equilibria;
end

"""
    solve_zero_sum_game(payoff::AbstractMatrix)

Return the value of the two-player zero-sum game with the payoff matrix 'payoff' of the row
(maximizing) player and the optimal mixed strategies of the row and of the column player (section
18.2). The payoffs are shifted to be positive and the linear program of the column player,
maximize sum(y) subject to payoff y <= 1 and y >= 0, is solved by the simplex method with Bland's
rule; the strategy of the row player is the solution of the dual problem.
"""
function solve_zero_sum_game(payoff::AbstractMatrix)
    local m, n = size(payoff);
    local shift = 1.0 - minimum(payoff);
    local M = Float64.(payoff) .+ shift;
    local z, y, x = simplex(ones(n), M, ones(m));
    return 1 / z - shift, x ./ z, y ./ z;
end

# maximize c'y subject to M y <= b and y >= 0, for b >= 0, by the simplex method with Bland's rule
# from the basis of the slack variables; return the optimal value, y and the solution of the dual
# problem (minimize b'x subject to M'x >= c and x >= 0), read from the objective row of the tableau
function simplex(c::AbstractVector, M::AbstractMatrix, b::AbstractVector)
    local m, n = size(M);
    # the tableau [M I b; -c' 0' 0] with the slack variables n + 1, ..., n + m in the basis
    local T = zeros(m + 1, n + m + 1);
    T[1:m, 1:n] = M;
    T[1:m, (n + 1):(n + m)] = Matrix{Float64}(I, m, m);
    T[1:m, end] = b;
    T[m + 1, 1:n] = -c;
    local basis = collect((n + 1):(n + m));
    local epsilon = 1e-12;
    while (true)
        local entering = findfirst(r_c -> r_c < -epsilon, T[m + 1, 1:(n + m)]);
        entering === nothing && break;
        local leaving = 0;
        local best_ratio = Inf;
        for r in 1:m
            if (T[r, entering] > epsilon)
                local ratio = T[r, end] / T[r, entering];
                if (ratio < best_ratio - epsilon || (abs(ratio - best_ratio) <= epsilon && basis[r] < basis[leaving]))
                    best_ratio, leaving = ratio, r;
                end
            end
        end
        T[leaving, :] ./= T[leaving, entering];
        for r in 1:(m + 1)
            if (r != leaving)
                T[r, :] .-= T[r, entering] .* T[leaving, :];
            end
        end
        basis[leaving] = entering;
    end
    local y = zeros(n);
    for (r, j) in enumerate(basis)
        (j <= n) && (y[j] = T[r, end]);
    end
    return T[m + 1, end], y, T[m + 1, (n + 1):(n + m)];
end

"""
    shapley_value(players::AbstractVector, characteristic_function::Function)

Return the Shapley value of the cooperative game (section 18.3), the average over the orderings of
the players of the marginal contribution v(C ∪ {i}) - v(C) of each player to the players before it,
as a Dict; the characteristic function maps a Set of players to its value.
"""
function shapley_value(players::AbstractVector, characteristic_function::Function)
    local phi = Dict(i=>0.0 for i in players);
    local orderings = 0;
    local permute;
    permute = function(order::AbstractVector, rest::AbstractVector)
        if (isempty(rest))
            orderings = orderings + 1;
            local preceding = Set();
            for i in order
                phi[i] = phi[i] + characteristic_function(union(preceding, Set([i]))) - characteristic_function(preceding);
                push!(preceding, i);
            end
            return;
        end
        for (k, i) in enumerate(rest)
            permute(vcat(order, [i]), vcat(rest[1:(k - 1)], rest[(k + 1):end]));
        end
    end
    permute([], collect(players));
    return Dict(i=>phi[i] / orderings for i in players);
end

"""
    is_in_core(players::AbstractVector, characteristic_function::Function, payoff::Dict)

Return whether the division 'payoff' is in the core of the cooperative game (section 18.3): it
distributes the value of the grand coalition and gives every coalition C at least v(C).
"""
function is_in_core(players::AbstractVector, characteristic_function::Function, payoff::Dict)
    if (!isapprox(sum(payoff[i] for i in players), characteristic_function(Set(players))))
        return false;
    end
    return all(sum(payoff[i] for i in coalition) >= characteristic_function(Set(coalition)) - 1e-9
                for size in 1:(length(players) - 1) for coalition in combinations(collect(players), size));
end

"""
    core_point(players::AbstractVector, characteristic_function::Function)

Return a division in the core of the cooperative game (section 18.3), as a Dict from each player to
its share, or 'nothing' if the core is empty. The linear program minimizes sum_i x_i subject to
x(C) >= v(C) for every nonempty coalition C, the grand coalition N included: the core is nonempty if
and only if the minimum is v(N), and then every optimal x is in the core. As x_i >= v({i}), the
shares are written x_i = v({i}) + z_i with z >= 0, and the program in z is solved through its dual,
maximize sum_C (v(C) - sum_{i in C} v({i})) lambda_C subject to sum_{C ∋ i} lambda_C <= 1 and
lambda >= 0, by the simplex method with Bland's rule of solve_zero_sum_game(); z is the solution of
the dual of this program, read from the final tableau.
"""
function core_point(players::AbstractVector, characteristic_function::Function)
    local coalitions = [Set(c) for size in 1:length(players) for c in combinations(collect(players), size)];
    local singleton = Dict(i=>Float64(characteristic_function(Set([i]))) for i in players);
    local c = [characteristic_function(C) - sum(singleton[i] for i in C) for C in coalitions];
    local M = Float64[(i in C) ? 1.0 : 0.0 for i in players, C in coalitions];
    local _, _, z = simplex(Float64.(c), M, ones(length(players)));
    local x = Dict(i=>singleton[i] + z[k] for (k, i) in enumerate(players));
    local grand = characteristic_function(Set(players));
    if (sum(values(x)) > grand + 1e-9 * max(1, abs(grand)))
        return nothing;
    end
    return x;
end

"""
    is_core_empty(players::AbstractVector, characteristic_function::Function)

Return whether the core of the cooperative game is empty (section 18.3), i.e., whether every
division of v(N) leaves some coalition that would be better off on its own.
"""
function is_core_empty(players::AbstractVector, characteristic_function::Function)
    return core_point(players, characteristic_function) === nothing;
end

"""
    backward_induction(tree; history::Tuple=())

Solve a finite extensive-form game of perfect information by backward induction (section 18.2.4).
A leaf of 'tree' is a tuple of payoffs, one per player (the players being numbered from 1); a
decision node is a pair (player, [action => subtree, ...]), where player chooses the action. At each
node the player picks the action whose subtree gives it the largest payoff (the first such action,
on ties), so the choices make up a subgame-perfect equilibrium. The result is (payoffs, strategy),
the payoffs of the equilibrium and the strategy as a Dict from the history of a decision node (the
tuple of the actions that lead to it from the root) to the action chosen there; the equilibrium path
is the sequence of the actions chosen from the root on.
"""
function backward_induction(tree::Tuple; history::Tuple=())
    if (!(length(tree) == 2 && tree[2] isa AbstractVector))
        return tree, Dict{Tuple, Any}();
    end
    local player, moves = tree;
    local strategy = Dict{Tuple, Any}();
    local best = nothing;
    for (action, subtree) in moves
        local payoffs, substrategy = backward_induction(subtree, history=(history..., action));
        merge!(strategy, substrategy);
        if (best === nothing || payoffs[player] > best[2][player])
            best = (action, payoffs);
        end
    end
    strategy[history] = best[1];
    return best[2], strategy;
end

"""
    plurality_winner(preferences::AbstractVector)

Return the candidate ranked first by the most voters (section 18.4); each ballot lists the
candidates from the most to the least preferred. Ties go to the candidate that first appears at
the top of a ballot, and no ballots elect 'nothing'.
"""
function plurality_winner(preferences::AbstractVector)
    if (isempty(preferences))
        return nothing;
    end
    local candidates = unique(first(ballot) for ballot in preferences);
    return argmax(candidates, (c -> count(ballot -> first(ballot) == c, preferences)));
end

"""
    borda_winner(preferences::AbstractVector)

Return the winner of the Borda count (section 18.4): with k candidates, each voter gives k points
to its first choice, k - 1 to the second, down to 1 to the last. Ties go to the candidate listed
first on the first ballot, and no ballots elect 'nothing'.
"""
function borda_winner(preferences::AbstractVector)
    if (isempty(preferences))
        return nothing;
    end
    local scores = Dict();
    for ballot in preferences, (rank, candidate) in enumerate(ballot)
        scores[candidate] = get(scores, candidate, 0) + length(ballot) - rank + 1;
    end
    return argmax(collect(first(preferences)), (c -> scores[c]));
end

"""
    condorcet_winner(preferences::AbstractVector)

Return the candidate that beats every other in the pairwise majority comparisons (section 18.4),
or 'nothing' if the majority preference is cyclic (Condorcet's paradox) or there are no ballots.
"""
function condorcet_winner(preferences::AbstractVector)
    if (isempty(preferences))
        return nothing;
    end
    local candidates = collect(first(preferences));
    local beats = (a, b) -> count(ballot -> findfirst(isequal(a), ballot) < findfirst(isequal(b), ballot), preferences) > length(preferences) / 2;
    local i = findfirst(a -> all(a == b || beats(a, b) for b in candidates), candidates);
    return (i === nothing) ? nothing : candidates[i];
end

"""
    vickrey_auction(bids::Dict; reserve::Real=0)

Return the winner of the sealed-bid second-price auction (section 18.4) and the price it pays:
a bid below the reserve price of the seller is not taken, and the winner pays the second highest
bid, but never less than the reserve, so a single bidder pays the reserve price, 0 by default;
a tie goes to the first bidder in sorted order at the tied price, and with no bid left nothing
is sold, (nothing, nothing).
"""
function vickrey_auction(bids::Dict; reserve::Real=0)
    local valid = filter(p -> p.second >= reserve, bids);
    if (isempty(valid))
        return nothing, nothing;
    end
    local ranked = sort(collect(values(valid)), rev=true);
    local winner = argmax(sort(collect(keys(valid))), (b -> valid[b]));
    return winner, (length(ranked) > 1) ? max(reserve, ranked[2]) : reserve;
end

"""
    contract_net(tasks::AbstractVector, agents::AbstractVector, bid::Function; select::Function=argmin)

Allocate the tasks by the contract net protocol (section 18.4.1): every agent bids bid(agent, task),
or 'nothing' if it cannot perform the task, and each task goes to the best bid, the lowest one by
default ('select' is argmin or argmax). Return a Dict of the (agent, bid) awards, 'nothing' for a
task without bids.
"""
function contract_net(tasks::AbstractVector, agents::AbstractVector, bid::Function; select::Function=argmin)
    local allocation = Dict();
    for task in tasks
        local bidders = [a for a in agents if !(bid(a, task) === nothing)];
        if (isempty(bidders))
            allocation[task] = nothing;
        else
            local winner = select(bidders, (a -> bid(a, task)));
            allocation[task] = (winner, bid(winner, task));
        end
    end
    return allocation;
end

"""
    alternating_offers_bargaining(discount_a::Real, discount_b::Real)

Return the shares of the pie of the agents A (who offers first) and B in the subgame perfect
equilibrium of Rubinstein's alternating offers bargaining (section 18.4.4) with the given discount factors.
"""
function alternating_offers_bargaining(discount_a::Real, discount_b::Real)
    local share_a = (1 - discount_b) / (1 - discount_a * discount_b);
    return share_a, 1 - share_a;
end
