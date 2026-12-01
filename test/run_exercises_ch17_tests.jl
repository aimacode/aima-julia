using Test;

using Random;

using LinearAlgebra;

using aima;

# Tests of the exercises of chapter 17 (Making Complex Decisions) of aima-exercises

const up, down, left, right = (1, 0), (-1, 0), (0, -1), (0, 1);

# the 4x3 world of Figure 17.1 with the living reward r and the discount gamma (row 3 is the top row)
function world_4x3(r::Float64; gamma::Float64=0.9)
    return GridMarkovDecisionProcess((1, 1), Set([(2, 4), (3, 4)]),
                                    Array{Union{Nothing, Float64}, 2}([r r r r; r nothing r -1.0; r r r 1.0]), gamma=gamma);
end

# one step of the transition model, in which the terminal states absorb the agent
function step_distribution(mdp, belief::Dict, action)
    local next = Dict{Any, Float64}();
    for (s, p) in belief
        if (s in mdp.terminal_states)
            next[s] = get(next, s, 0.0) + p;
        else
            for (q, s_prime) in transition_model(mdp, s, action)
                next[s_prime] = get(next, s_prime, 0.0) + p * q;
            end
        end
    end
    return next;
end

function simulate_plan(mdp, plan::AbstractVector, rng::AbstractRNG)
    local s = mdp.initial;
    for a in plan
        (s in mdp.terminal_states) || (s = take_single_action(mdp, s, a, rng=rng));
    end
    return s;
end

function check_plan(plan::AbstractVector)
    local mdp = aima.sequential_decision_environment;
    local belief = Dict{Any, Float64}(mdp.initial=>1.0);
    for a in plan
        belief = step_distribution(mdp, belief, a);
    end
    @test sum(values(belief)) ≈ 1.0;
    @test all(s in mdp.states for s in keys(belief));
    local rng = MersenneTwister(17);
    local n = 20000;
    local counts = Dict{Any, Int64}();
    for i in 1:n
        local s = simulate_plan(mdp, plan, rng);
        counts[s] = get(counts, s, 0) + 1;
    end
    @test issubset(keys(counts), keys(belief));
    @test all(abs(get(counts, s, 0) / n - p) < 0.015 for (s, p) in belief);
end

# 17-Making-Complex-Decision/ex_1
@testset "ch17_ex1" begin
    check_plan([up, up, right, right, right]);
end

# 17-Making-Complex-Decision/ex_2
@testset "ch17_ex2" begin
    check_plan([right, right, right, up, up]);
end

# 17-Making-Complex-Decision/ex_3
@testset "ch17_ex3" begin
    local mdp = world_4x3(0.5);
    local pi = optimal_policy(mdp, value_iteration(mdp, epsilon=1e-6));
    local states = sort(collect(mdp.states));
    local index = Dict(s=>i for (i, s) in enumerate(states));
    local n = length(states);
    local P = zeros(n, n);
    for s in states
        if (s in mdp.terminal_states)
            P[index[s], index[s]] = 1.0;
        else
            for (p, s_prime) in transition_model(mdp, s, pi[s])
                P[index[s], index[s_prime]] += p;
            end
        end
    end
    @test all(sum(P, dims=2) .≈ 1.0);
    # the Cesaro average of the occupancies from the uniform distribution over the nonterminal states
    local x = [(s in mdp.terminal_states) ? 0.0 : 1.0 for s in states];
    x = x ./ sum(x);
    local occupancy = zeros(n);
    local T = 5000;
    for t in 1:T
        occupancy .+= x;
        x = vec(transpose(x) * P);
    end
    occupancy ./= T;
    @test sum(occupancy) ≈ 1.0 && all(occupancy .>= 0);
    @test isapprox(vec(transpose(occupancy) * P), occupancy, atol=1e-3);
    # with a positive living reward the optimal policy never ends the game
    @test all(occupancy[index[s]] == 0.0 for s in mdp.terminal_states);
end

# the policy of a 4x3 world whose living reward is r, with the discount close to one
function policy_4x3(r::Float64)
    local mdp = world_4x3(r, gamma=0.999);
    local U = value_iteration(mdp, epsilon=1e-4);
    return Dict(s=>a for (s, a) in optimal_policy(mdp, U) if !(s in mdp.terminal_states));
end

# 17-Making-Complex-Decision/ex_6
@testset "ch17_ex6" begin
    # an MDP with the reward R(s, a, s') on the states 1, 2 and the terminal state 3
    local gamma = 0.9;
    local T = Dict(1=>Dict("a"=>[(0.8, 2), (0.2, 1)], "b"=>[(0.5, 3), (0.5, 1)]),
                    2=>Dict("a"=>[(0.7, 1), (0.3, 3)], "b"=>[(1.0, 2)]));
    local R = Dict((1, "a", 2)=>2.0, (1, "a", 1)=>-1.0, (1, "b", 3)=>-3.0, (1, "b", 1)=>0.5,
                    (2, "a", 1)=>1.0, (2, "a", 3)=>4.0, (2, "b", 2)=>1.5);
    # value iteration on the Bellman equation U(s) = max_a sum_s' P(s' | s, a) (R(s, a, s') + gamma U(s'))
    local U = Dict(1=>0.0, 2=>0.0, 3=>0.0);
    local Q = (s, a, U) -> sum(p * (R[(s, a, s_prime)] + gamma * U[s_prime]) for (p, s_prime) in T[s][a]);
    for i in 1:2000
        U = Dict(1=>maximum(Q(1, a, U) for a in ["a", "b"]), 2=>maximum(Q(2, a, U) for a in ["a", "b"]), 3=>0.0);
    end
    local pi = Dict(s=>argmax(a -> Q(s, a, U), ["a", "b"]) for s in [1, 2]);
    # the equivalent MDP with the reward R(s): a post-decision state "s a s'" with the reward
    # R(s, a, s') / delta between s and s', and the discount delta = sqrt(gamma) on each half step
    local delta = sqrt(gamma);
    local name = (s, a, s_prime) -> string(s, " ", a, " ", s_prime);
    local transitions = Dict{String, Any}();
    local rewards = Dict{String, Float64}("3"=>0.0);
    for s in [1, 2]
        rewards[string(s)] = 0.0;
        transitions[string(s)] = Dict(a=>[(p, name(s, a, s_prime)) for (p, s_prime) in T[s][a]] for a in ["a", "b"]);
        for a in ["a", "b"], (p, s_prime) in T[s][a]
            rewards[name(s, a, s_prime)] = R[(s, a, s_prime)] / delta;
            transitions[name(s, a, s_prime)] = Dict(b=>[(1.0, string(s_prime))] for b in ["a", "b"]);
        end
    end
    local mdp = MDP2("1", Set(["a", "b"]), Set(["3"]), transitions, reward=rewards, gamma=delta);
    local V = value_iteration(mdp, epsilon=1e-9);
    @test all(isapprox(V[string(s)], U[s], atol=1e-6) for s in [1, 2, 3]);
    @test optimal_policy(mdp, V)["1"] == pi[1] && optimal_policy(mdp, V)["2"] == pi[2];
end

# 17-Making-Complex-Decision/ex_7
@testset "ch17_ex7" begin
    local rs = collect(range(-2.0, -0.01, length=40));
    local policies = map(policy_4x3, rs);
    # locate each change of policy between two samples by bisection
    local thresholds = Float64[];
    for i in 1:(length(rs) - 1)
        if (policies[i] != policies[i + 1])
            local lo, hi = rs[i], rs[i + 1];
            while (hi - lo > 1e-4)
                local mid = (lo + hi) / 2;
                (policy_4x3(mid) == policies[i]) ? (lo = mid) : (hi = mid);
            end
            push!(thresholds, (lo + hi) / 2);
            # the policy changes across the threshold
            @test policy_4x3(lo) != policy_4x3(hi);
        end
    end
    @test length(thresholds) >= 3;
    # between two thresholds the policy is the same at every sample
    local bounds = vcat([first(rs)], thresholds, [last(rs)]);
    for k in 1:(length(bounds) - 1)
        local inside = [p for (r, p) in zip(rs, policies) if (bounds[k] < r < bounds[k + 1])];
        @test all(p == policy_4x3((bounds[k] + bounds[k + 1]) / 2) for p in inside);
    end
    # a very negative living reward makes the agent head for the nearest exit, even the -1
    @test policy_4x3(-2.0)[(2, 3)] == right;
end

# 17-Making-Complex-Decision/ex_10
@testset "ch17_ex10" begin
    for r in [-100.0, -3.0, 0.0, 3.0]
        local mdp = GridMarkovDecisionProcess((1, 1), Set([(3, 3)]),
                                                Array{Union{Nothing, Float64}, 2}([-1.0 -1.0 -1.0; -1.0 -1.0 -1.0; r -1.0 10.0]), gamma=0.99);
        local U = value_iteration(mdp, epsilon=1e-4);
        local pi_vi = optimal_policy(mdp, U);
        local pi_pi = policy_iteration(mdp, rng=MersenneTwister(10));
        # the two policies are greedy with respect to the utilities of value iteration
        for s in mdp.states
            local best = expected_utility(mdp, U, s, pi_vi[s]);
            @test isapprox(expected_utility(mdp, U, s, pi_pi[s]), best, atol=1e-2 * max(1.0, abs(best)));
        end
        if (r == 3.0)
            # the agent stays in the top left square forever
            @test pi_vi[(3, 1)] in (up, left);
        elseif (r == -100.0)
            # the agent leaves the top left square at once
            @test pi_vi[(3, 1)] == right;
        end
    end
end

# 17-Making-Complex-Decision/ex_11
@testset "ch17_ex11" begin
    # the 101x3 world: Up leads to +50 and then 100 squares of -1, Down to -50 and then 100 squares of +1
    local make = function(gamma)
        local transitions = Dict{String, Any}("S"=>Dict("Up"=>[(1.0, "U1")], "Down"=>[(1.0, "D1")]));
        local rewards = Dict{String, Float64}("S"=>0.0);
        for row in ["U", "D"], k in 1:101
            rewards[string(row, k)] = (k == 1) ? ((row == "U") ? 50.0 : -50.0) : ((row == "U") ? -1.0 : 1.0);
            (k < 101) && (transitions[string(row, k)] = Dict(a=>[(1.0, string(row, k + 1))] for a in ["Up", "Down"]));
        end
        return MDP2("S", Set(["Up", "Down"]), Set(["U101", "D101"]), transitions, reward=rewards, gamma=gamma);
    end
    local utility_up = gamma -> 50 * gamma - sum(gamma^k for k in 2:101);
    local utility_down = gamma -> -50 * gamma + sum(gamma^k for k in 2:101);
    for gamma in [0.5, 0.9, 0.99]
        local mdp = make(gamma);
        local U = value_iteration(mdp, epsilon=1e-8);
        @test isapprox(gamma * U["U1"], utility_up(gamma), atol=1e-6);
        @test isapprox(gamma * U["D1"], utility_down(gamma), atol=1e-6);
    end
    # the discount at which the two actions are equally good
    local lo, hi = 0.5, 0.999;
    while (hi - lo > 1e-9)
        local mid = (lo + hi) / 2;
        (utility_up(mid) > utility_down(mid)) ? (lo = mid) : (hi = mid);
    end
    @test 0.98 < lo < 0.99;
    @test optimal_policy(make(lo - 1e-3), value_iteration(make(lo - 1e-3), epsilon=1e-8))["S"] == "Up";
    @test optimal_policy(make(hi + 1e-3), value_iteration(make(hi + 1e-3), epsilon=1e-8))["S"] == "Down";
end

# 17-Making-Complex-Decision/ex_12
@testset "ch17_ex12" begin
    local mdp = MDP2(1, Set(["a", "b"]), Set([3]),
                    Dict(1=>Dict("a"=>[(0.8, 2), (0.2, 1)], "b"=>[(0.1, 3), (0.9, 1)]),
                        2=>Dict("a"=>[(0.8, 1), (0.2, 2)], "b"=>[(0.1, 3), (0.9, 2)])),
                    reward=Dict(1=>-1.0, 2=>-2.0, 3=>0.0), gamma=0.9999);
    local pi = policy_iteration(mdp, pi=Dict(1=>"b", 2=>"b", 3=>nothing));
    local U = value_iteration(mdp, epsilon=1e-4);
    @test pi[1] == "b" && pi[2] == "a";
    @test optimal_policy(mdp, U)[1] == pi[1] && optimal_policy(mdp, U)[2] == pi[2];
    local U_pi = policy_evaluation(pi, Dict(s=>0.0 for s in mdp.states), mdp, k=200000);
    @test all(isapprox(U_pi[s], U[s], atol=0.05) for s in mdp.states);
    # undiscounted, U(1) = -1 / 0.1 and U(2) = (-2 + 0.8 U(1)) / 0.8
    @test isapprox(U[1], -10.0, atol=0.1) && isapprox(U[2], -12.5, atol=0.1);
end

# 17-Making-Complex-Decision/ex_13
@testset "ch17_ex13" begin
    local mdp = aima.sequential_decision_environment;
    local rng = MersenneTwister(13);
    local pi = policy_iteration(mdp, rng=rng);
    local U = policy_evaluation(pi, Dict(s=>0.0 for s in mdp.states), mdp, k=1000);
    for start in mdp.states
        local n = 3000;
        local total = 0.0;
        for i in 1:n
            local s, discount, ret = start, 1.0, 0.0;
            while (true)
                ret += discount * reward(mdp, s);
                (s in mdp.terminal_states) && break;
                s = take_single_action(mdp, s, pi[s], rng=rng);
                discount *= mdp.gamma;
            end
            total += ret;
        end
        @test isapprox(total / n, U[start], atol=0.03);
    end
end

# 17-Making-Complex-Decision/ex_15
@testset "ch17_ex15" begin
    # the 4x3 POMDP: the transitions of the 4x3 world (the terminal states absorb the agent) and a
    # sensor of the number of adjacent walls, 1 in the third column and 2 elsewhere, wrong with probability 0.1
    local mdp = aima.sequential_decision_environment;
    local states = sort(collect(mdp.states));
    local n = length(states);
    local index = Dict(s=>i for (i, s) in enumerate(states));
    local moves = [up, down, left, right];
    local transitions = map(moves) do a
        local T = zeros(n, n);
        for s in states
            if (s in mdp.terminal_states)
                T[index[s], index[s]] = 1.0;
            else
                for (p, s_prime) in transition_model(mdp, s, a)
                    T[index[s], index[s_prime]] += p;
                end
            end
        end
        T
    end
    local walls = s -> (s[2] == 3) ? 1 : 2;
    local E = [(walls(s) == o) ? 0.9 : 0.1 for s in states, o in 1:2];
    local pomdp = POMDP(["Up", "Down", "Left", "Right"], transitions, [E, E, E, E],
                        [zeros(n) for a in moves], [string(s) for s in states]);
    local b0 = [(s in mdp.terminal_states) ? 0.0 : 1 / 9 for s in states];
    # the Bayes update computed state by state
    local bayes = function(b)
        local b_prime = zeros(n);
        for s in states, (p, s_prime) in ((s in mdp.terminal_states) ? [(1.0, s)] : transition_model(mdp, s, left))
            b_prime[index[s_prime]] += p * b[index[s]];
        end
        b_prime = [b_prime[index[s]] * ((walls(s) == 1) ? 0.9 : 0.1) for s in states];
        return b_prime ./ sum(b_prime);
    end
    local b1 = update_belief(pomdp, b0, "Left", 1);
    @test sum(b1) ≈ 1.0 && b1 ≈ bayes(b0);
    local b2 = update_belief(pomdp, b1, "Left", 1);
    @test sum(b2) ≈ 1.0 && b2 ≈ bayes(b1);
    # the agent believes more strongly to be in the third column
    @test sum(b2[index[s]] for s in states if s[2] == 3) > sum(b1[index[s]] for s in states if s[2] == 3);
end

# 17-Making-Complex-Decision/ex_17
@testset "ch17_ex17" begin
    # the two-state POMDP of the book (Stay and Go succeed with probability 0.9, R(0) = 0 and R(1) = 1),
    # with a sensor that is right with probability 0.9 in state 0 and says nothing in state 1
    local stay = [0.9 0.1; 0.1 0.9];
    local go = [0.1 0.9; 0.9 0.1];
    local E = [0.9 0.1; 0.5 0.5];
    local R = [0.0, 1.0];
    local gamma = 0.9;
    local pomdp = POMDP(["Stay", "Go"], [stay, go], [E, E], [R, R], ["0", "1"], gamma=gamma);
    local epsilon = 0.1;
    local U = pomdp_value_iteration(pomdp, epsilon=epsilon);
    local f = p -> pomdp_utility(U, [1 - p, p]);
    # the upper envelope of the alpha vectors is convex
    local ps = range(0, 1, length=101);
    @test all(f(ps[i]) <= (f(ps[i - 1]) + f(ps[i + 1])) / 2 + 1e-9 for i in 2:(length(ps) - 1));
    # and it dominates repeating one action forever
    for T in [stay, go]
        local alpha = (I - gamma * T) \ R;
        @test all(f(p) >= sum([1 - p, p] .* alpha) - 2 * epsilon for p in ps);
    end
    # being sure of state 1 is better than being sure of state 0
    @test f(1.0) > f(0.0);
end

# 17-Making-Complex-Decision/ex_18
@testset "ch17_ex18" begin
    local rng = MersenneTwister(18);
    local found = 0;
    for k in 1:500
        local p1, p2 = rand(rng, -5:5, 3, 3), rand(rng, -5:5, 3, 3);
        local s1, s2 = dominant_strategy(p1), dominant_strategy(permutedims(p2));
        if (s1 !== nothing && s2 !== nothing)
            found += 1;
            @test (s1, s2) in pure_nash_equilibria(p1, p2);
        end
    end
    @test found > 0;
    # a coordination game has two Nash equilibria and no dominant strategy
    local c = [2 0; 0 1];
    @test pure_nash_equilibria(c, c) == [(1, 1), (2, 2)];
    @test dominant_strategy(c) === nothing && dominant_strategy(permutedims(c)) === nothing;
end

# check that the mixed strategy of the row player guarantees the value against every column
function check_zero_sum(payoff::AbstractMatrix)
    local value, x, y = solve_zero_sum_game(payoff);
    @test sum(x) ≈ 1.0 && all(x .>= -1e-12) && sum(y) ≈ 1.0 && all(y .>= -1e-12);
    @test all(sum(x .* payoff[:, j]) >= value - 1e-9 for j in 1:size(payoff, 2));
    @test all(sum(payoff[i, :] .* y) <= value + 1e-9 for i in 1:size(payoff, 1));
    @test isapprox(value, 0, atol=1e-9);
    return x;
end

# 17-Making-Complex-Decision/ex_19
@testset "ch17_ex19" begin
    # rock, paper, scissors, fire, water: +1 to the row player when its choice beats the column's
    local beats = Dict("R"=>["S", "W"], "P"=>["R", "W"], "S"=>["P", "W"], "F"=>["R", "P", "S"], "W"=>["F"]);
    local names = ["R", "P", "S", "F", "W"];
    local payoff = [(b in beats[a]) ? 1 : ((a in beats[b]) ? -1 : 0) for a in names, b in names];
    @test payoff == -permutedims(payoff);
    check_zero_sum(payoff);
end

# 17-Making-Complex-Decision/ex_20
@testset "ch17_ex20" begin
    # three-finger Morra: the even player (rows) wins the total of the fingers when it is even
    local payoff = [iseven(i + j) ? i + j : -(i + j) for i in 1:3, j in 1:3];
    local x = check_zero_sum(payoff);
end

# 17-Making-Complex-Decision/ex_22
@testset "ch17_ex22" begin
    # rows: politicians contract, do nothing, expand; columns: the Fed contracts, does nothing, expands
    local pol = [1 4 6; 2 5 9; 3 7 8];
    local fed = [7 9 6; 8 5 4; 3 2 1];
    local equilibria = pure_nash_equilibria(pol, fed);
    @test !isempty(equilibria);
    for (i, j) in equilibria
        @test all(pol[k, j] <= pol[i, j] for k in 1:3) && all(fed[i, k] <= fed[i, j] for k in 1:3);
    end
    @test iterated_dominance(pol, fed) == ([3], [1]);
    @test equilibria == [(3, 1)];
end

# the values of the two-player line game on the squares 1..n: A starts on 1 and wins on n, B starts
# on n and wins on 1, a player may jump over the other one; a state is (player to move, a, b), and
# value iteration alternates the max of A and the min of B until it is stable
function line_game_values(n::Int64)
    local moves = function(who, a, b)
        local me, other = (who == 'A') ? (a, b) : (b, a);
        local result = [];
        for d in (-1, 1)
            local t = me + d;
            (t == other) && (t = t + d);
            if (1 <= t <= n)
                push!(result, (who == 'A') ? ('B', t, b) : ('A', a, t));
            end
        end
        return result;
    end
    local states = [(w, a, b) for w in "AB" for a in 1:n for b in 1:n if a != b];
    local terminal = Dict(s=>((s[2] == n) ? 1 : -1) for s in states if (s[2] == n || s[3] == 1));
    local U = Dict(s=>get(terminal, s, 0) for s in states);
    while (true)
        local new = Dict(s=>(haskey(terminal, s) ? terminal[s] :
                             ((s[1] == 'A') ? maximum : minimum)(U[t] for t in moves(s...))) for s in states);
        (new == U) && return U;
        U = new;
    end
end

# 17-Making-Complex-Decision/ex_9
@testset "ch17_ex9" begin
    # A wins when n is even and loses when n is odd
    for n in 3:7
        @test line_game_values(n)[('A', 1, n)] == (iseven(n) ? 1 : -1);
    end
end
