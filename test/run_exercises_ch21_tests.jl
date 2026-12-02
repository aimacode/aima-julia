using Test;

using Random;

using LinearAlgebra;

using aima;

# Tests of the exercises of chapter 21 (Reinforcement Learning) of aima-exercises

# 21-Reinforcement-Learning/ex_1
@testset "ch21_ex1" begin
    local mdp = aima.sequential_decision_environment;
    local pi = optimal_policy(mdp, value_iteration(mdp, epsilon=1e-6));
    local U = policy_evaluation(pi, Dict(s=>0.0 for s in mdp.states), mdp, k=1000);
    # the states that the optimal policy visits often from (1, 1)
    local path = [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3)];
    local adp = PassiveADPAgentProgram(pi, mdp);
    local td = PassiveTDAgentProgram(pi, mdp, alpha=(n -> 60 / (59 + n)));
    local due = PassiveDUEAgentProgram(pi, mdp);
    local rng = MersenneTwister(21);
    for i in 1:300
        run_single_trial(adp, mdp, rng=rng);
    end
    for i in 1:2000
        run_single_trial(td, mdp, rng=rng);
    end
    # direct utility estimation averages the undiscounted rewards-to-go, so it is compared with the
    # evaluation of the policy in the same world without discount
    local mdp1 = GridMarkovDecisionProcess(mdp.initial, mdp.terminal_states, mdp.grid, gamma=1.0);
    local U1 = policy_evaluation(pi, Dict(s=>0.0 for s in mdp1.states), mdp1, k=1000);
    # the estimate is blended with the last trial with weight 1/2 (as in aima-python), so it is the
    # average of the estimates after each trial that converges
    local averages = Dict(s=>0.0 for s in path);
    local trials = 1000;
    for i in 1:trials
        run_single_trial(due, mdp1, rng=rng);
        estimate_U(due);
        for s in path
            averages[s] += get(due.U, s, 0.0) / trials;
        end
    end
    @test all(abs(adp.U[s] - U[s]) < 0.05 for s in path);
    @test all(abs(td.U[s] - U[s]) < 0.1 for s in path);
    @test all(abs(averages[s] - U1[s]) < 0.05 for s in path);
end

# 21-Reinforcement-Learning/ex_6
@testset "ch21_ex6" begin
    # the two-square vacuum world as an MDP: the state is "<location><dirt in A><dirt in B>", each dirty
    # square costs 1 per step, and the episode ends when both squares are clean
    local states = [string(l, a, b) for l in "AB" for a in "01" for b in "01"];
    local next = function(s, action)
        local l, a, b = s[1], s[2], s[3];
        (action == "Left") && return string('A', a, b);
        (action == "Right") && return string('B', a, b);
        return (l == 'A') ? string(l, '0', b) : string(l, a, '0');
    end
    local terminal = Set(["A00", "B00"]);
    local transitions = Dict(s=>Dict(a=>[(1.0, next(s, a))] for a in ["Left", "Right", "Suck"]) for s in states if !(s in terminal));
    local rewards = Dict(s=>-0.1 - (s[2] == '1') - (s[3] == '1') for s in states);
    local mdp = MDP2("A11", Set(["Left", "Right", "Suck"]), terminal, transitions, reward=rewards, gamma=0.9);
    local agent = QLearningAgentProgram(mdp, 3, 0.0, alpha=(n -> 60 / (59 + n)));
    local rng = MersenneTwister(6);
    for i in 1:300
        run_single_trial(agent, mdp, rng=rng);
    end
    # the greedy policy of the learned Q cleans both squares from the start state in at most 3 steps
    local s = "A11";
    local steps = 0;
    while (!(s in terminal) && steps < 10)
        s = next(s, argmax(a -> get(agent.Q, (s, a), -Inf), ["Left", "Right", "Suck"]));
        steps += 1;
    end
    @test s in terminal && steps == 3;
    # as in the community answer, on the model of the answer: each step costs 0.1 per dirty square and
    # 0.05 more, the clean states are terminal with reward +1; the greedy plans of the learned Q are
    # optimal and max_a Q(s, a) is the true utility
    local move(s, a) = (a == "Suck") ? (s[1], s[2] && s[1] != 'A', s[3] && s[1] != 'B') : ((a == "Left") ? 'A' : 'B', s[2], s[3]);
    local all_states = [(l, a, b) for l in "AB" for a in (true, false) for b in (true, false)];
    local clean = Set(s for s in all_states if !s[2] && !s[3]);
    local starts = [s for s in all_states if !(s in clean)];
    local vacuum(start) = MDP2(start, Set(["Left", "Right", "Suck"]), clean,
                                Dict(s=>Dict(a=>[(1.0, move(s, a))] for a in ["Left", "Right", "Suck"]) for s in all_states if !(s in clean)),
                                reward=Dict(s=>((s in clean) ? 1.0 : -0.1 * (s[2] + s[3]) - 0.05) for s in all_states), gamma=0.9);
    local learner = QLearningAgentProgram(vacuum(starts[1]), 3, 2, alpha=(n -> 60 / (59 + n)));
    for k in 0:599
        run_single_trial(learner, vacuum(starts[k % length(starts) + 1]), rng=rng);
    end
    local plan = function(start)
        local s, actions = start, String[];
        while (!(s in clean) && length(actions) < 4)
            push!(actions, argmax(a -> get(learner.Q, (s, a), -Inf), ["Left", "Right", "Suck"]));
            s = move(s, actions[end]);
        end
        return actions;
    end
    @test plan(('A', true, true)) == ["Suck", "Right", "Suck"];
    @test plan(('A', false, true)) == ["Right", "Suck"] && plan(('B', true, false)) == ["Left", "Suck"];
    @test plan(('A', true, false)) == plan(('B', false, true)) == ["Suck"];
    local U = value_iteration(vacuum(starts[1]), epsilon=1e-9);
    for (start, u) in [(('A', true, true), 0.2225), (('A', true, false), 0.75), (('A', false, true), 0.525)]
        for state in (start, ('B', start[3], start[2]))
            @test abs(maximum(get(learner.Q, (state, a), -Inf) for a in ["Left", "Right", "Suck"]) - u) < 1e-3;
            @test isapprox(U[state], u, atol=1e-6);
        end
    end
end

# 21-Reinforcement-Learning/ex_10
@testset "ch21_ex10" begin
    # a deterministic 10x10 grid with the goal +1 in the corner (10, 10) and the reward -0.04 elsewhere
    local n, gamma, r = 10, 0.9, -0.04;
    local name = (x, y) -> string(x, ",", y);
    local moves = Dict("N"=>(0, 1), "S"=>(0, -1), "E"=>(1, 0), "W"=>(-1, 0));
    local transitions = Dict(name(x, y)=>Dict(a=>[(1.0, name(clamp(x + d[1], 1, n), clamp(y + d[2], 1, n)))] for (a, d) in moves)
                            for x in 1:n for y in 1:n if (x, y) != (n, n));
    local rewards = Dict(name(x, y)=>((x, y) == (n, n) ? 1.0 : r) for x in 1:n for y in 1:n);
    local mdp = MDP2(name(1, 1), Set(keys(moves)), Set([name(n, n)]), transitions, reward=rewards, gamma=gamma);
    local U = value_iteration(mdp, epsilon=1e-9);
    # the true utility after the d steps to the goal
    local truth = (x, y) -> (d = (n - x) + (n - y); r * (1 - gamma^d) / (1 - gamma) + gamma^d);
    @test all(isapprox(U[name(x, y)], truth(x, y), atol=1e-6) for x in 1:n for y in 1:n);
    # the residual of the least-squares fit of U on (1, x, y) drops when the distance to the goal is added
    local cells = [(x, y) for x in 1:n for y in 1:n];
    local u = [U[name(x, y)] for (x, y) in cells];
    local X1 = [[1.0, x, y][k] for (x, y) in cells, k in 1:3];
    local X2 = [[1.0, x, y, gamma^((n - x) + (n - y))][k] for (x, y) in cells, k in 1:4];
    local residual = X -> norm(X * (X \ u) - u);
    @test residual(X2) < residual(X1) / 10;
    # as in the community answer: the least-squares plane in the coordinates of the book and its sum of
    # squared residuals, undiscounted (U is 1 minus 0.04 per step to the goal), for (a) the +1 at
    # (10, 10), (b) with the -1 at (10, 1), (c) with obstacles, (d) with the wall from (5, 2) to (5, 9),
    # and (e) the +1 at (5, 5); gamma is 1 - 1e-12, since value iteration stops on a strict inequality
    local plane = function(goal; bad=nothing, blocked=[])
        local cells = [(x, y) for x in 1:n for y in 1:n if !((x, y) in blocked)];
        local terminals = Set(filter(!isnothing, [goal, bad]));
        local step = (c, d) -> (t = (c[1] + d[1], c[2] + d[2]); (t in cells) ? t : c);
        local transitions = Dict(c=>Dict(a=>[(1.0, step(c, d))] for (a, d) in moves) for c in cells if !(c in terminals));
        local rewards = Dict(c=>((c == goal) ? 1.0 : ((c == bad) ? -1.0 : r)) for c in cells);
        local U = value_iteration(MDP2(cells[1], Set(keys(moves)), terminals, transitions, reward=rewards, gamma=1 - 1e-12), epsilon=1e-9);
        local X = [[1.0, c[1], c[2]][k] for c in cells, k in 1:3];
        local u = [U[c] for c in cells];
        local theta = X \ u;
        return theta, sum((X * theta .- u) .^ 2);
    end
    local obstacles = [(1, 2), (1, 5), (3, 7), (4, 6), (6, 5), (6, 10), (7, 2), (7, 3), (8, 4), (9, 4)];
    for ((theta, sse), coefficients, residual) in [(plane((10, 10)), [0.2, 0.04, 0.04], 0.0),
                                                     (plane((10, 10), bad=(10, 1)), [0.1836, 0.0311, 0.0489], 2.5307),
                                                     (plane((10, 10), bad=(10, 1), blocked=obstacles), [0.1798, 0.0319, 0.0475], 2.5857),
                                                     (plane((10, 10), bad=(10, 1), blocked=[(5, y) for y in 2:9]), [0.1796, 0.0311, 0.0494], 2.5259),
                                                     (plane((5, 5)), [0.8667, -0.0061, -0.0061], 0.6594)]
        @test isapprox(theta, coefficients, atol=1e-4) && abs(sse - residual) < 1e-4;
    end
end

# the 4x3 world of the chapter without discounting, and its optimal policy
world_4x3() = GridMarkovDecisionProcess((1, 1), Set([(2, 4), (3, 4)]), aima.sequential_decision_environment.grid, gamma=1.0);

policy_4x3() = optimal_policy(aima.sequential_decision_environment, value_iteration(aima.sequential_decision_environment, epsilon=1e-6));

# passive ADP with prioritized sweeping: after each transition the model is updated as by the ADP
# agent, then at most 'budget' Bellman updates are made, taking first the states whose utility
# would change most and queueing the predecessors of every updated state
mutable struct PrioritizedSweepingADPAgentProgram <: aima.AgentProgram
    state
    action
    U::Dict
    pi::Dict
    mdp::PassiveADPAgentMDP
    N_sa::Dict
    N_s_prime_sa::Dict
    budget::Int64
end

PrioritizedSweepingADPAgentProgram(pi::Dict, mdp; budget::Int64=5) =
    PrioritizedSweepingADPAgentProgram(nothing, nothing, Dict(), pi,
                                       PassiveADPAgentMDP(mdp.initial, mdp.actions, mdp.terminal_states, mdp.gamma),
                                       Dict(), Dict(), budget);

function aima.execute(agent::PrioritizedSweepingADPAgentProgram, percept::Tuple{Any, Any})
    local s_prime, r_prime = percept;
    local model = agent.mdp.mdp;
    push!(model.states, s_prime);
    if (!haskey(model.reward, s_prime))
        agent.U[s_prime] = r_prime;
        model.reward[s_prime] = r_prime;
    end
    local s, a = agent.state, agent.action;
    if (s !== nothing)
        agent.N_sa[(s, a)] = get(agent.N_sa, (s, a), 0) + 1;
        agent.N_s_prime_sa[(s_prime, s, a)] = get(agent.N_s_prime_sa, (s_prime, s, a), 0) + 1;
        for ((t, state, action), n) in agent.N_s_prime_sa
            if ((state, action) == (s, a))
                get!(model.transitions, (s, a), Dict())[t] = n / agent.N_sa[(s, a)];
            end
        end
    end
    local queue = [(0.0, (s === nothing) ? s_prime : s)];
    local updates = 0;
    while (!isempty(queue) && updates < agent.budget)
        local _, x = popat!(queue, argmax(first.(queue)));
        local outcomes = (x in model.terminal_states) ? [] : transition_model(agent.mdp, x, agent.pi[x]);
        isempty(outcomes) && continue;
        local new = model.reward[x] + model.gamma * sum(p * get(agent.U, t, 0.0) for (p, t) in outcomes);
        local change = abs(new - get(agent.U, x, 0.0));
        agent.U[x] = new;
        updates = updates + 1;
        for ((pred, action), distribution) in model.transitions
            if (haskey(distribution, x) && action == get(agent.pi, pred, nothing))
                push!(queue, (change * distribution[x], pred));
            end
        end
    end
    if (s_prime in model.terminal_states)
        agent.state, agent.action = nothing, nothing;
    else
        agent.state, agent.action = s_prime, agent.pi[s_prime];
    end
    return agent.action;
end

# 21-Reinforcement-Learning/ex_3
@testset "ch21_ex3" begin
    local mdp, pi = world_4x3(), policy_4x3();
    # the same trials (the policy is fixed, so the same seed gives the same trials) for the ADP agent
    # with a full policy evaluation per step and for the one with at most 8 updates per step
    local full = PassiveADPAgentProgram(pi, mdp);
    local sweeping = PrioritizedSweepingADPAgentProgram(pi, mdp, budget=8);
    for (agent, rng) in ((full, MersenneTwister(3)), (sweeping, MersenneTwister(3)))
        for i in 1:150
            run_single_trial(agent, mdp, rng=rng);
        end
    end
    @test all(abs(sweeping.U[s] - full.U[s]) < 0.1 for s in [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3)]);
end

# direct utility estimation with the linear approximation U(s) = theta . features(s): at the end of
# each trial the reward-to-go u of every visited state moves theta by the Widrow-Hoff rule
# theta <- theta + alpha (u - U(s)) features(s)
mutable struct LinearDUEAgentProgram <: aima.AgentProgram
    state
    action
    pi::Dict
    terminal_states::Set
    s_history::AbstractVector
    r_history::AbstractVector
    features::Function
    theta::Vector{Float64}
    alpha::Float64
end

LinearDUEAgentProgram(pi::Dict, mdp, features::Function; alpha::Float64=0.01) =
    LinearDUEAgentProgram(nothing, nothing, pi, mdp.terminal_states, [], [], features, zeros(length(features(mdp.initial))), alpha);

function aima.execute(agent::LinearDUEAgentProgram, percept::Tuple{Any, Any})
    local s_prime, r_prime = percept;
    push!(agent.s_history, s_prime);
    push!(agent.r_history, r_prime);
    agent.state, agent.action = (s_prime in agent.terminal_states) ? (nothing, nothing) : (s_prime, agent.pi[s_prime]);
    return agent.action;
end

linear_utility(agent::LinearDUEAgentProgram, s) = dot(agent.theta, agent.features(s));

function linear_estimate!(agent::LinearDUEAgentProgram)
    for (i, s) in enumerate(agent.s_history)
        local error = sum(agent.r_history[i:end]) - linear_utility(agent, s);
        agent.theta = agent.theta .+ agent.alpha * error .* agent.features(s);
    end
    agent.s_history, agent.r_history = [], [];
    return agent.theta;
end

# the 10x10 world with the reward +1 in the goal (a terminal state) and -0.04 elsewhere, started in 'initial'
function ten_by_ten(goal, initial; gamma::Float64=1.0)
    local grid = Array{Union{Nothing, Float64}, 2}(fill(-0.04, 10, 10));
    grid[goal...] = 1.0;
    return GridMarkovDecisionProcess(initial, Set([goal]), grid, gamma=gamma);
end

# the mean absolute errors of the tabular and of the linear estimates w.r.t. the true utilities U,
# and their mean gap, over the nonterminal states that the tabular agent visited
function due_errors(tabular::PassiveDUEAgentProgram, linear::LinearDUEAgentProgram, U::Dict, terminals)
    local seen = sort([s for s in keys(tabular.U) if !(s in terminals)]);
    mean(f) = sum(f(s) for s in seen) / length(seen);
    return (mean(s -> abs(tabular.U[s] - U[s])), mean(s -> abs(linear_utility(linear, s) - U[s])),
            mean(s -> abs(linear_utility(linear, s) - tabular.U[s])));
end

# 21-Reinforcement-Learning/ex_7
@testset "ch21_ex7" begin
    local rng = MersenneTwister(7);
    local tabular_rng = MersenneTwister(70);
    local mean_gap = Dict();
    local errors = Dict();
    for goal in [(10, 10), (5, 5)]
        local planning = ten_by_ten(goal, (1, 1), gamma=0.999);
        local pi = optimal_policy(planning, value_iteration(planning, epsilon=1e-4));
        # the true utilities of the policy without discount
        local undiscounted = ten_by_ten(goal, (1, 1));
        local U = policy_evaluation(pi, Dict(s=>0.0 for s in undiscounted.states), undiscounted, k=500);
        local starts = sort([s for s in planning.states if s != goal]);
        local linear = LinearDUEAgentProgram(pi, planning, (s -> [1.0, (s[1] - 1) / 9, (s[2] - 1) / 9]), alpha=0.05);
        # the tabular agent starts from the same states, drawing the outcomes from its own generator
        local tabular = PassiveDUEAgentProgram(pi, planning);
        local seen = Set();
        for i in 1:300
            local start = starts[1 + floor(Int64, rand(rng) * length(starts))];
            run_single_trial(linear, ten_by_ten(goal, start), rng=rng);
            # every trial ends in the +1 state
            @test last(linear.s_history) == goal;
            union!(seen, linear.s_history);
            linear_estimate!(linear);
            run_single_trial(tabular, ten_by_ten(goal, start), rng=tabular_rng);
            estimate_U(tabular);
        end
        delete!(seen, goal);
        mean_gap[goal] = sum(abs(linear_utility(linear, s) - U[s]) for s in seen) / length(seen);
        errors[goal] = due_errors(tabular, linear, U, Set([goal]));
    end
    # U is about linear in x and y when the goal is in a corner, not when it is in the middle
    @test mean_gap[(10, 10)] < mean_gap[(5, 5)] / 2;
    # the values that MersenneTwister gives with this seed, which change with the Julia version; the
    # book fixes no outcome
    local pinned = Dict(v"1.10" => (0.05627223400621552, 0.1294154770071045),
                        v"1.11" => (0.01126937515800237, 0.12289510396563438),
                        v"1.13" => (0.011270017375629384, 0.1546577694778926));
    local version = VersionNumber(VERSION.major, VERSION.minor);
    if haskey(pinned, version)
        @test all(isapprox.((mean_gap[(10, 10)], mean_gap[(5, 5)]), pinned[version], atol=1e-12));
    end
    # the same in the 4x3 world, with the optimal policy
    local mdp = aima.sequential_decision_environment;
    local pi = optimal_policy(mdp, value_iteration(mdp, epsilon=1e-6));
    local mdp1 = GridMarkovDecisionProcess(mdp.initial, mdp.terminal_states, mdp.grid, gamma=1.0);
    local U = policy_evaluation(pi, Dict(s=>0.0 for s in mdp1.states), mdp1, k=1000);
    local starts = sort([s for s in mdp1.states if !(s in mdp1.terminal_states)]);
    local linear = LinearDUEAgentProgram(pi, mdp1, (s -> [1.0, (s[2] - 1) / 3, (s[1] - 1) / 2]), alpha=0.05);
    local tabular = PassiveDUEAgentProgram(pi, mdp1);
    for i in 1:300
        local start = starts[1 + floor(Int64, rand(rng) * length(starts))];
        local world = GridMarkovDecisionProcess(start, mdp.terminal_states, mdp.grid, gamma=1.0);
        run_single_trial(linear, world, rng=rng);
        linear_estimate!(linear);
        run_single_trial(tabular, world, rng=tabular_rng);
        estimate_U(tabular);
    end
    errors["4x3"] = due_errors(tabular, linear, U, mdp1.terminal_states);
    # as in the community answer, the linear estimates are close to the tabular ones and to the true
    # utilities with the goal in the corner, and worse than the tabular ones with the goal in the
    # middle; that they are better in the corner and worse in the 4x3 world holds with Julia 1.11
    # only, as the tabular estimates, which halve the old estimate at each trial, stay noisy
    @test errors[(10, 10)][2] < errors[(5, 5)][2] / 2;
    @test errors[(5, 5)][2] > errors[(5, 5)][1];
    @test errors[(10, 10)][3] < errors[(5, 5)][3] / 2;
    # the errors (tabular, linear) in the corner, in the middle and in the 4x3 world; they cannot
    # equal those of aima-python, (0.044, 0.020), (0.030, 0.145) and (0.076, 0.117)
    local pinned_errors = Dict(v"1.10" => ((0.034554295639100126, 0.05627223400621552),
                                           (0.03615725864972583, 0.12941547700710448),
                                           (0.2120792129537944, 0.07860977281605473)),
                               v"1.11" => ((0.045463947195113825, 0.011001105859579384),
                                           (0.035274193250255194, 0.12289510396563438),
                                           (0.11621484762799689, 0.24738962398263492)),
                               v"1.13" => ((0.0476445800822406, 0.011270017375629387),
                                           (0.03936153745436999, 0.15465776947789256),
                                           (0.14172335854760817, 0.1335816414510241)));
    if haskey(pinned_errors, version)
        for (world, values) in zip([(10, 10), (5, 5), "4x3"], pinned_errors[version])
            @test all(isapprox.(errors[world][1:2], values, atol=1e-12));
        end
    end
end

# the softmax policy pi_theta(s, a) proportional to exp(theta[(s, a)]), with theta a Dict that
# defaults to 0, so that an empty theta is the uniform policy
function softmax_policy(theta::Dict, mdp, s)
    local acts = sort(collect(actions(mdp, s)));
    local w = [exp(get(theta, (s, a), 0.0)) for a in acts];
    return acts, w ./ sum(w);
end

# the index chosen by the number u in [0, 1) among the given probabilities
pick(probabilities, u) = something(findfirst(>(u), cumsum(probabilities)), length(probabilities));

# run the softmax policy of theta from the initial state, drawing every random choice (the action,
# then the outcome) from the numbers 'randoms' in [0, 1), as PEGASUS fixes a scenario; return the
# discounted return and the steps as (state, action, (actions, probabilities), reward)
function policy_rollout(mdp, theta::Dict, randoms::AbstractVector; max_steps::Int64=length(randoms) ÷ 2)
    local s, total, discount, steps, k = mdp.initial, 0.0, 1.0, [], 0;
    for i in 1:max_steps
        local r = reward(mdp, s);
        total = total + discount * r;
        if (s in mdp.terminal_states)
            push!(steps, (s, nothing, nothing, r));
            break;
        end
        local acts, probabilities = softmax_policy(theta, mdp, s);
        local a = acts[pick(probabilities, randoms[k += 1])];
        push!(steps, (s, a, (acts, probabilities), r));
        local outcomes = transition_model(mdp, s, a);
        s = outcomes[pick([p for (p, _) in outcomes], randoms[k += 1])][2];
        discount = discount * mdp.gamma;
    end
    return total, steps;
end

# REINFORCE: after each episode of the softmax policy, theta moves along G_t grad log pi(a_t | s_t),
# with G_t the discounted return from t
function reinforce(mdp; episodes::Int64=200, alpha::Float64=0.1, rng::AbstractRNG, max_steps::Int64=100)
    local theta = Dict();
    for i in 1:episodes
        local _, steps = policy_rollout(mdp, theta, rand(rng, 2 * max_steps), max_steps=max_steps);
        local rewards = [step[4] for step in steps];
        for (t, (s, a, choice, _)) in enumerate(steps)
            (a === nothing) && break;
            local g = sum(mdp.gamma^(k - 1) * r for (k, r) in enumerate(rewards[t:end]));
            for (b, p) in zip(choice...)
                theta[(s, b)] = get(theta, (s, b), 0.0) + alpha * g * ((b == a) - p);
            end
        end
    end
    return theta;
end

# PEGASUS: the random numbers of the scenarios are fixed in advance, so that the value of a policy
# is a deterministic function of theta, improved by hill climbing on the mean return
function pegasus(mdp; scenarios::Int64=20, steps::Int64=80, rng::AbstractRNG, max_steps::Int64=100)
    local fixed = [rand(rng, 2 * max_steps) for i in 1:scenarios];
    local value = theta -> sum(first(policy_rollout(mdp, theta, rs, max_steps=max_steps)) for rs in fixed) / scenarios;
    local theta, best = Dict(), value(Dict());
    local states = sort([s for s in mdp.states if !(s in mdp.terminal_states)]);
    local choose = v -> v[1 + floor(Int64, rand(rng) * length(v))];
    for i in 1:steps
        local s = choose(states);
        local a = choose(sort(collect(actions(mdp, s))));
        local candidate = copy(theta);
        candidate[(s, a)] = get(candidate, (s, a), 0.0) + choose([-1.0, 1.0]);
        local v = value(candidate);
        if (v > best)
            theta, best = candidate, v;
        end
    end
    return theta, best;
end

# 21-Reinforcement-Learning/ex_11
@testset "ch21_ex11" begin
    local mdp = aima.sequential_decision_environment;
    local rng = MersenneTwister(2111);
    local scenarios = [rand(rng, 200) for i in 1:30];
    local value = theta -> sum(first(policy_rollout(mdp, theta, rs)) for rs in scenarios) / length(scenarios);
    local initial = value(Dict());
    # both policy-search methods improve on the uniform policy
    @test value(reinforce(mdp, episodes=200, alpha=0.1, rng=rng)) > initial + 0.1;
    local theta, best = pegasus(mdp, scenarios=20, steps=80, rng=rng);
    @test best > initial + 0.1 && value(theta) > initial;
end

# play a game of tic-tac-toe between two players, and return its utility for X
function play_tic_tac_toe(game::TicTacToeGame, x::Function, o::Function)
    local state = game.initial;
    while (!aima.terminal_test(game, state))
        state = aima.result(game, state, ((state.turn == "X") ? x : o)(game, state));
    end
    return state.utility;
end

# a player that moves at random, with a uniform choice from rand(rng) that is the same on every Julia version
random_tic_tac_toe_player(rng::AbstractRNG) = (function(game, state)
                                                    local moves = collect(actions(game, state));
                                                    return moves[min(floor(Int64, rand(rng) * length(moves)) + 1, length(moves))];
                                                end);

# the games that a player wins, draws and loses against the random player, as X and as O
function tic_tac_toe_outcomes(game::TicTacToeGame, player::Function, rng::AbstractRNG; games::Int64=100)
    local opponent = random_tic_tac_toe_player(rng);
    local as_x = [play_tic_tac_toe(game, player, opponent) for _ in 1:games];
    local as_o = [-play_tic_tac_toe(game, opponent, player) for _ in 1:games];
    return Tuple((count(u > 0 for u in us), count(u == 0 for u in us), count(u < 0 for u in us)) for us in (as_x, as_o));
end

function check_ch21_ex9(seed::Int64)
    local game = TicTacToeGame();
    local weights = td_self_play(game, tic_tac_toe_features, episodes=1500, alpha=0.02, rng=MersenneTwister(seed));
    local learned = linear_evaluation_player(weights, tic_tac_toe_features, depth=2);
    local untrained = linear_evaluation_player(zeros(8), tic_tac_toe_features, depth=2);
    return weights, tic_tac_toe_outcomes(game, learned, MersenneTwister(seed)),
           tic_tac_toe_outcomes(game, untrained, MersenneTwister(seed));
end

# 21-Reinforcement-Learning/ex_9
@testset "ch21_ex9" begin
    local weights, learned_results, untrained_results = check_ch21_ex9(9);
    local learned_x, learned_o = (r[3] for r in learned_results);
    local untrained_x, untrained_o = (r[3] for r in untrained_results);
    # the centre is worth having for X, more than for O (the sign of the weight of O in the centre
    # is not the same for every seed)
    @test weights[3] > 0 && weights[3] > weights[4];
    # a pair of the player to move wins
    @test weights[8] < 0 < weights[5];
    @test learned_x == 0 && learned_x + learned_o < untrained_x + untrained_o;
    # the weights and the games won, drawn and lost (as X, as O) that MersenneTwister gives with this
    # seed, which change with the Julia version; the book fixes no outcome
    local since_1_11 = ([0.08930342708395131, 0.10657985647341743, 0.3240446685347326, -0.13988146139174001,
                         0.3661908183627314, -0.13228164929341926, 0.02721954962052444, -1.146820258760053],
                        ((99, 1, 0), (86, 14, 0)), ((93, 2, 5), (76, 9, 15)));
    local pinned = Dict(v"1.10" => ([0.12902404130013356, 0.1556295252090311, 0.33693339336553535, -0.11392277386862594,
                                     0.4571978994988194, -0.06259531258430734, 0.04125216982396168, -1.2317961987267212],
                                    ((97, 3, 0), (88, 12, 0)), ((92, 3, 5), (71, 10, 19))),
                        v"1.11" => since_1_11, v"1.13" => since_1_11);
    local version = VersionNumber(VERSION.major, VERSION.minor);
    if haskey(pinned, version)
        local expected_weights, expected_learned, expected_untrained = pinned[version];
        @test all(isapprox.(weights, expected_weights, atol=1e-12));
        @test learned_results == expected_learned && untrained_results == expected_untrained;
    end
end
