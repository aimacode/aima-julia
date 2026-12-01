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
end
