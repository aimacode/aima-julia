using Test;

using aima;

using aima.utils;

using Random;

# the trials below draw from a seeded generator, so the bounds hold on the same runs
trials_rng = MersenneTwister(1);

#The following reinforcement learning tests are from the aima-python doctests

north, south, west, east = (1, 0), (-1, 0), (0, -1), (0, 1);

policy = Dict([Pair((1, 1), north),
                Pair((1, 2), west),
                Pair((1, 3), west),
                Pair((1, 4), west),
                Pair((2, 1), north),
                Pair((2, 3), north),
                Pair((2, 4), nothing),
                Pair((3, 1), east),
                Pair((3, 2), east),
                Pair((3, 3), east),
                Pair((3, 4), nothing)])

passive_adp_agent = PassiveADPAgentProgram(policy, aima.sequential_decision_environment);
for i in 1:75
    aima.run_single_trial(passive_adp_agent, aima.sequential_decision_environment, rng=trials_rng);
end

@test (passive_adp_agent.U[(1, 1)] > 0.15);
println("passive_adp_agent.U[(1, 1)] (expected ~0.3): ", passive_adp_agent.U[(1, 1)]);

@test (passive_adp_agent.U[(2, 1)] > 0.15);
println("passive_adp_agent.U[(2, 1)] (expected ~0.4): ", passive_adp_agent.U[(2, 1)]);

@test (passive_adp_agent.U[(1, 2)] > 0);
println("passive_adp_agent.U[(1, 2)] (expected ~0.2): ", passive_adp_agent.U[(1, 2)]);

passive_td_agent = PassiveTDAgentProgram(policy,
                                        aima.sequential_decision_environment,
                                        alpha=(function(n::Number)
                                                    return (60/(59+n));
                                                end));

for i in 1:200
    aima.run_single_trial(passive_td_agent, aima.sequential_decision_environment, rng=trials_rng);
end

@test (passive_td_agent.U[(1, 1)] > 0.15);
println("passive_td_agent.U[(1, 1)] (expected ~0.3): ", passive_td_agent.U[(1, 1)]);

@test (passive_td_agent.U[(2, 1)] > 0.15);
println("passive_td_agent.U[(2, 1)] (expected ~0.35): ", passive_td_agent.U[(2, 1)]);

@test (passive_td_agent.U[(1, 2)] > 0.13);
println("passive_td_agent.U[(1, 2)] (expected ~0.25): ", passive_td_agent.U[(1, 2)]);

qlearning_agent = QLearningAgentProgram(aima.sequential_decision_environment,
                                        5,
                                        2,
                                        alpha=(function(n::Number)
                                                    return (60/(59 + n));
                                                end));

for i in 1:200
    aima.run_single_trial(qlearning_agent, aima.sequential_decision_environment, rng=trials_rng);
end

@test (qlearning_agent.Q[((2, 1), (1, 0))]>= -0.5);
println("qlearning_agent.Q[((2, 1), (1, 0))] expected (0.1): ", qlearning_agent.Q[((2, 1), (1, 0))]);

@test (qlearning_agent.Q[((1, 2), (-1, 0))] <= 0.5);
println("qlearning_agent.Q[((1, 2), (-1, 0))] expected (-0.1): ", qlearning_agent.Q[((1, 2), (-1, 0))]);


# The following tests are ported from the aima-python tests of reinforcement_learning.py


# [Section 22.2.1] direct utility estimation
let rng = MersenneTwister(1), due_agent = PassiveDUEAgentProgram(policy, aima.sequential_decision_environment)
    for i in 1:200
        run_single_trial(due_agent, aima.sequential_decision_environment, rng=rng);
        estimate_U(due_agent);
    end
    @test due_agent.U[(1, 1)] > 0.15;
    @test due_agent.U[(2, 1)] > 0.15;
    @test due_agent.U[(1, 2)] > 0;
    @test due_agent.U[(3, 4)] == 1.0;
end

# [Section 22.3.3] SARSA
let rng = MersenneTwister(1), sarsa_agent = SARSALearningAgentProgram(aima.sequential_decision_environment, 5, 2,
                                                                    alpha=(n -> 60 / (59 + n)))
    for i in 1:200
        run_single_trial(sarsa_agent, aima.sequential_decision_environment, rng=rng);
    end
    @test sarsa_agent.Q[((2, 1), (1, 0))] >= -0.5;
    @test sarsa_agent.Q[((1, 2), (-1, 0))] <= 0.5;
end

# after a terminal state the next trial starts from scratch: every trial takes at least one action
# from the initial state instead of ending at once, and the value of each terminal state is its reward
for agent_type in (QLearningAgentProgram, SARSALearningAgentProgram)
    local rng = MersenneTwister(1);
    local env = aima.sequential_decision_environment;
    local agent = agent_type(env, 5, 2, alpha=(n -> 60 / (59 + n)));
    local from_initial() = sum(get(agent.N_sa, (env.initial, a), 0) for a in env.actions);
    for i in 1:20
        local before = from_initial();
        run_single_trial(agent, env, rng=rng);
        run_single_trial(agent, env, rng=rng);
        @test from_initial() >= before + 2;
    end
    @test all(agent.Q[(t, nothing)] == reward(env, t) for t in env.terminal_states);
end

# [Section 22.3.1] the exploratory ADP agent learns the 4x3 world: it tries every action enough times,
# and then the utilities of the states on the optimal path from (1, 1) approach those of value iteration
# (the states off that path are seldom visited), and from (3, 3) it heads to the +1 in (3, 4)
let rng = MersenneTwister(1), env = aima.sequential_decision_environment,
    agent = ExploratoryADPAgentProgram(env, N_e=5, R_plus=2)
    for i in 1:300
        run_single_trial(agent, env, rng=rng);
    end
    local U = value_iteration(env, epsilon=0.001);
    @test all(get(agent.N_sa, (s, a), 0) >= 5 for s in env.states for a in env.actions if !(s in env.terminal_states));
    @test all(abs(agent.U[s] - U[s]) < 0.1 for s in [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (3, 4)]);
    @test aima.optimistic_value(agent, (3, 3), (0, 1)) == maximum(aima.optimistic_value(agent, (3, 3), a) for a in env.actions);
end

# Edge cases

# a trial that starts in a terminal state ends at once, and every agent learns that the utility of
# that state is its reward
let mdp = MDP2("T", Set(["a"]), Set(["T"]), Dict(), reward=Dict("T"=>0.5)), pi = Dict("T"=>nothing)
    local adp = PassiveADPAgentProgram(pi, mdp);
    local td = PassiveTDAgentProgram(pi, mdp);
    local due = PassiveDUEAgentProgram(pi, mdp);
    local q = QLearningAgentProgram(mdp, 1, 1.0);
    local sarsa = SARSALearningAgentProgram(mdp, 1, 1.0);
    local eadp = ExploratoryADPAgentProgram(mdp);
    for agent in (adp, td, due, q, sarsa, eadp)
        @test execute(agent, ("T", 0.5)) === nothing;
    end
    @test adp.U["T"] == 0.5 && td.U["T"] == 0.5 && eadp.U["T"] == 0.5;
    @test estimate_U(due)["T"] == 0.5;
    @test q.Q[("T", nothing)] == 0.5 && sarsa.Q[("T", nothing)] == 0.5;
end

# a deterministic transition is always taken, whatever the random number
let mdp = MDP2("A", Set(["go"]), Set(["T"]), Dict("A"=>Dict("go"=>[(1.0, "T")])), reward=Dict("A"=>0.0, "T"=>1.0))
    @test all(take_single_action(mdp, "A", "go", rng=MersenneTwister(k)) == "T" for k in 1:20);
    # a single step to the goal: TD with the default step size 1 / (n + 1) moves halfway to the target
    local td = PassiveTDAgentProgram(Dict("A"=>"go", "T"=>nothing), mdp);
    run_single_trial(td, mdp, rng=MersenneTwister(1));
    @test td.U["A"] ≈ 0.0 + 0.5 * (0.0 + 0.9 * 1.0 - 0.0);
end

# direct utility estimation refuses to estimate in the middle of a trial
let due = PassiveDUEAgentProgram(policy, aima.sequential_decision_environment)
    execute(due, ((1, 1), -0.04));
    @test_throws ErrorException estimate_U(due);
end

# the features of tic-tac-toe states and a short TD self-play
let game = TicTacToeGame()
    local state = aima.result(game, aima.result(game, aima.result(game, game.initial, (2, 2)), (1, 1)), (3, 3));
    # X in the centre and in a corner, O in the opposite corner: no pairs yet
    @test tic_tac_toe_features(state) == [5.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    state = aima.result(game, aima.result(game, aima.result(game, game.initial, (2, 2)), (1, 1)), (3, 2));
    # a pair of X, with O to move
    @test tic_tac_toe_features(state)[7] == 1.0;
    local weights = td_self_play(game, tic_tac_toe_features, episodes=20, rng=MersenneTwister(0));
    @test length(weights) == 8;
    @test linear_evaluation_player(weights, tic_tac_toe_features)(game, state) in actions(game, state);
    @test linear_evaluation(game, weights, tic_tac_toe_features, aima.result(game, game.initial, (1, 1))) isa Float64;
end

# a one-step chain from A (reward -0.04) to the terminal T (reward 1), undiscounted: after one trial
# the ADP agents know the utility of A exactly, direct utility estimation finds the reward-to-go,
# and the exploratory agent takes the only action
let mdp = MDP2("A", Set(["go"]), Set(["T"]), Dict("A"=>Dict("go"=>[(1.0, "T")])), reward=Dict("A"=>-0.04, "T"=>1.0), gamma=1.0),
    pi = Dict("A"=>"go", "T"=>nothing)
    local adp = PassiveADPAgentProgram(pi, mdp);
    run_single_trial(adp, mdp, rng=MersenneTwister(1));
    @test adp.U["A"] ≈ 0.96 && adp.U["T"] == 1.0;
    local due = PassiveDUEAgentProgram(pi, mdp);
    run_single_trial(due, mdp, rng=MersenneTwister(1));
    @test estimate_U(due) == Dict("A"=>0.96, "T"=>1.0);
    local eadp = ExploratoryADPAgentProgram(mdp);
    @test execute(eadp, ("A", -0.04)) == "go";
    run_single_trial(eadp, mdp, rng=MersenneTwister(1));
    @test eadp.U["T"] == 1.0;
end

# direct utility estimation with no trial estimates nothing
@test isempty(estimate_U(PassiveDUEAgentProgram(Dict(), MDP2("A", Set(["go"]), Set(["T"]), Dict("A"=>Dict("go"=>[(1.0, "T")]))))));

# without discount (gamma = 0) the utility learned by TD is the reward of the state alone
let mdp = MDP2("A", Set(["go"]), Set(["T"]), Dict("A"=>Dict("go"=>[(1.0, "T")])), reward=Dict("A"=>-0.04, "T"=>1.0)),
    td = PassiveTDAgentProgram(Dict("A"=>"go", "T"=>nothing), mdp)
    td.gamma = 0.0;
    for seed in 1:5
        run_single_trial(td, mdp, rng=MersenneTwister(seed));
    end
    @test td.U["A"] ≈ -0.04 && td.U["T"] == 1.0;
end

# Q-learning and SARSA: while no action has been tried, the exploration function makes every action
# worth R_plus, and the tie goes to the first action in the order of the actions
let mdp = MDP2("A", Set(["left", "right"]), Set(["T"]), Dict("A"=>Dict("left"=>[(1.0, "T")], "right"=>[(1.0, "T")])),
                reward=Dict("A"=>0.0, "T"=>1.0))
    local q = QLearningAgentProgram(mdp, 5, 2.0);
    @test execute(q, ("A", 0.0)) == first(collect(aima.actions(q, "A")));
    local sarsa = SARSALearningAgentProgram(mdp, 5, 2.0);
    @test execute(sarsa, ("A", 0.0)) == first(collect(aima.actions(sarsa.q, "A")));
end

# [Section 17.1] with a discount of 0 (allowed, since 0 <= gamma <= 1) the passive ADP agent learns
# U(s) = R(s): the utility of A is its own reward, not the reward of T that follows it
let mdp = MDP2("A", Set(["go"]), Set(["T"]), Dict("A"=>Dict("go"=>[(1.0, "T")])), reward=Dict("A"=>-0.04, "T"=>1.0), gamma=0.0),
    adp = PassiveADPAgentProgram(Dict("A"=>"go", "T"=>nothing), mdp)
    for seed in 1:3
        run_single_trial(adp, mdp, rng=MersenneTwister(seed));
    end
    @test adp.U["A"] == -0.04 && adp.U["T"] == 1.0;
end
