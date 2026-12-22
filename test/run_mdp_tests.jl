using Test;

using Random;

using aima;

#The following mdp tests are from the aima-python doctests

tm = Dict([Pair("A", Dict([Pair("a1", (0.3, "B")), Pair("a2", (0.7, "C"))])),
            Pair("B", Dict([Pair("a1", (0.5, "B")), Pair("a2", (0.5, "A"))])),
            Pair("C", Dict([Pair("a1", (0.9, "A")), Pair("a2", (0.1, "B"))]))]);

mdp = MarkovDecisionProcess("A", Set(["a1", "a2"]), Set(["C"]), tm, states=Set(["A","B","C"]));

@test (transition_model(mdp, "A", "a1") == (0.3, "B"));

@test (transition_model(mdp, "B", "a2") == (0.5, "A"));

@test (transition_model(mdp, "C", "a1") == (0.9, "A"));

let U = value_iteration(aima.sequential_decision_environment, epsilon=0.01),
    expected = Dict((2, 3)=>0.486437, (2, 1)=>0.398102, (3, 1)=>0.509285, (1, 4)=>0.129589, (3, 3)=>0.795361, (1, 3)=>0.344613,
                    (3, 2)=>0.649581, (2, 4)=>-1.0, (1, 1)=>0.295435, (1, 2)=>0.253487, (3, 4)=>1.0)
    @test (Set(keys(U)) == Set(keys(expected)) && all(isapprox(U[s], expected[s], atol=1e-6) for s in keys(expected)));
end

pi = optimal_policy(aima.sequential_decision_environment, value_iteration(aima.sequential_decision_environment, epsilon=0.01));

@test (pi == Dict((2, 3)=>(1, 0), (2, 1)=>(1, 0), (3, 1)=>(0, 1), (1, 4)=>(0, -1), (3, 3)=>(0, 1), (1, 3)=>(1, 0), (3, 2)=>(0, 1), (2, 4)=>nothing, (1, 1)=>(1, 0), (1, 2)=>(0, 1), (3, 4)=>nothing));

@test isequal(to_arrows(aima.sequential_decision_environment, pi), Union{Nothing, String}["v" ">" "v" "<"; "v" nothing "v" "."; ">" ">" ">" "."]);

@test (policy_iteration(aima.sequential_decision_environment) == 
        Dict([Pair((2,3),(1,0)),
            Pair((2,1),(1,0)),
            Pair((3,1),(0,1)),
            Pair((1,4),(0,-1)),
            Pair((3,3),(0,1)),
            Pair((1,3),(1,0)),
            Pair((3,2),(0,1)),
            Pair((2,4),nothing),
            Pair((1,1),(1,0)),
            Pair((1,2),(0,1)),
            Pair((3,4),nothing)]));


# [Figure 17.16] POMDP value iteration on the two-state problem of the aima-python tests: action 2
# keeps the state and senses it, actions 0 and 1 pay off in state 0 and state 1
let pomdp = POMDP(["0", "1", "2"],
                    [[[0.65, 0.35], [0.65, 0.35]], [[0.65, 0.35], [0.65, 0.35]], [[1.0, 0.0], [0.0, 1.0]]],
                    [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.8, 0.2], [0.3, 0.7]]],
                    [[5, -10], [-20, 5], [-1, -1]], ["0", "1"], gamma=0.95),
    epsilon = 0.1
    local U = pomdp_value_iteration(pomdp, epsilon=epsilon);
    @test issubset(keys(U), Set(["0", "1", "2"])) && all(length(alpha) == 2 for plans in values(U) for alpha in plans);
    # the utility is (almost) a fixed point of the Bellman update on belief states
    local bellman = (function(b)
                        return maximum((function(i)
                                            local T, E, R = pomdp.transitions[i], pomdp.evidences[i], pomdp.rewards[i];
                                            local predicted = transpose(T) * b;
                                            local value = sum(R .* b);
                                            for o in 1:size(E, 2)
                                                local p_o = sum(predicted .* E[:, o]);
                                                if (p_o > 0)
                                                    value = value + pomdp.gamma * p_o * pomdp_utility(U, (predicted .* E[:, o]) ./ p_o);
                                                end
                                            end
                                            return value;
                                        end)(i) for i in 1:length(pomdp.actions));
                    end);
    @test all(abs(pomdp_utility(U, b) - bellman(b)) <= epsilon for b in [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0], [0.3, 0.7], [0.77, 0.23]]);
    # knowing the state is worth more than not knowing it
    @test pomdp_utility(U, [1.0, 0.0]) > pomdp_utility(U, [0.5, 0.5]) && pomdp_utility(U, [0.0, 1.0]) > pomdp_utility(U, [0.5, 0.5]);
end

# with a perfect sensor, the utilities of the corners of the belief simplex are those of the MDP:
# staying in state 2 earns 1 per step, U(2) = 1 / (1 - 0.9) = 10, and U(1) = 0.9 * U(2) = 9
let pomdp = POMDP(["stay", "switch"], [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]],
                    [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]], [[0.0, 1.0], [0.0, 1.0]], ["1", "2"], gamma=0.9),
    epsilon = 0.01
    local U = pomdp_value_iteration(pomdp, epsilon=epsilon);
    @test isapprox(pomdp_utility(U, [0.0, 1.0]), 10.0, atol=epsilon);
    @test isapprox(pomdp_utility(U, [1.0, 0.0]), 9.0, atol=epsilon);
    # from the uniform belief: stay once (reward 0.5), then the state is known
    @test isapprox(pomdp_utility(U, [0.5, 0.5]), 0.5 + 0.9 * (0.5 * 10.0 + 0.5 * 9.0), atol=epsilon);
end

@test length(belief_grid(3, 10)) == 66 && all(isapprox(sum(b), 1.0) for b in belief_grid(3, 10));

# The following tests are ported from the aima-python tests of mdp.py

let pomdp = POMDP(["0", "1", "2"],
                    [[[0.65, 0.35], [0.65, 0.35]], [[0.65, 0.35], [0.65, 0.35]], [[1.0, 0.0], [0.0, 1.0]]],
                    [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.8, 0.2], [0.3, 0.7]]],
                    [[5, -10], [-20, 5], [-1, -1]], ["0", "1"], gamma=0.95)
    # the sensing action 2 with the first observation moves the belief towards state 0
    @test update_belief(pomdp, [0.5, 0.5], "2", 1) ≈ [0.8 / 1.1, 0.3 / 1.1];
    @test pomdp_lookahead(pomdp, [0.9, 0.1], 1) == "0";
    @test pomdp_lookahead(pomdp, [0.1, 0.9], 1) == "1";
    # when the state is unknown, the look-ahead senses first
    @test pomdp_lookahead(pomdp, [0.5, 0.5], 2) == "2";
end

let mdp = aima.sequential_decision_environment
    local U = value_iteration(mdp, epsilon=0.001);
    @test q_value(mdp, (1, 1), nothing, U) == reward(mdp, (1, 1));
    @test isapprox(maximum(q_value(mdp, (1, 1), a, U) for a in actions(mdp, (1, 1))), U[(1, 1)], atol=0.01);
end

# MDP2: the utility of a terminal state is its reward
let mdp = MDP2("A", Set(["go", "stay"]), Set(["T"]),
                Dict("A"=>Dict("go"=>[(0.8, "T"), (0.2, "A")], "stay"=>[(1.0, "A")])),
                reward=Dict("A"=>-0.1, "T"=>1.0), gamma=0.9)
    @test mdp.states == Set(["A", "T"]);
    @test transition_model(mdp, "T", nothing) == [(0.0, "T")];
    local U = value_iteration(mdp, epsilon=1e-6);
    @test U["T"] == 1.0;
    @test isapprox(U["A"], 0.62 / 0.82, atol=1e-4);
end

# MDP2: the actions given as a Dict are those of each state
let mdp = MDP2("a", Dict("a"=>["stay", "go"], "b"=>["stay"]), Set{String}(),
                Dict("a"=>Dict("stay"=>[(1.0, "a")], "go"=>[(1.0, "b")]), "b"=>Dict("stay"=>[(1.0, "b")])),
                reward=Dict("a"=>0.0, "b"=>1.0))
    @test actions(mdp, "a") == ["stay", "go"] && actions(mdp, "b") == ["stay"];
    @test optimal_policy(mdp, value_iteration(mdp, epsilon=0.001))["a"] == "go";
end

# [Figure 17.1] the sequential decision environment: 11 states of a 4x3 grid with an obstacle,
# where the intended move succeeds with probability 0.8 and goes at right angles with probability 0.1 each
let env = aima.sequential_decision_environment
    @test env isa GridMarkovDecisionProcess && length(env.states) == 11 && !((2, 2) in env.states);
    @test env.terminal_states == Set([(2, 4), (3, 4)]) && env.reward[(3, 4)] == 1 && env.reward[(1, 1)] == -0.04;
    # moving towards the obstacle leaves the agent where it is
    @test transition_model(env, (2, 1), (0, 1)) == [(0.8, (2, 1)), (0.1, (3, 1)), (0.1, (1, 1))];
    @test all(sum(p for (p, s) in transition_model(env, state, action)) ≈ 1 for state in env.states for action in env.actions);
end

# [Section 17.2.2] policy evaluation of the optimal policy converges to the utilities of value iteration
let env = aima.sequential_decision_environment
    local U = value_iteration(env, epsilon=0.0001);
    local pi = optimal_policy(env, U);
    local U_pi = policy_evaluation(pi, Dict(s=>0.0 for s in env.states), env, k=100);
    @test all(isapprox(U_pi[s], U[s], atol=0.001) for s in env.states);
    # the utility of a terminal state is its reward
    local U_1 = policy_evaluation(pi, Dict(s=>0.0 for s in env.states), env, k=1);
    @test U_1[(3, 4)] == 1 && U_1[(2, 4)] == -1;
end

# Edge cases

# [Section 17.1] a discount outside [0, 1] is rejected, and a discount of 0 is accepted
@test_throws ErrorException MDP2("A", Set(["a"]), Set(["A"]), Dict(), gamma=-0.1);
@test_throws ErrorException MDP2("A", Set(["a"]), Set(["A"]), Dict(), gamma=1.5);
@test_throws ErrorException GridMarkovDecisionProcess((1, 1), Set([(1, 1)]), Array{Union{Nothing, Float64}, 2}([1.0;;]), gamma=-0.1);
@test MDP2("A", Set(["a"]), Set(["A"]), Dict(), gamma=0.0).gamma == 0.0;
@test GridMarkovDecisionProcess((1, 1), Set([(1, 1)]), Array{Union{Nothing, Float64}, 2}([1.0;;]), gamma=0.0).gamma == 0.0;

# an MDP whose only state is terminal: its utility is its reward, and its policy is to do nothing
let mdp = MDP2("T", Set(["a"]), Set(["T"]), Dict(), reward=Dict("T"=>2.0))
    @test value_iteration(mdp) == Dict("T"=>2.0);
    @test optimal_policy(mdp, value_iteration(mdp)) == Dict("T"=>nothing);
    @test policy_iteration(mdp) == Dict("T"=>nothing);
end

# a 1x1 grid: every move bumps into a wall and leaves the agent where it is
let env = GridMarkovDecisionProcess((1, 1), Set{Tuple{Int64, Int64}}(), Array{Union{Nothing, Float64}, 2}([-1.0;;]), gamma=0.5)
    @test all(go_to(env, (1, 1), a) == (1, 1) for a in env.actions);
    @test all(transition_model(env, (1, 1), a) == [(0.8, (1, 1)), (0.1, (1, 1)), (0.1, (1, 1))] for a in env.actions);
    # U = -1 / (1 - 0.5)
    @test isapprox(value_iteration(env, epsilon=1e-9)[(1, 1)], -2.0, atol=1e-8);
end

# two actions with the same effect: policy iteration stops on the policy it starts from instead of cycling
let mdp = MDP2("A", Set(["a", "b"]), Set(["T"]), Dict("A"=>Dict("a"=>[(1.0, "T")], "b"=>[(1.0, "T")])),
                reward=Dict("A"=>-1.0, "T"=>1.0), gamma=0.9)
    @test policy_iteration(mdp, pi=Dict("A"=>"b", "T"=>nothing)) == Dict("A"=>"b", "T"=>nothing);
    @test policy_iteration(mdp, pi=Dict("A"=>"a", "T"=>nothing)) == Dict("A"=>"a", "T"=>nothing);
    @test policy_iteration(mdp, rng=MersenneTwister(1))["A"] in ("a", "b");
end

# policy evaluation with no Bellman update leaves the utilities as they are
let env = aima.sequential_decision_environment, U = Dict(s=>0.5 for s in aima.sequential_decision_environment.states)
    @test policy_evaluation(Dict(s=>nothing for s in env.states), copy(U), env, k=0) == U;
end

# a POMDP with one state and one action: the utility is R / (1 - gamma)
let pomdp = POMDP(["a"], [[[1.0]]], [[[1.0]]], [[1.0]], ["s"], gamma=0.5), epsilon = 0.01
    @test isapprox(pomdp_utility(pomdp_value_iteration(pomdp, epsilon=epsilon), [1.0]), 2.0, atol=epsilon);
    @test update_belief(pomdp, [1.0], "a", 1) == [1.0];
end
@test_throws ErrorException POMDP(["a"], [[[1.0]]], [[[1.0]]], [[1.0]], ["s"], gamma=-0.1);
@test_throws ErrorException POMDP(["a"], [[[1.0]]], [[[1.0]]], [[1.0]], ["s"], gamma=1.5);
@test POMDP(["a"], [[[1.0]]], [[[1.0]]], [[1.0]], ["s"], gamma=0.0).gamma == 0.0;

let pomdp = POMDP(["0", "1", "2"],
                    [[[0.65, 0.35], [0.65, 0.35]], [[0.65, 0.35], [0.65, 0.35]], [[1.0, 0.0], [0.0, 1.0]]],
                    [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[1.0, 0.0], [0.0, 1.0]]],
                    [[5, -10], [-20, 5], [-1, -1]], ["0", "1"], gamma=0.95)
    # an observation of probability zero leaves the predicted belief
    @test update_belief(pomdp, [1.0, 0.0], "2", 2) == [1.0, 0.0];
    # a certain belief stays certain after a perfect observation
    @test update_belief(pomdp, [0.0, 1.0], "2", 2) == [0.0, 1.0];
    # a look-ahead of depth 0 takes the action of best immediate reward, as depth 1 does
    @test pomdp_lookahead(pomdp, [0.9, 0.1], 0) == pomdp_lookahead(pomdp, [0.9, 0.1], 1) == "0";
    @test pomdp_lookahead(pomdp, [0.5, 0.5], 0) == "2";
end

# a square of reward 0 is a state like the others (only nothing marks an obstacle), and where every
# reward is 0 every utility is 0
let env = GridMarkovDecisionProcess((1, 1), Set([(1, 2)]), Array{Union{Nothing, Float64}, 2}([0.0 1.0]), gamma=0.9)
    @test (1, 1) in env.states && (1, 2) in env.states;
    @test value_iteration(env, epsilon=1e-9)[(1, 1)] > 0;
end
let mdp = MDP2("A", Set(["go"]), Set(["T"]), Dict("A"=>Dict("go"=>[(1.0, "B")]), "B"=>Dict("go"=>[(1.0, "T")])))
    @test all(v == 0 for v in values(value_iteration(mdp)));
end

# [Figure 17.6] a chain of transitions of probability 1: the utilities are the discounted rewards
# along the chain, and an outcome of probability 0 adds nothing
let mdp = MDP2("A", Set(["go"]), Set(["T"]), Dict("A"=>Dict("go"=>[(1.0, "B"), (0.0, "A")]), "B"=>Dict("go"=>[(1.0, "T")])),
                reward=Dict("A"=>-1.0, "B"=>-1.0, "T"=>10.0), gamma=0.5)
    local U = value_iteration(mdp, epsilon=1e-9);
    @test U["T"] ≈ 10.0 && U["B"] ≈ -1.0 + 0.5 * 10.0 && U["A"] ≈ -1.0 + 0.5 * (-1.0 + 0.5 * 10.0);
    @test optimal_policy(mdp, U) == Dict("A"=>"go", "B"=>"go", "T"=>nothing);
    # policy evaluation gives the terminal state its reward
    @test policy_evaluation(Dict("A"=>"go", "B"=>"go", "T"=>nothing), Dict("A"=>0.0, "B"=>0.0, "T"=>0.0), mdp)["T"] == 10.0;
end

# an MDP without states: value iteration and policy evaluation give no utilities
let mdp = MDP2("A", Set(["go"]), Set{String}(), Dict())
    @test isempty(mdp.states) && isempty(value_iteration(mdp));
    @test isempty(policy_evaluation(Dict(), Dict(), mdp));
end

# a dynamic decision network with a single action takes it at every depth
let pomdp = POMDP(["stay"], [[[0.9 0.1; 0.2 0.8]]], [[[0.7 0.3; 0.4 0.6]]], [[1.0, -1.0]], ["s", "t"], gamma=0.9)
    @test all(pomdp_lookahead(pomdp, [0.5, 0.5], d) == "stay" for d in 0:3);
end

# VALUE-ITERATION as the sequence V_0, ..., V_k: V_1 is the reward of each state, and
# V_2(3, 3) = -0.04 + 0.9 (0.8 * 1 - 0.1 * 0.04 - 0.1 * 0.04)
let mdp = aima.sequential_decision_environment
    local V = value_iteration_sequence(mdp, 3);
    @test length(V) == 4 && V[1] == Dict(s=>0.0 for s in mdp.states);
    @test V[2] == Dict(s=>reward(mdp, s) for s in mdp.states);
    @test V[3][(3, 3)] ≈ -0.04 + 0.9 * (0.8 - 0.008);
    # with the default reward the sequence tends to the result of value_iteration
    local U = value_iteration(mdp, epsilon=1e-9);
    local V_300 = last(value_iteration_sequence(mdp, 300));
    @test all(isapprox(V_300[s], U[s], atol=1e-6) for s in mdp.states);
end

# [Fig. 17.3] the utilities of the 4x3 world for gamma = 1, with the rewards on the transitions:
# -0.04 for each step and +1 or -1 for the one into a terminal state
let world = GridMarkovDecisionProcess((1, 1), Set([(2, 4), (3, 4)]),
                                        Array{Union{Nothing, Float64}, 2}([-0.04 -0.04 -0.04 -0.04;
                                                                            -0.04 nothing -0.04 -1;
                                                                            -0.04 -0.04 -0.04 +1]), gamma=1.0)
    local R = (s, a, s_prime) -> reward(world, s) + ((s_prime in world.terminal_states) ? reward(world, s_prime) : 0.0);
    local U = last(value_iteration_sequence(world, 200, R=R));
    @test U[(3, 4)] == U[(2, 4)] == 0;
    @test Dict(s=>round(u, digits=3) for (s, u) in U if !(s in world.terminal_states)) ==
            Dict((3, 1)=>0.812, (3, 2)=>0.868, (3, 3)=>0.918,
                (2, 1)=>0.762, (2, 3)=>0.660,
                (1, 1)=>0.705, (1, 2)=>0.655, (1, 3)=>0.611, (1, 4)=>0.388);
end
