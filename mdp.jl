
export AbstractMarkovDecisionProcess, MarkovDecisionProcess,
        reward, transition_model, actions,
        GridMarkovDecisionProcess, go_to, show_grid, to_arrows,
        value_iteration, value_iteration_sequence, expected_utility, optimal_policy,
        q_value, update_belief, pomdp_lookahead, MDP2,
        policy_evaluation, policy_iteration,
        POMDP, belief_grid, pomdp_utility, remove_dominated_plans, max_difference,
        pomdp_value_iteration;

abstract type AbstractMarkovDecisionProcess end;

#=

    MarkovDecisionProcess is a MDP implementation of AbstractMarkovDecisionProcess.

    A Markov decision process is a sequential decision problem with fully observable

    and stochastic environment with a transition model and rewards function.

    The discount factor (gamma variable) describes the preference for current rewards

    over future rewards.

=#
struct MarkovDecisionProcess{T} <: AbstractMarkovDecisionProcess
    initial::T
    states::Set{T}
    actions::Set{T}
    terminal_states::Set{T}
    transitions::Dict
    gamma::Float64
    reward::Dict

    function MarkovDecisionProcess{T}(initial::T, actions_list::Set{T}, terminal_states::Set{T}, transitions::Dict, states::Union{Nothing, Set{T}}, gamma::Float64) where T
        if (!(0 <= gamma <= 1))
            error("MarkovDecisionProcess(): The gamma variable of an MDP must be between 0 and 1, the constructor was given ", gamma, "!");
        end
        local new_states::Set{typeof(initial)};
        if (typeof(states) <: Set)
            new_states = states;
        else
            new_states = Set{typeof(initial)}();
        end
        return new(initial, new_states, actions_list, terminal_states, transitions, gamma, Dict());
    end  
end

MarkovDecisionProcess(initial, actions_list::Set, terminal_states::Set, transitions::Dict; states::Union{Nothing, Set}=nothing, gamma::Float64=0.9) = MarkovDecisionProcess{typeof(initial)}(initial, actions_list, terminal_states, transitions, states, gamma);

"""
    reward(mdp::T, state) where {T <: AbstractMarkovDecisionProcess}

Return a reward based on the given 'state'.
"""
function reward(mdp::T, state) where {T <: AbstractMarkovDecisionProcess}
    return mdp.reward[state];
end

"""
    transition_model(mdp::T, state, action) where {T <: AbstractMarkovDecisionProcess}

Return a list of (P(s'|s, a), s') pairs given the state 's' and action 'a'.
"""
function transition_model(mdp::T, state, action) where {T <: AbstractMarkovDecisionProcess}
    if (length(mdp.transitions) == 0)
        error("transition_model(): The transition model for the given 'mdp' could not be found!");
    else
        return mdp.transitions[state][action];
    end
end

"""
    actions(mdp::T, state) where {T <: AbstractMarkovDecisionProcess}

Return the actions that are possible in the given state: the actions of the MDP, or mdp.actions[state]
when they are a Dict from the states to their actions, and 'nothing' alone in a terminal state.
"""
function actions(mdp::T, state) where {T <: AbstractMarkovDecisionProcess}
    if (state in mdp.terminal_states)
        return Set{Nothing}([nothing]);
    elseif (mdp.actions isa AbstractDict)
        return mdp.actions[state];
    else
        return mdp.actions;
    end
end

#=

    GridMarkovDecisionProcess is a two-dimensional environment MDP implementation

    of AbstractMarkovDecisionProcess. Obstacles in the environment are represented

    by a null.

=#
struct GridMarkovDecisionProcess <: AbstractMarkovDecisionProcess
    initial::Tuple{Int64, Int64}
    states::Set{Tuple{Int64, Int64}}
    actions::Set{Tuple{Int64, Int64}}
    terminal_states::Set{Tuple{Int64, Int64}}
    grid::Array{Union{Nothing, Float64}, 2}
    gamma::Float64
    reward::Dict

    function GridMarkovDecisionProcess(initial::Tuple{Int64, Int64}, terminal_states::Set{Tuple{Int64, Int64}}, grid::Array{Union{Nothing, Float64}, 2}; states::Union{Nothing, Set{Tuple{Int64, Int64}}}=nothing, gamma::Float64=0.9)
        if (!(0 <= gamma <= 1))
            error("GridMarkovDecisionProcess(): The gamma variable of an MDP must be between 0 and 1, the constructor was given ", gamma, "!");
        end
        local new_states::Set{Tuple{Int64, Int64}};
        if (typeof(states) <: Set)
            new_states = states;
        else
            new_states = Set{Tuple{Int64, Int64}}();
        end
        local orientations::Set = Set{Tuple{Int64, Int64}}([(1, 0), (0, 1), (-1, 0), (0, -1)]);
        local reward::Dict = Dict();
        for i in 1:getindex(size(grid), 1)
            for j in 1:getindex(size(grid, 2))
                reward[(i, j)] = grid[i, j]
                if (!(grid[i, j] === nothing))
                    push!(new_states, (i, j));
                end
            end
        end
        return new(initial, new_states, orientations, terminal_states, grid, gamma, reward);
    end 
end

"""
    go_to(gmdp::GridMarkovDecisionProcess, state::Tuple{Int64, Int64}, direction::Tuple{Int64, Int64})

Return the next state given the current state and direction.
"""
function go_to(gmdp::GridMarkovDecisionProcess, state::Tuple{Int64, Int64}, direction::Tuple{Int64, Int64})
    local next_state::Tuple{Int64, Int64} = map(+, state, direction);
    if (next_state in gmdp.states)
        return next_state;
    else
        return state;
    end
end

function transition_model(gmdp::GridMarkovDecisionProcess, state::Tuple{Int64, Int64}, action::Nothing)
    return [(0.0, state)];
end

function transition_model(gmdp::GridMarkovDecisionProcess, state::Tuple{Int64, Int64}, action::Tuple{Int64, Int64})
    return [(0.8, go_to(gmdp, state, action)),
            (0.1, go_to(gmdp, state, utils.turn_heading(action, -1))),
            (0.1, go_to(gmdp, state, utils.turn_heading(action, 1)))];
end

function show_grid(gmdp::GridMarkovDecisionProcess, mapping::Dict)
    local grid::Array{Union{Nothing, String}, 2};
    local rows::AbstractVector = [];
    for i in 1:getindex(size(gmdp.grid), 1)
        local row::Array{Union{Nothing, String}, 1} = Array{Union{Nothing, String}, 1}();
        for j in 1:getindex(size(gmdp.grid), 2)
            push!(row, get(mapping, (i, j), nothing));
        end
        push!(rows, reshape(row, (1, length(row))));
    end
    grid = reduce(vcat, rows);
    return grid;
end

# (0, 1) will move the agent rightward.
# (-1, 0) will move the agent upward.
# (0, -1) will move the agent leftward.
# (1, 0) will move the agent downward.
function to_arrows(gmdp::GridMarkovDecisionProcess, policy::Dict)
    local arrow_characters::Dict = Dict([Pair((0, 1), ">"),
                                        Pair((-1, 0), "^"),
                                        Pair((0, -1), "<"),
                                        Pair((1, 0), "v"),
                                        Pair(nothing, ".")]);
    return show_grid(gmdp, Dict(collect(Pair(state, arrow_characters[action])
                                    for (state, action) in policy)));
end

# An example sequential decision problem (Fig. 17.1a) where an agent does not
# terminate until it reaches a terminal state in the 4x3 environment (Fig. 17.1a).
#
# Matrices in Julia start from the upper-left corner and index (1, 1).
sequential_decision_environment = GridMarkovDecisionProcess((1, 1),
                                            Set([(2, 4), (3, 4)]),
                                            [-0.04 -0.04 -0.04 -0.04;
                                            -0.04 nothing -0.04 -1;
                                            -0.04 -0.04 -0.04 +1]);

"""
    value_iteration(mdp::T; epsilon::Float64=0.001) where {T <: AbstractMarkovDecisionProcess}

Return the utilities of the MDP's states as a Dict by applying the value iteration algorithm (Fig. 17.4)
on the given Markov decision process 'mdp' and a arbitarily small positive number 'epsilon'.
"""
function value_iteration(mdp::T; epsilon::Float64=0.001) where {T <: AbstractMarkovDecisionProcess}
    local U_prime::Dict = Dict(collect(Pair(state, 0.0) for state in mdp.states));
    while (true)
        local U::Dict = copy(U_prime);
        local delta::Float64 = 0.0;
        for state in mdp.states
            U_prime[state] = (reward(mdp, state)
                                + (mdp.gamma
                                * max((sum(collect(p * U[state_prime] 
                                                    for (p, state_prime) in transition_model(mdp, state, action)))
                                        for action in actions(mdp, state))...)));
            delta = max(delta, abs(U_prime[state] - U[state]));
        end
        if (delta < ((epsilon * (1 - mdp.gamma))/mdp.gamma))
            return U;
        end
    end
end

function value_iteration(gmdp::GridMarkovDecisionProcess; epsilon::Float64=0.001)
    local U_prime::Dict = Dict(collect(Pair(state, 0.0) for state in gmdp.states));
    while (true)
        local U::Dict = copy(U_prime);
        local delta::Float64 = 0.0;
        for state in gmdp.states
            U_prime[state] = (reward(gmdp, state)
                            + (gmdp.gamma 
                            * max((sum(collect(p * U[state_prime] 
                                                for (p, state_prime) in transition_model(gmdp, state, action)))
                                        for action in actions(gmdp, state))...)));
            delta = max(delta, abs(U_prime[state] - U[state]));
        end
        if (delta < ((epsilon * (1 - gmdp.gamma))/gmdp.gamma))
            return U;
        end
    end
end

"""
    value_iteration_sequence(mdp::T, k::Int64; R=nothing, U0=nothing) where {T <: AbstractMarkovDecisionProcess}

Return the first 'k' steps of value iteration (Fig. 17.6), as the vector [V_0, ..., V_k] of the
utility estimates, each a Dict from the states to numbers. Each step is the Bellman update of the
4th edition, with the reward on the transitions: V_i+1(s) = max_a sum_s' P(s' | s, a) [R(s, a, s')
+ gamma V_i(s')]. 'R' is the function R(s, a, s'); by default it is reward(mdp, s), the reward of
the state that is left, and then the update is the one of value_iteration(), so that V_k tends to
its result. A terminal state, where no action applies, has value reward(mdp, s) with the default
reward and 0 with a given one (the reward of reaching it being on the transitions into it). V_0 is
'U0', or 0 in every state.
"""
function value_iteration_sequence(mdp::T, k::Int64; R::Union{Nothing, Function}=nothing,
                                    U0::Union{Nothing, Dict}=nothing) where {T <: AbstractMarkovDecisionProcess}
    local V::AbstractVector = [(U0 === nothing) ? Dict(collect(Pair(state, 0.0) for state in mdp.states)) : copy(U0)];
    for i in 1:k
        local U::Dict = last(V);
        local U_prime::Dict = Dict();
        for state in mdp.states
            local state_actions::AbstractVector = collect(action for action in actions(mdp, state) if (action !== nothing));
            if (isempty(state_actions))
                U_prime[state] = (R === nothing) ? reward(mdp, state) : 0.0;
            elseif (R === nothing)
                U_prime[state] = reward(mdp, state) + mdp.gamma * maximum(expected_utility(mdp, U, state, action)
                                                                        for action in state_actions);
            else
                U_prime[state] = maximum(sum((p * (R(state, action, state_prime) + mdp.gamma * U[state_prime])
                                            for (p, state_prime) in transition_model(mdp, state, action)), init=0.0)
                                        for action in state_actions);
            end
        end
        push!(V, U_prime);
    end
    return V;
end

"""
    expected_utility(mdp::T, U::Dict, state, action) where {T <: AbstractMarkovDecisionProcess}

Return the expected utility sum_s' P(s' | s, a) U(s') of the action in the state.
"""
function expected_utility(mdp::T, U::Dict, state, action) where {T <: AbstractMarkovDecisionProcess}
    return sum((p * U[state_prime] for (p, state_prime) in transition_model(mdp, state, action)), init=0.0);
end

"""
    optimal_policy(mdp::T, U::Dict) where {T <: AbstractMarkovDecisionProcess}

Return the optimal_policy 'π*(s)' (Equation 17.4) given the Markov decision process 'mdp'
and the utility function 'U'.
""" 
function optimal_policy(mdp::T, U::Dict) where {T <: AbstractMarkovDecisionProcess}
    local pi::Dict = Dict();
    for state in mdp.states
        pi[state] = argmax(collect(actions(mdp, state)), (action -> expected_utility(mdp, U, state, action)));
    end
    return pi;
end

"""
    policy_evaluation(pi::Dict, U::Dict, mdp::T; k::Int64=20) where {T <: AbstractMarkovDecisionProcess}

Return the updated utilities of the MDP's states by applying the modified policy iteration
algorithm on the given Markov decision process 'mdp', utility function 'U', policy 'pi',
and number of Bellman updates to use 'k'.
"""
function policy_evaluation(pi::Dict, U::Dict, mdp::T; k::Int64=20) where {T <: AbstractMarkovDecisionProcess}
    for i in 1:k
        for state in mdp.states
            U[state] = (reward(mdp, state)
                        + (mdp.gamma
                        * sum((p * U[state_prime] for (p, state_prime) in transition_model(mdp, state, pi[state])))));
        end
    end
    return U;
end

function policy_evaluation(pi::Dict, U::Dict, gmdp::GridMarkovDecisionProcess; k::Int64=20)
    for i in 1:k
        for state in gmdp.states
            U[state] = (reward(gmdp, state)
                        + (gmdp.gamma
                        * sum((p * U[state_prime] for (p, state_prime) in transition_model(gmdp, state, pi[state])))));
        end
    end
    return U;
end

"""
    policy_iteration(mdp::T; pi::Union{Nothing, Dict}=nothing, rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractMarkovDecisionProcess}

Return a policy using the policy iteration algorithm (Fig. 17.7) given the Markov decision process 'mdp',
starting from the policy 'pi' (a random one drawn with 'rng' if it is not given). The action of a state
changes only when another action has a strictly higher expected utility, so that ties do not make the
iteration cycle.
"""
function policy_iteration(mdp::T; pi::Union{Nothing, Dict}=nothing, rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractMarkovDecisionProcess}
    local U::Dict = Dict(collect(Pair(state, 0.0) for state in mdp.states));
    pi = (pi === nothing) ? Dict(collect(Pair(state, rand(rng, collect(actions(mdp, state)))) for state in mdp.states)) : copy(pi);
    while (true)
        U = policy_evaluation(pi, U, mdp);
        local unchanged::Bool = true;
        for state in mdp.states
            local action = argmax(collect(actions(mdp, state)), (action -> expected_utility(mdp, U, state, action)));
            local current::Float64 = expected_utility(mdp, U, state, pi[state]);
            if (expected_utility(mdp, U, state, action) > current + 1e-12 * max(1.0, abs(current)))
                pi[state] = action;
                unchanged = false;
            end
        end
        if (unchanged)
            return pi;
        end
    end
end

#=

    POMDP is a partially observable Markov decision process, defined by its states, its

    actions, and for each action a transition matrix T[s, s'] = P(s' | s, a), a sensor matrix

    E[s', o] = P(o | s') of the percepts after the action, and a reward vector R[s]; the

    matrices are given in the order of 'actions', as in aima-python. The discount factor

    'gamma' must be in [0, 1].

=#
struct POMDP <: AbstractMarkovDecisionProcess
    actions::AbstractVector
    states::AbstractVector
    transitions::Array{Array{Float64, 2}, 1}
    evidences::Array{Array{Float64, 2}, 1}
    rewards::Array{Array{Float64, 1}, 1}
    gamma::Float64

    function POMDP(actions::AbstractVector, transitions::AbstractVector, evidences::AbstractVector, rewards::AbstractVector, states::AbstractVector; gamma::Float64=0.95)
        if (!(0 <= gamma <= 1))
            error("POMDP(): The gamma variable of a POMDP must be between 0 and 1, the constructor was given ", gamma, "!");
        end
        local to_matrix::Function = (m -> (typeof(m) <: AbstractMatrix) ? Array{Float64, 2}(m) : Array{Float64, 2}(permutedims(hcat(m...))));
        return new(collect(actions), collect(states), map(to_matrix, transitions), map(to_matrix, evidences),
                    collect(Array{Float64, 1}(r) for r in rewards), gamma);
    end
end

"""
    belief_grid(n::Int64, resolution::Int64)

Return the belief states over 'n' states whose probabilities are multiples of 1/resolution.
"""
function belief_grid(n::Int64, resolution::Int64)
    # the ways of splitting 'total' units among 'm' states
    local compositions::Function = (function(m::Int64, total::Int64)
                                        if (m == 1)
                                            return [[total]];
                                        end
                                        return [vcat([k], rest) for k in 0:total for rest in compositions(m - 1, total - k)];
                                    end);
    return [counts ./ resolution for counts in compositions(n, resolution)];
end

"""
    pomdp_utility(U::Dict, belief::AbstractVector)

Return the utility of 'belief' for the plans in 'U', i.e., the maximum of alpha_p . belief.
"""
function pomdp_utility(U::Dict, belief::AbstractVector)
    return maximum(sum(alpha .* belief) for plans in values(U) for alpha in plans);
end

"""
    remove_dominated_plans(pomdp::POMDP, U::Dict; resolution::Int64=100)

Return the plans of 'U' that are the best plan of at least one belief state of the grid of
belief_grid(), which approximates the linear programs of the exact method.
"""
function remove_dominated_plans(pomdp::POMDP, U::Dict; resolution::Int64=100)
    local plans::AbstractVector = [(action, alpha) for action in pomdp.actions if haskey(U, action) for alpha in U[action]];
    local keep::Set{Int64} = Set{Int64}();
    for belief in belief_grid(length(pomdp.states), resolution)
        push!(keep, argmax(collect(sum(alpha .* belief) for (action, alpha) in plans)));
    end
    local result::Dict = Dict();
    for i in sort(collect(keep))
        push!(get!(result, plans[i][1], Array{Array{Float64, 1}, 1}()), plans[i][2]);
    end
    return result;
end

"""
    max_difference(pomdp::POMDP, U::Dict, U_prime::Dict; resolution::Int64=100)

Return the maximum difference between the utilities that 'U' and 'U_prime' give to the
belief states of the grid of belief_grid().
"""
function max_difference(pomdp::POMDP, U::Dict, U_prime::Dict; resolution::Int64=100)
    return maximum(abs(pomdp_utility(U, b) - pomdp_utility(U_prime, b)) for b in belief_grid(length(pomdp.states), resolution));
end

"""
    pomdp_value_iteration(pomdp::POMDP; epsilon::Float64=0.1, resolution::Int64=100)

Solve the given POMDP by value iteration (Fig. 17.16) and return the utility function as a
dictionary from each action to the utility vectors alpha_p of the undominated conditional
plans that start with it; the utility of a belief state b is the maximum of alpha_p . b
(see pomdp_utility()). A plan made of the action a and of the plan p_o for each percept o
has the utility vector

    alpha_p(s) = R_a(s) + gamma * sum_s' P(s' | s, a) * sum_o P(o | s') * alpha_{p_o}(s'),

and the iteration stops when the utilities of two successive sets of plans differ by at
most epsilon * (1 - gamma) / gamma. REMOVE-DOMINATED-PLANS and MAX-DIFFERENCE, which the
book implements as linear programs, are computed on the belief states whose probabilities
are multiples of 1/resolution. The rewards depend on the action, so the iteration starts
from the empty plan with utility 0, and it returns the last set of plans it computed.
"""
function pomdp_value_iteration(pomdp::POMDP; epsilon::Float64=0.1, resolution::Int64=100)
    local U_prime::Dict = Dict(nothing=>[zeros(length(pomdp.states))]);
    while (true)
        local U::Dict = U_prime;
        local alphas::AbstractVector = collect(alpha for plans in values(U) for alpha in plans);
        local new_plans::Dict = Dict();
        for (i, action) in enumerate(pomdp.actions)
            local T::Array{Float64, 2} = pomdp.transitions[i];
            local E::Array{Float64, 2} = pomdp.evidences[i];
            local R::Array{Float64, 1} = pomdp.rewards[i];
            new_plans[action] = Array{Array{Float64, 1}, 1}();
            # one plan of U for each percept
            for choice in Iterators.product((alphas for o in 1:size(E, 2))...)
                local future::Array{Float64, 1} = sum(E[:, o] .* choice[o] for o in 1:size(E, 2));
                push!(new_plans[action], R .+ (pomdp.gamma .* (T * future)));
            end
        end
        U_prime = remove_dominated_plans(pomdp, new_plans, resolution=resolution);
        if (max_difference(pomdp, U, U_prime, resolution=resolution) <= (epsilon * (1 - pomdp.gamma) / pomdp.gamma))
            return U_prime;
        end
    end
end

"""
    q_value(mdp::AbstractMarkovDecisionProcess, state, action, U::Dict)

Return the Q-value of the action in the state given the utilities U, the expected sum of the
reward of the state and of the discounted utility of the next state (Equation 16.8); without an
action it is the reward of the state.
"""
function q_value(mdp::AbstractMarkovDecisionProcess, state, action, U::Dict)
    if (action === nothing)
        return reward(mdp, state);
    end
    return sum((p * (reward(mdp, state) + mdp.gamma * U[s_prime]) for (p, s_prime) in transition_model(mdp, state, action)), init=0.0);
end

"""
    update_belief(pomdp::POMDP, belief::AbstractVector, action, observation::Int64)

Return the belief state after the action and the observation (the index of the evidence) by the
filtering of the POMDP (Equation 16.17), b'(s') = alpha P(o | s') sum_s P(s' | s, a) b(s).
"""
function update_belief(pomdp::POMDP, belief::AbstractVector, action, observation::Int64)
    local i = findfirst(isequal(action), pomdp.actions);
    local predicted = transpose(pomdp.transitions[i]) * collect(Float64, belief);
    local updated = pomdp.evidences[i][:, observation] .* predicted;
    local total = sum(updated);
    return (total > 0) ? updated ./ total : predicted;
end

"""
    pomdp_lookahead(pomdp::POMDP, belief::AbstractVector, depth::Int64)

Return the best action in the belief state by the look-ahead search of 'depth' steps in the dynamic
decision network of the POMDP (section 16.5.2): the decision nodes range over the actions, the chance
nodes over the observations, and the belief is updated by update_belief() along each branch.
"""
function pomdp_lookahead(pomdp::POMDP, belief::AbstractVector, depth::Int64)
    local utility, q;
    utility = (b, d) -> (d <= 0) ? 0.0 : maximum(q(b, a, d) for a in pomdp.actions);
    q = function(b, action, d)
        local i = findfirst(isequal(action), pomdp.actions);
        local r = sum(b .* pomdp.rewards[i]);
        local predicted = transpose(pomdp.transitions[i]) * collect(Float64, b);
        local future = 0.0;
        for o in 1:size(pomdp.evidences[i], 2)
            local p_o = sum(predicted .* pomdp.evidences[i][:, o]);
            if (p_o > 0)
                future = future + p_o * utility(update_belief(pomdp, b, action, o), d - 1);
            end
        end
        return r + pomdp.gamma * future;
    end
    return pomdp.actions[argmax([q(belief, a, depth) for a in pomdp.actions])];
end

#=

    MDP2 is a MarkovDecisionProcess that handles the terminal states better: the action 'nothing'

    of a terminal state stays in place with probability 0, so that the utility of a terminal

    state is its reward. The states are taken from the transitions when they are not given.

    The actions are a Set, or a Dict from each state to its own actions.

=#
struct MDP2{T} <: AbstractMarkovDecisionProcess
    initial::T
    states::Set{T}
    actions::Union{Set, AbstractDict}
    terminal_states::Set{T}
    transitions::Dict
    gamma::Float64
    reward::Dict

    function MDP2(initial::T, actions_list::Union{Set, AbstractDict}, terminal_states::Set, transitions::Dict;
                reward::Union{Nothing, Dict}=nothing, states::Union{Nothing, Set}=nothing, gamma::Float64=0.9) where T
        if (!(0 <= gamma <= 1))
            error("MDP2(): The gamma variable of an MDP must be between 0 and 1, the constructor was given ", gamma, "!");
        end
        local all_states = (states === nothing) ?
            union(Set{T}(keys(transitions)), Set{T}(s for effects in values(transitions) for outcomes in values(effects) for (_, s) in outcomes)) :
            Set{T}(states);
        union!(all_states, terminal_states);
        local rewards = (reward === nothing) ? Dict(s=>0.0 for s in all_states) : reward;
        return new{T}(initial, all_states, actions_list, Set{T}(terminal_states), transitions, gamma, rewards);
    end
end

function transition_model(mdp::MDP2, state, action)
    return (action === nothing) ? [(0.0, state)] : mdp.transitions[state][action];
end
