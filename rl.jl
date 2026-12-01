
export PassiveADPAgentMDP, PassiveADPAgentProgram,
        PassiveTDAgentProgram, QLearningAgentProgram,
        PassiveDUEAgentProgram, estimate_U, SARSALearningAgentProgram, ExploratoryADPAgentProgram,
        take_single_action, run_single_trial,
        tic_tac_toe_features, linear_evaluation, linear_evaluation_player, td_self_play;

#=

	PassiveADPAgentMDP is a MDP implementation of AbstractMarkovDecisionProcess

    that consists of a MarkovDecisionProcess 'mdp'.

=#
struct PassiveADPAgentMDP{T} <: AbstractMarkovDecisionProcess
	mdp::MarkovDecisionProcess{T}


    function PassiveADPAgentMDP{T}(initial::T, actions_list::Set{T}, terminal_states::Set{T}, gamma::Float64) where T
		return new(MarkovDecisionProcess(initial, actions_list, terminal_states, Dict(), gamma=gamma));
	end
end

PassiveADPAgentMDP(initial, actions_list::Set, terminal_states::Set, gamma::Float64) = PassiveADPAgentMDP{typeof(initial)}(initial, actions_list, terminal_states, gamma);

"""
    reward(mdp::PassiveADPAgentMDP, state)

Return a reward based on the given 'state'.
"""
function reward(mdp::PassiveADPAgentMDP, state)
    return mdp.mdp.reward[state];
end

"""
    transition_model(mdp::PassiveADPAgentMDP, state, action)

Return a list of (P(s'|s, a), s') pairs given the state 's' and action 'a'.
"""
function transition_model(mdp::PassiveADPAgentMDP, state, action)
    return collect((v, k) for (k, v) in get!(mdp.mdp.transitions, (state, action), Dict()));
end

"""
    actions(mdp::PassiveADPAgentMDP, state)

Return a set of actions that are possible in the given state.
"""
function actions(mdp::PassiveADPAgentMDP, state)
    if (state in mdp.mdp.terminal_states)
        return Set{Nothing}([nothing]);
    else
        return mdp.mdp.actions;
    end
end

"""
    policy_evaluation(pi::Dict, U::Dict, mdp::PassiveADPAgentMDP; k::Int64=20)

Return the updated utilities of the MDP's states by applying the modified policy iteration
algorithm on the given Markov decision process 'mdp', utility function 'U', policy 'pi',
and number of Bellman updates to use 'k'.
"""
function policy_evaluation(pi::Dict, U::Dict, mdp::PassiveADPAgentMDP; k::Int64=20)
    for i in 1:k
        for state in mdp.mdp.states
            if (length(transition_model(mdp, state, pi[state])) != 0)
                U[state] = (reward(mdp, state)
                            + (mdp.mdp.gamma
                            * sum((p * U[state_prime] for (p, state_prime) in transition_model(mdp, state, pi[state])))));
            else
                U[state] = (reward(mdp, state) + (mdp.mdp.gamma * 0));
            end
        end
    end
    return U;
end

#=

    PassiveADPAgentProgram is a passive reinforcement learning agent based on

    adaptive dynamic programming (Fig. 21.2).

=#
mutable struct PassiveADPAgentProgram <: AgentProgram
    state   # can be any DataType, but check for Nothing DataType later
    action  # can be any DataType, but check for Nothing DataType later
    U::Dict
    pi::Dict
    mdp::PassiveADPAgentMDP
    N_sa::Dict
    N_s_prime_sa::Dict

    function PassiveADPAgentProgram(pi::Dict, mdp::T) where {T <: AbstractMarkovDecisionProcess}
        return new(nothing,
                    nothing,
                    Dict(),
                    pi,
                    PassiveADPAgentMDP(mdp.initial, mdp.actions, mdp.terminal_states, mdp.gamma),
                    Dict(),
                    Dict());
    end
end

function execute(padpap::PassiveADPAgentProgram, percept::Tuple{Any, Any})
    local r_prime::Float64;
    s_prime, r_prime = percept;

    push!(padpap.mdp.mdp.states, s_prime);
    if (!haskey(padpap.mdp.mdp.reward, s_prime))
        padpap.U[s_prime] = r_prime;
        padpap.mdp.mdp.reward[s_prime] = r_prime;
    end
    if (!(padpap.state === nothing))
        padpap.N_sa[(padpap.state, padpap.action)] = get!(padpap.N_sa, (padpap.state, padpap.action), 0) + 1;
        padpap.N_s_prime_sa[(s_prime, padpap.state, padpap.action)] = get!(padpap.N_s_prime_sa, (s_prime, padpap.state, padpap.action), 0) + 1;
        for t in collect(result_state
                        for ((result_state, state, action), occurrences) in padpap.N_s_prime_sa
                        if (((state, action) == (padpap.state, padpap.action)) && (occurrences != 0)))
            get!(padpap.mdp.mdp.transitions, (padpap.state, padpap.action), Dict())[t] = padpap.N_s_prime_sa[(t, padpap.state, padpap.action)] / padpap.N_sa[(padpap.state, padpap.action)];
        end
    end
    local U::Dict = policy_evaluation(padpap.pi, padpap.U, padpap.mdp);
    if (s_prime in padpap.mdp.mdp.terminal_states)
        padpap.state = nothing;
        padpap.action = nothing;
    else
        padpap.state = s_prime;
        padpap.action = padpap.pi[s_prime];
    end
    return padpap.action;
end

function update_state(padpap::PassiveADPAgentProgram, percept::Tuple{Any, Any})
    return percept;
end

#=

    PassiveTDAgentProgram is a passive reinforcement learning agent that learns

    utility estimates by using temporal differences (Fig. 21.4).

=#
mutable struct PassiveTDAgentProgram <: AgentProgram
    state   # can be any DataType, but check for Nothing DataType later
    action  # can be any DataType, but check for Nothing DataType later
    reward  # can be any DataType, but check for Nothing DataType later
    gamma::Float64
    U::Dict
    pi::Dict
    N_s::Dict
    terminal_states::Set
    alpha::Function

    function PassiveTDAgentProgram(pi::Dict, mdp::T; alpha::Union{Nothing, Function}=nothing) where {T <: AbstractMarkovDecisionProcess}
        local gamma::Float64;
        local terminal_states::Set;
        local new_alpha::Function;
        if (typeof(mdp) <: PassiveADPAgentMDP)
            gamma = mdp.mdp.gamma;
            terminal_states = mdp.mdp.terminal_states;
        else
            gamma = mdp.gamma;
            terminal_states = mdp.terminal_states;
        end
        if (typeof(alpha) <: Nothing)
            new_alpha = (function(n::Number)
                            return (1/(n + 1));
                        end);
        else
            new_alpha = alpha;
        end
        return new(nothing,
                    nothing,
                    nothing,
                    gamma,
                    Dict(),
                    pi,
                    Dict(),
                    terminal_states,
                    new_alpha);
    end
end

function execute(ptdap::PassiveTDAgentProgram, percept::Tuple{Any, Any})
    local r_prime::Float64;
    s_prime, r_prime = update_state(ptdap, percept);
    if (!haskey(ptdap.N_s, s_prime))
        ptdap.U[s_prime] = r_prime;
    end
    if (!(ptdap.state === nothing))
        ptdap.N_s[ptdap.state] = get!(ptdap.N_s, ptdap.state, 0) + 1;
        ptdap.U[ptdap.state] = (get!(ptdap.U, ptdap.state, 0.0)
                                    + ptdap.alpha(get!(ptdap.N_s, ptdap.state, 0))
                                    * (ptdap.reward
                                    + (ptdap.gamma * get!(ptdap.U, s_prime, 0.0))
                                    - get!(ptdap.U, ptdap.state, 0.0)));
    end
    if (s_prime in ptdap.terminal_states)
        ptdap.state = nothing;
        ptdap.action = nothing;
        ptdap.reward = nothing;
    else
        ptdap.state = s_prime;
        ptdap.action = ptdap.pi[s_prime];
        ptdap.reward = r_prime;
    end
    return ptdap.action;
end

function update_state(ptdap::PassiveTDAgentProgram, percept::Tuple{Any, Any})
    return percept;
end

#=

    QLearningAgentProgram is an exploratory Q-learning agent that learns the value

    Q(state, action) for each action in each situation (Fig. 21.8). The agent uses the

    same exploration function as the exploratory ADP agent, but avoid learning the

    transition model because the Q-value of a state can be related directly to those of

    its neighbor.

=#
mutable struct QLearningAgentProgram <: AgentProgram
    state   # can be any DataType, but check for Nothing DataType later
    action  # can be any DataType, but check for Nothing DataType later
    reward  # can be any DataType, but check for Nothing DataType later
    gamma::Float64
    Q::Dict
    N_sa::Dict
    actions::Set
    terminal_states::Set
    R_plus::Float64 # optimistic estimate of the best possible reward obtainable
    N_e::Int64  # try action-state pair at least N_e times
    f::Function
    alpha::Function

    function QLearningAgentProgram(mdp::T, N_e::Int64, R_plus::Number; alpha::Union{Nothing, Function}=nothing) where {T <: AbstractMarkovDecisionProcess}
        local new_alpha::Function;
        local gamma::Float64;
        local actions::Set;
        local terminal_states::Set;
        if (typeof(mdp) <: PassiveADPAgentMDP)
            gamma = mdp.mdp.gamma;
            actions = mdp.mdp.actions;
            terminal_states = mdp.mdp.terminal_states;
        else
            gamma = mdp.gamma;
            actions = mdp.actions;
            terminal_states = mdp.terminal_states;
        end
        if (typeof(alpha) <: Nothing)
            new_alpha = (function(n::Number)
                            return (1/(n + 1));
                        end);
        else
            new_alpha = alpha;
        end
        return new(nothing,
                    nothing,
                    nothing,
                    gamma,
                    Dict(),
                    Dict(),
                    actions,
                    terminal_states,
                    R_plus,
                    N_e,
                    exploration_function,
                    new_alpha);
    end
end

function exploration_function(qlap::QLearningAgentProgram, u::Number, n::Number)
    if (n < qlap.N_e)  
        return qlap.R_plus;
    else
        return u;
    end
end

function actions(qlap::QLearningAgentProgram, state)
    if (state in qlap.terminal_states)
        return Set([nothing]);
    else
        return qlap.actions;
    end
end

function execute(qlap::QLearningAgentProgram, percept::Tuple{Any, Any})
    local r_prime::Float64;
    s_prime, r_prime = update_state(qlap, percept);
    if (s_prime in qlap.terminal_states)
        qlap.Q[(s_prime, nothing)] = r_prime;
    end
    if (!(qlap.state === nothing))
        qlap.N_sa[(qlap.state, qlap.action)] = get!(qlap.N_sa, (qlap.state, qlap.action), 0) + 1;
        # Default value for Q keys is 0.0.
        get!(qlap.Q, (qlap.state, qlap.action), 0.0);
        qlap.Q[(qlap.state, qlap.action)] = (qlap.Q[(qlap.state, qlap.action)]
                                                    + (qlap.alpha(qlap.N_sa[(qlap.state, qlap.action)]) *
                                                    (qlap.reward +
                                                    (qlap.gamma * reduce(max, collect(get!(qlap.Q, (s_prime, a_prime), 0.0)
                                                                                    for a_prime in actions(qlap, s_prime))))
                                                    - qlap.Q[(qlap.state, qlap.action)])));
    end
    if (s_prime in qlap.terminal_states)
        # the trial ends here: forget the state, so that the next percept starts a new trial
        qlap.state = nothing;
        qlap.action = nothing;
        qlap.reward = nothing;
    else
        qlap.state = s_prime;
        qlap.action = argmax(collect(actions(qlap, s_prime)),
                            (function(a_prime)
                                return qlap.f(qlap, get!(qlap.Q, (s_prime, a_prime), 0.0), get!(qlap.N_sa, (s_prime, a_prime), 0));
                            end));
        qlap.reward = r_prime;
    end
    return qlap.action;
end

function update_state(qlap::QLearningAgentProgram, percept::Tuple{Any, Any})
    return percept;
end

"""
    take_single_action(mdp::T, state, action) where {T <: AbstractMarkovDecisionProcess}

Return the next state by choosing a weighted sample of the resulting states for
taking the action 'action' in state 'state'.
"""
function take_single_action(mdp::T, state, action; rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractMarkovDecisionProcess}
    local x::Float64 = rand(rng);
    local cumulative_probability::Float64 = 0.0;
    for (p, state_p) in transition_model(mdp, state, action)
        cumulative_probability = cumulative_probability + p;
        if (x < cumulative_probability)
            return state_p;
        end
    end
    error("take_single_action(): Could not find a valid resulting state for the state ", state,
        " and action ", action, "!");
end

"""
    run_single_trial(ap::T1, mdp::T2) where {T1 <: AgentProgram, T2 <: AbstractMarkovDecisionProcess}

The agent program 'ap' executes a trial in the environment represented by the MDP 'mdp'.
"""
function run_single_trial(ap::T1, mdp::T2; rng::AbstractRNG=RandomDeviceInstance) where {T1 <: AgentProgram, T2 <: AbstractMarkovDecisionProcess}
    current_state = mdp.initial;
    while (true)
        local current_reward::Float64 = reward(mdp, current_state);
        local percept::Tuple = (current_state, current_reward);
        next_action = execute(ap, percept);
        if (typeof(next_action) <: Nothing)
            break;
        end
        current_state = take_single_action(mdp, current_state, next_action, rng=rng);
    end
    return nothing;
end


#=

    PassiveDUEAgentProgram is a passive reinforcement learning agent that follows the fixed policy

    'pi' and learns the utilities by direct utility estimation (section 22.2.1): the utility of a

    state is the average of the rewards-to-go observed from it at the end of each trial.

=#
mutable struct PassiveDUEAgentProgram <: AgentProgram
    state
    action
    U::Dict
    pi::Dict
    terminal_states::Set
    s_history::AbstractVector
    r_history::AbstractVector

    function PassiveDUEAgentProgram(pi::Dict, mdp::T) where {T <: AbstractMarkovDecisionProcess}
        return new(nothing, nothing, Dict(), pi, mdp.terminal_states, [], []);
    end
end

function execute(pdueap::PassiveDUEAgentProgram, percept::Tuple{Any, Any})
    s_prime, r_prime = percept;
    push!(pdueap.s_history, s_prime);
    push!(pdueap.r_history, r_prime);
    if (s_prime in pdueap.terminal_states)
        pdueap.state, pdueap.action = nothing, nothing;
    else
        pdueap.state, pdueap.action = s_prime, pdueap.pi[s_prime];
    end
    return pdueap.action;
end

update_state(pdueap::PassiveDUEAgentProgram, percept::Tuple{Any, Any}) = percept;

"""
    estimate_U(pdueap::PassiveDUEAgentProgram)

Update the utilities with the trial just ended: average the rewards-to-go observed from each
visited state, then average them with the previous estimates, and clear the history of the trial.
"""
function estimate_U(pdueap::PassiveDUEAgentProgram)
    if (!(pdueap.action === nothing))
        error("estimate_U(): the trial has not reached a terminal state!");
    end
    local rewards_to_go = Dict();
    for (i, s) in enumerate(pdueap.s_history)
        push!(get!(rewards_to_go, s, []), sum(pdueap.r_history[i:end]));
    end
    pdueap.s_history, pdueap.r_history = [], [];
    for (s, v) in rewards_to_go
        local u = sum(v) / length(v);
        pdueap.U[s] = haskey(pdueap.U, s) ? (pdueap.U[s] + u) / 2 : u;
    end
    return pdueap.U;
end

#=

    SARSALearningAgentProgram is the on-policy temporal-difference control agent SARSA (section 22.3.3):

    it explores as the Q-learning agent, but its update bootstraps on the Q-value of the action that

    it actually takes in the next state instead of the best one.

=#
mutable struct SARSALearningAgentProgram <: AgentProgram
    q::QLearningAgentProgram

    function SARSALearningAgentProgram(mdp::T, N_e::Int64, R_plus::Number; alpha::Union{Nothing, Function}=nothing) where {T <: AbstractMarkovDecisionProcess}
        return new(QLearningAgentProgram(mdp, N_e, R_plus, alpha=alpha));
    end
end

function Base.getproperty(sap::SARSALearningAgentProgram, name::Symbol)
    return (name == :q) ? getfield(sap, :q) : getproperty(getfield(sap, :q), name);
end

function execute(sap::SARSALearningAgentProgram, percept::Tuple{Any, Any})
    local q = sap.q;
    s_prime, r_prime = percept;
    # choose the next action by the exploration policy of the Q-learning agent
    local a_prime = argmax(collect(actions(q, s_prime)),
                            (a -> q.f(q, get!(q.Q, (s_prime, a), 0.0), get!(q.N_sa, (s_prime, a), 0))));
    if (s_prime in q.terminal_states)
        q.Q[(s_prime, nothing)] = r_prime;
    end
    if (!(q.state === nothing))
        q.N_sa[(q.state, q.action)] = get!(q.N_sa, (q.state, q.action), 0) + 1;
        local current = get!(q.Q, (q.state, q.action), 0.0);
        q.Q[(q.state, q.action)] = current + q.alpha(q.N_sa[(q.state, q.action)]) *
                                    (q.reward + q.gamma * get!(q.Q, (s_prime, a_prime), 0.0) - current);
    end
    if (s_prime in q.terminal_states)
        # the trial ends here, as in the Q-learning agent
        q.state, q.action, q.reward = nothing, nothing, nothing;
    else
        q.state, q.action, q.reward = s_prime, a_prime, r_prime;
    end
    return q.action;
end

#=

    ExploratoryADPAgentProgram is an active reinforcement learning agent based on adaptive dynamic

    programming with an exploration function (section 22.3.1): it learns the transition model and

    the rewards from its percepts (s', r'), and computes the optimistic utilities U+ by the update

    U+(s) <- R(s) + gamma max_a f(sum_s' P(s' | s, a) U+(s'), N(s, a)), where the exploration function

    f(u, n) is R_plus while n < N_e and u afterwards; it takes the action that maximizes f.

=#
mutable struct ExploratoryADPAgentProgram <: AgentProgram
    state   # can be any DataType, but check for Nothing DataType later
    action  # can be any DataType, but check for Nothing DataType later
    U::Dict
    R::Dict
    N_sa::Dict
    N_s_prime_sa::Dict
    actions::Set
    terminal_states::Set
    gamma::Float64
    N_e::Int64
    R_plus::Float64
    k::Int64    # the number of sweeps of the optimistic Bellman update after each percept

    function ExploratoryADPAgentProgram(mdp::T; N_e::Int64=5, R_plus::Number=2, k::Int64=20) where {T <: AbstractMarkovDecisionProcess}
        return new(nothing, nothing, Dict(), Dict(), Dict(), Dict(), Set(mdp.actions), Set(mdp.terminal_states),
                    mdp.gamma, N_e, Float64(R_plus), k);
    end
end

exploration_function(eadpap::ExploratoryADPAgentProgram, u::Number, n::Number) = (n < eadpap.N_e) ? eadpap.R_plus : u;

# the expected utility of the action in the state under the learned transition model
function expected_utility(eadpap::ExploratoryADPAgentProgram, state, action)
    local n = get(eadpap.N_sa, (state, action), 0);
    (n == 0) && return 0.0;
    return sum((count / n) * get(eadpap.U, s_prime, 0.0)
                for ((s_prime, s, a), count) in eadpap.N_s_prime_sa if ((s, a) == (state, action)); init=0.0);
end

function optimistic_value(eadpap::ExploratoryADPAgentProgram, state, action)
    return exploration_function(eadpap, expected_utility(eadpap, state, action), get(eadpap.N_sa, (state, action), 0));
end

function execute(eadpap::ExploratoryADPAgentProgram, percept::Tuple{Any, Any})
    s_prime, r_prime = percept;
    eadpap.R[s_prime] = r_prime;
    if (!(eadpap.state === nothing))
        eadpap.N_sa[(eadpap.state, eadpap.action)] = get(eadpap.N_sa, (eadpap.state, eadpap.action), 0) + 1;
        eadpap.N_s_prime_sa[(s_prime, eadpap.state, eadpap.action)] = get(eadpap.N_s_prime_sa, (s_prime, eadpap.state, eadpap.action), 0) + 1;
    end
    for i in 1:eadpap.k
        for (s, r) in eadpap.R
            eadpap.U[s] = (s in eadpap.terminal_states) ? r :
                            r + eadpap.gamma * maximum(optimistic_value(eadpap, s, a) for a in eadpap.actions);
        end
    end
    if (s_prime in eadpap.terminal_states)
        eadpap.state = nothing;
        eadpap.action = nothing;
    else
        eadpap.state = s_prime;
        eadpap.action = argmax(a -> optimistic_value(eadpap, s_prime, a), collect(eadpap.actions));
    end
    return eadpap.action;
end

#=

    Exercise 21.9: TD learning of an evaluation function by self-play.

=#

"""
    tic_tac_toe_features(state::TicTacToeState)

Return the features of a tic-tac-toe state, for an evaluation from the point of view of X: the
number of lines holding one X and no O, and one O and no X; who holds the centre; and the number
of lines holding two X and no O, and two O and no X, counted separately when X and when O is to
move (a pair of the player to move wins at once).
"""
function tic_tac_toe_features(state::TicTacToeState)
    local lines = vcat([[(x, y) for x in 1:3] for y in 1:3],
                        [[(x, y) for y in 1:3] for x in 1:3],
                        [[(i, i) for i in 1:3], [(i, 4 - i) for i in 1:3]]);
    local f = zeros(Float64, 8);
    local turn::Int64 = (state.turn == "X") ? 0 : 2;
    for line in lines
        local marks = [get(state.board, square, nothing) for square in line];
        local x, o = count(==("X"), marks), count(==("O"), marks);
        if ((x, o) == (1, 0))
            f[1] += 1;
        elseif ((x, o) == (0, 1))
            f[2] += 1;
        elseif ((x, o) == (2, 0))
            f[5 + turn] += 1;
        elseif ((x, o) == (0, 2))
            f[6 + turn] += 1;
        end
    end
    f[3] = Float64(get(state.board, (2, 2), nothing) == "X");
    f[4] = Float64(get(state.board, (2, 2), nothing) == "O");
    return f;
end

"""
    linear_evaluation(game::T, weights::AbstractVector, features::Function, state) where {T <: AbstractGame}

Return the utility of the state for the first player: the true one in a terminal state, the
linear function weights . features(state) otherwise.
"""
function linear_evaluation(game::T, weights::AbstractVector, features::Function, state) where {T <: AbstractGame}
    if (terminal_test(game, state))
        return Float64(utility(game, state, to_move(game, game.initial)));
    end
    return sum(weights .* features(state));
end

"""
    linear_evaluation_player(weights::AbstractVector, features::Function; depth::Int64=0)

Return a player (a function of the game and the state that returns a move) that chooses its move
by alpha-beta search cut off after 'depth' replies (with depth 0, it just looks one move ahead),
evaluating the states with the linear function from the point of view of the player to move.
"""
function linear_evaluation_player(weights::AbstractVector, features::Function; depth::Int64=0)
    return (function(game::AbstractGame, state)
                local sign::Float64 = (to_move(game, state) == to_move(game, game.initial)) ? 1.0 : -1.0;
                local evaluate = (s -> sign * linear_evaluation(game, weights, features, s));
                if (depth == 0)
                    return argmax(collect(actions(game, state)), (move -> evaluate(result(game, state, move))));
                end
                return alphabeta_search(state, game, d=depth, evaluation_fn=evaluate);
            end);
end

"""
    td_self_play(game::T, features::Function; episodes::Int64=2000, alpha::Float64=0.01, epsilon::Float64=0.1, weights::Union{Nothing, AbstractVector}=nothing, rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractGame}

Return the weights of a linear evaluation function learned by two reinforcement learning agents
that share it and play each other (Exercise 21.9). After every move the weights take the
generalized TD step of Equation 21.13 (with gamma = 1) towards the evaluation of the next state,
theta_i <- theta_i + alpha (R + U(s') - U(s)) dU(s)/dtheta_i where U(s) = theta . f(s), and the
game gives a reward only when it ends, the utility of the final state for the first player,
which is then the value of s'. Each agent moves greedily on the current evaluation, or at random
with probability 'epsilon'.
"""
function td_self_play(game::T, features::Function; episodes::Int64=2000, alpha::Float64=0.01, epsilon::Float64=0.1,
                    weights::Union{Nothing, AbstractVector}=nothing, rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractGame}
    local theta::Vector{Float64} = (weights === nothing) ? zeros(Float64, length(features(game.initial))) : Float64.(weights);
    for episode in 1:episodes
        local state = game.initial;
        while (!terminal_test(game, state))
            local moves = collect(actions(game, state));
            local move;
            if (rand(rng) < epsilon)
                # a uniform choice from rand(rng), which gives the same numbers on every Julia version
                move = moves[min(floor(Int64, rand(rng) * length(moves)) + 1, length(moves))];
            else
                move = linear_evaluation_player(theta, features)(game, state);
            end
            local successor = result(game, state, move);
            local f = features(state);
            local delta::Float64 = linear_evaluation(game, theta, features, successor) - linear_evaluation(game, theta, features, state);
            theta = theta .+ (alpha * delta) .* f;
            state = successor;
        end
    end
    return theta;
end
