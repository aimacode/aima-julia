
using Random
using LinearAlgebra

import Base: getindex, setindex!, values, filter;
import LinearAlgebra: normalize;

export getindex, setindex!, values, DecisionTheoreticAgentProgram,
        AbstractProbabilityDistribution,
        ProbabilityDistribution, normalize, show_approximation, event_values,
        JointProbabilityDistribution, enumerate_joint, enumerate_joint_ask,
        BayesianNetworkNode, probability, sample, make_factor,
        BayesianNetwork, add_node, variable_node, variable_values,
        enumeration_ask, elimination_ask, markov_blanket, d_separated,
        InformationGatheringAgentProgram, expected_utility, best_action, vpi, execute,
        Factor, pointwise_product, sum_out,
        prior_sample, consistent_with, rejection_sampling, likelihood_weighting,
        gibbs_ask,
        HiddenMarkovModel, sensor_distribution, forward_backward, forward_likelihood,
        fixed_lag_smoothing, particle_filtering,
        MonteCarloLocalizationMap, ray_cast, monte_carlo_localization,
        burglary_network, sprinkler_network, weighted_sample,
        is_independent, gen_possible_events,
        AbstractBayesianNetwork, DiscreteBayesianNetworkNode, DiscreteBayesianNetwork, read_bif, insurance,
        gaussian_probability, logistic_probability, ContinuousBayesianNetworkNode, continuous_probability,
        DecisionNetwork, get_utility, get_expected_utility,
        forward, backward, viterbi, baum_welch,
        KalmanFilter, predict, update, filter, kalman_filter,
        DynamicBayesianNetwork, unroll,
        ContinuousMonteCarloLocalizationMap, in_free_space;


#=

    DecisionTheoreticAgentProgram is a decision-theoretic agent (Fig. 13.1): it updates its belief

    state with 'observe(belief_state, action, percept)', which returns the new belief state given

    its last action and the percept, and selects among 'actions(belief_state)' the action with the

    highest 'expected_outcome_utility(belief_state, action)'.

=#
mutable struct DecisionTheoreticAgentProgram <: AgentProgram
    belief_state::Any
    action::Any
    observe::Function
    actions::Function
    expected_outcome_utility::Function

    function DecisionTheoreticAgentProgram(belief_state; observe::Function, actions::Function, expected_outcome_utility::Function)
        return new(belief_state, nothing, observe, actions, expected_outcome_utility);
    end
end

function execute(dtap::DecisionTheoreticAgentProgram, percept)
    dtap.belief_state = dtap.observe(dtap.belief_state, dtap.action, percept);
    # select the action with the highest expected utility given the outcome probabilities
    dtap.action = argmax(a -> dtap.expected_outcome_utility(dtap.belief_state, a), dtap.actions(dtap.belief_state));
    return dtap.action;
end

abstract type AbstractProbabilityDistribution end;

#=

    ProbabilityDistribution is a discrete probability distribution for the given

    variable 'variable_name'.

=#
struct ProbabilityDistribution <: AbstractProbabilityDistribution
    variable_name::String
    probabilities::Dict
    values::AbstractVector      # the values of the variable, in the order they were added

    function ProbabilityDistribution(;variable_name::String="?", frequencies::Union{Nothing, Dict}=nothing)
        local pd::ProbabilityDistribution = new(variable_name, Dict(), []);
        if (!(typeof(frequencies) <: Nothing))
            for (k, v) in frequencies
                if (!(k in pd.values))
                    push!(pd.values, k);
                end
                pd.probabilities[k] = Float64(v);
            end
            normalize(pd);
        end
        return pd;
    end
end

function getindex(pd::ProbabilityDistribution, key)
    if (haskey(pd.probabilities, key))
        return pd.probabilities[key];
    else
        return 0;
    end
end

function setindex!(pd::ProbabilityDistribution, value, key)
    if (!(key in pd.values))
        push!(pd.values, key);
    end
    pd.probabilities[key] = value;
    nothing;
end

function normalize(pd::T; epsilon::Float64=1e-09) where {T <: AbstractProbabilityDistribution}
    if (isempty(pd.probabilities))
        return pd;
    end
    # the total keeps the type of the probabilities, so that rationals stay exact
    local total = sum(values(pd.probabilities));
    if (total == 0)
        error("normalize(): The probabilities sum to 0, so they can't be normalized!");
    end
    if (!((1.0 - epsilon) < total < (1.0 + epsilon)))
        for k in keys(pd.probabilities)
            pd.probabilities[k] = pd.probabilities[k] / total;
        end
    end
    return pd;
end

"""
    show_approximation(pd)

Return a String representing the sorted approximate values of the probabilities.

Note: The @sprintf macro does not allow string concatenation for its format string.
The usage of the macro requires the format string to be a static string.
"""
function show_approximation(pd::T) where {T <: AbstractProbabilityDistribution}
    return join(collect(@sprintf("%s: %.4g", key, pd.probabilities[key])
                        for key in sort(collect(keys(pd.probabilities)))), ", ");
end

function event_values(event::Tuple, variables::AbstractVector)
    if (length(event) == length(variables))
        return event;
    else
        error("event_values(): Length of ", event, " does not match length of ", variables, "!");
    end
end

function event_values(event::Dict, variables::AbstractVector)
    return Tuple((collect(event[v] for v in variables)...,));
end

#=

    JointProbabilityDistribution is a discrete probability distribution for the given

    variables in 'variables'.

=#
struct JointProbabilityDistribution <: AbstractProbabilityDistribution
    variables::AbstractVector
    probabilities::Dict
    values::Dict{Any, AbstractVector}

    function JointProbabilityDistribution(variables::AbstractVector)
        return new(variables, Dict(), Dict{Any, AbstractVector}());
    end
end

function getindex(jpd::JointProbabilityDistribution, key_values)
    local key::Tuple = event_values(key_values, jpd.variables);
    if (haskey(jpd.probabilities, key))
        return jpd.probabilities[key];
    else
        return 0;
    end
end

function setindex!(jpd::JointProbabilityDistribution, value, key_values)
    local key::Tuple = event_values(key_values, jpd.variables);
    jpd.probabilities[key] = value;
    for (k, v) in zip(jpd.variables, key)
        if (!haskey(jpd.values, k))
            jpd.values[k] = [v];
        elseif (!(v in jpd.values[k]))
            push!(jpd.values[k], v);
        end
    end
    nothing;
end

function values(jpd::JointProbabilityDistribution, key)
    return jpd.values[key];
end

function enumerate_joint(variables::AbstractVector, e::Dict, P::T) where {T <: AbstractProbabilityDistribution}
    if (length(variables) == 0)
        return P[e];
    else
        local Y = variables[1];
        local rest::AbstractVector = variables[2:end];
        return sum(collect(enumerate_joint(rest, extend(e, Y, y), P) for y in values(P, Y)));
    end
end

"""
    enumerate_joint_ask(X::String, e::Dict, P::JointProbabilityDistribution)

Return a probability distribution for the variable 'X' given the observations 'e' and the
joint probability distribution 'P'.
"""
function enumerate_joint_ask(X::String, e::Dict, P::JointProbabilityDistribution)
    local Q::ProbabilityDistribution = ProbabilityDistribution(variable_name=X);
    local Y::AbstractVector = collect(v for v in P.variables if ((v != X) && !(haskey(e, v))));
    for x_i in values(P, X)
        # when X is observed, e extended with any other value of X is inconsistent and has
        # probability 0, so the normalized distribution is all on the observed value
        Q[x_i] = (haskey(e, X) && (x_i != e[X])) ? 0.0 : enumerate_joint(Y, extend(Dict{Any, Any}(e), X, x_i), P);
    end
    return normalize(Q);
end

#=

    BayesianNetworkNode is a boolean variable node in a Bayesian network that contains

    the conditional probability distribution 'cpt' for the variable 'variable'.

=#
struct BayesianNetworkNode
    variable::String
    parents::Array{String, 1}
    cpt::Dict
    children::AbstractVector

    function BayesianNetworkNode(X::String, parents::String, conditional_probability_table::T) where {T <: Real}
        local parents_array::Array{String, 1} = map(String, split(parents));
        local cpt::Dict = Dict([Pair((), conditional_probability_table)]);
        for (keys, value) in cpt
            if (!((typeof(keys) <: Tuple) & (length(keys) == length(parents_array))))
                error("BayesianNetworkNode(): The length of ", keys, " and ", parents, " do not match!");
            end
            if (!(all(typeof(key) <: Bool for key in keys)))
                error("BayesianNetworkNode(): ", keys, " should only have boolean values!");
            end
            if (!(0.0 <= value <= 1.0))
                error("BayesianNetworkNode(): The given value ", value, " is not a valid probability!");
            end
        end
        return new(X, parents_array, cpt, []);;
    end

    function BayesianNetworkNode(X::String, parents::String, conditional_probability_table::Dict)
        local parents_array::Array{String, 1} = map(String, split(parents));
        local cpt::Dict;
        if ((length(conditional_probability_table) != 0) & (typeof(first(keys(conditional_probability_table))) <: Bool))
            cpt = Dict(collect(Pair((value,), p) for (value, p) in conditional_probability_table));
        else
            cpt = conditional_probability_table;
        end
        for (keys, value) in cpt
            if (!((typeof(keys) <: Tuple) && (length(keys) == length(parents_array))))
                error("BayesianNetworkNode(): The length of ", keys, " and ", parents, " do not match!");
            end
            if (!(all(typeof(key) <: Bool for key in keys)))
                error("BayesianNetworkNode(): ", keys, " should only have boolean values!");
            end
            if (!(0.0 <= value <= 1.0))
                error("BayesianNetworkNode(): The given value ", value, " is not a valid probability!");
            end
        end
        return new(X, parents_array, cpt, []);;
    end

    function BayesianNetworkNode(X::String, parents::Array{String, 1}, conditional_probability_table::T) where {T <: Real}
        local cpt::Dict = Dict([Pair((), conditional_probability_table)]);
        for (keys, value) in cpt
            if (!((typeof(keys) <: Tuple) & (length(keys) == length(parents))))
                error("BayesianNetworkNode(): The length of ", keys, " and ", parents, " do not match!");
            end
            if (!(all(typeof(key) <: Bool for key in keys)))
                error("BayesianNetworkNode(): ", keys, " should only have boolean values!");
            end
            if (!(0.0 <= value <= 1.0))
                error("BayesianNetworkNode(): The given value ", value, " is not a valid probability!");
            end
        end
        return new(X, parents, cpt, []);;
    end

    function BayesianNetworkNode(X::String, parents::Array{String, 1}, conditional_probability_table::Dict)
        local cpt::Dict;
        if ((length(conditional_probability_table) != 0) & (typeof(first(keys(conditional_probability_table))) <: Bool))
            cpt = Dict(collect(Pair((value,), p) for (value, p) in conditional_probability_table));
        else
            cpt = conditional_probability_table;
        end
        for (keys, value) in cpt
            if (!((typeof(keys) <: Tuple) && (length(keys) == length(parents))))
                error("BayesianNetworkNode(): The length of ", keys, " and ", parents, " do not match!");
            end
            if (!(all(typeof(key) <: Bool for key in keys)))
                error("BayesianNetworkNode(): ", keys, " should only have boolean values!");
            end
            if (!(0.0 <= value <= 1.0))
                error("BayesianNetworkNode(): The given value ", value, " is not a valid probability!");
            end
        end
        return new(X, parents, cpt, []);;
    end
end

function probability(bnn::BayesianNetworkNode, value::Bool, event::Dict)
    local probability_true::Float64 = bnn.cpt[event_values(event, bnn.parents)];
    if (value)
        return probability_true;
    else
        return 1.0 - probability_true;
    end
end

function sample(bnn::BayesianNetworkNode, event::Dict)
    return rand(RandomDeviceInstance) < probability(bnn, true, event);
end

function sample(bnn::BayesianNetworkNode, event::Dict, mt_rng::MersenneTwister)
    return rand(mt_rng) < probability(bnn, true, event);
end

#=

    BayesianNetwork is a Bayesian network that contains only boolean variable nodes.

=#
abstract type AbstractBayesianNetwork end;

struct BayesianNetwork <: AbstractBayesianNetwork
    variables::AbstractVector
    nodes::Array{BayesianNetworkNode, 1}

    function BayesianNetwork()
        return new([], Array{BayesianNetworkNode, 1}());
    end

    function BayesianNetwork(node_specifications::AbstractVector)
        local bn::BayesianNetwork = new([], Array{BayesianNetworkNode, 1}());
        for node_specification in node_specifications
            add_node(bn, node_specification);
        end
        return bn;
    end
end

function add_node(bn::BayesianNetwork, ns::Tuple)
    local node::BayesianNetworkNode = BayesianNetworkNode(ns...,);
    if (node.variable in bn.variables)
        error("add_node(): The node's variable '", node.variable, "'' can't be used, as it already exists in the Bayesian network's variables!");
    end
    if (!all((parent in bn.variables) for parent in node.parents))
        error("add_node(): Detected a parent node that doesn't exist in the Bayesian network!");
    end
    push!(bn.nodes, node);
    push!(bn.variables, node.variable);
    for parent in node.parents
        local var_node::BayesianNetworkNode = variable_node(bn, parent);
        push!(var_node.children, node);
    end
    nothing;
end

function variable_node(bn::BayesianNetwork, v::String)
    for node in bn.nodes
        if (node.variable == v)
            return node;
        end
    end
    error("variable_node(): Could not find node with variable '", v, "'!");
end

"""
    variable_values(bn, variable)

Return the domain (possible variable values) of 'variable'.
"""
function variable_values(bn::BayesianNetwork, variable::String)
    return (true, false);
end

#=

    DiscreteBayesianNetworkNode is a node of a Bayesian network whose variable takes the values

    in 'values', not only true and false. The conditional probability table 'cpt' maps each tuple

    of the values of the parents (in the order of 'parents', the empty tuple for a root node) to

    the probabilities of the values, either an array in the order of 'values' or a Dict.

=#
struct DiscreteBayesianNetworkNode
    variable::String
    parents::Array{String, 1}
    values::AbstractVector
    cpt::Dict
    children::AbstractVector

    function DiscreteBayesianNetworkNode(X::String, parents::Union{String, AbstractVector}, values::AbstractVector, cpt::Dict)
        local parents_array::Array{String, 1} = (parents isa String) ? map(String, split(parents)) : map(String, parents);
        local table::Dict = Dict();
        for (key, distribution) in cpt
            local k = (key isa Tuple) ? key : (key,);
            if (length(k) != length(parents_array))
                error("DiscreteBayesianNetworkNode(): The length of ", k, " and ", parents_array, " do not match!");
            end
            table[k] = (distribution isa Dict) ? distribution : Dict(zip(values, distribution));
        end
        return new(X, parents_array, collect(values), table, []);
    end
end

function probability(node::DiscreteBayesianNetworkNode, value, event::Dict)
    return node.cpt[event_values(event, node.parents)][value];
end

#=

    DiscreteBayesianNetwork is a Bayesian network of DiscreteBayesianNetworkNodes, on which

    enumeration_ask() and elimination_ask() work as on the boolean BayesianNetwork.

=#
struct DiscreteBayesianNetwork <: AbstractBayesianNetwork
    variables::AbstractVector
    nodes::Array{DiscreteBayesianNetworkNode, 1}

    function DiscreteBayesianNetwork(node_specifications::AbstractVector=[])
        local bn = new([], Array{DiscreteBayesianNetworkNode, 1}());
        for node_specification in node_specifications
            add_node(bn, node_specification);
        end
        return bn;
    end
end

function add_node(bn::DiscreteBayesianNetwork, ns::Union{Tuple, DiscreteBayesianNetworkNode})
    local node = (ns isa DiscreteBayesianNetworkNode) ? ns : DiscreteBayesianNetworkNode(ns...);
    if (node.variable in bn.variables)
        error("add_node(): The node's variable '", node.variable, "' already exists in the Bayesian network!");
    end
    if (!all((parent in bn.variables) for parent in node.parents))
        error("add_node(): Detected a parent node that doesn't exist in the Bayesian network!");
    end
    push!(bn.nodes, node);
    push!(bn.variables, node.variable);
    for parent in node.parents
        push!(variable_node(bn, parent).children, node);
    end
    nothing;
end

function variable_node(bn::DiscreteBayesianNetwork, v::String)
    for node in bn.nodes
        if (node.variable == v)
            return node;
        end
    end
    error("variable_node(): Could not find node with variable '", v, "'!");
end

variable_values(bn::DiscreteBayesianNetwork, variable::String) = variable_node(bn, variable).values;

"""
    read_bif(text::String)

Parse the Bayesian network written in the BIF (Bayesian Interchange Format) text 'text', the
format of the Bayesian Network Repository, into a DiscreteBayesianNetwork.
"""
function read_bif(text::String)
    local domains = Dict{String, Vector{String}}();
    for m in eachmatch(r"variable\s+(\w+)\s*\{[^}]*?\{([^}]*)\}", text)
        domains[m.captures[1]] = [String(strip(v)) for v in split(m.captures[2], ",") if (!isempty(strip(v)))];
    end
    local names = String[];
    local specs = Dict{String, Tuple}();
    for m in eachmatch(r"probability\s*\(\s*([^)]*?)\s*\)\s*\{(.*?)\}"s, text)
        local header, body = m.captures[1], m.captures[2];
        local var::String, parents::Vector{String};
        if (occursin("|", header))
            local var_str, parent_str = split(header, "|");
            var, parents = String(strip(var_str)), [String(strip(p)) for p in split(parent_str, ",") if (!isempty(strip(p)))];
        else
            var, parents = String(strip(header)), String[];
        end
        local cpt = Dict();
        local table = match(r"table\s+([^;]+);", body);
        if (!(table === nothing))
            cpt[()] = [parse(Float64, x) for x in split(table.captures[1], ",")];
        else
            for row in eachmatch(r"\(([^)]*)\)\s*([^;]+);", body)
                local key = Tuple(String(strip(v)) for v in split(row.captures[1], ",") if (!isempty(strip(v))));
                cpt[key] = [parse(Float64, x) for x in split(row.captures[2], ",")];
            end
        end
        for v in vcat([var], parents)
            haskey(domains, v) || error("read_bif(): the variable ", v, " is not declared!");
        end
        push!(names, var);
        specs[var] = (parents, domains[var], cpt);
    end
    # add the parents before their children, as the BIF order need not be topological
    local bn = DiscreteBayesianNetwork();
    local add;
    add = function(name::String)
        if (name in bn.variables)
            return;
        end
        local parents, values, cpt = specs[name];
        for parent in parents
            add(parent);
        end
        add_node(bn, (name, parents, values, cpt));
    end
    for name in names
        add(name);
    end
    return bn;
end

"""
    insurance(filename::String=joinpath(AIMAJULIA_DIRECTORY, "aima-data", "insurance.bif"))

Return the car insurance Bayesian network of Binder, Koller, Russell and Kanazawa (1997), with
27 discrete variables, read from the BIF file of aima-data.
"""
function insurance(filename::String=joinpath(AIMAJULIA_DIRECTORY, "aima-data", "insurance.bif"))
    return read_bif(read(filename, String));
end

# A BayesianNetwork representing the burglary network example (Fig. 14.2)

burglary_network = BayesianNetwork([("Burglary", "", 0.001),
                                    ("Earthquake", "", 0.002),
                                    ("Alarm", "Burglary Earthquake", Dict([Pair((true, true), 0.95),
                                                                            Pair((true, false), 0.94),
                                                                            Pair((false, true), 0.29),
                                                                            Pair((false, false), 0.001)])),
                                    ("JohnCalls", "Alarm", Dict([Pair(true, 0.90), Pair(false, 0.05)])),
                                    ("MaryCalls", "Alarm", Dict([Pair(true, 0.70), Pair(false, 0.01)]))]);

function enumerate_all(variables::AbstractVector, event::Dict, bn::AbstractBayesianNetwork)
    if (length(variables) == 0)
        return 1.0;
    end
    local Y::String = variables[1];
    local rest::Array{String, 1} = variables[2:end];
    local Y_node = variable_node(bn, Y);
    if (haskey(event, Y))
        return (probability(Y_node, event[Y], event) * enumerate_all(rest, event, bn));
    else
        return sum(probability(Y_node, y, event) * enumerate_all(rest, extend(event, Y, y), bn)
                    for y in variable_values(bn, Y));
    end
end

"""
    enumeration_ask(X::String, e::Dict, bn::BayesianNetwork)

Return the conditional probability distribution by applying the enumeration algorithm (Fig. 14.9)
to the given variable 'X', observed event 'e', and Bayesian network 'bn'.
"""
function enumeration_ask(X::String, e::Dict, bn::AbstractBayesianNetwork)
    if (!(X in bn.variables))
        error("enumeration_ask(): ", X, " is not a variable of the Bayesian network!");
    end
    local Q::ProbabilityDistribution = ProbabilityDistribution(variable_name=X);
    for x_i in variable_values(bn, X)
        # the evidence is copied to an untyped Dict, as the values of X need not have the type of the
        # observed values; when X is observed, e extended with any other value of X is inconsistent
        # and has probability 0, so the normalized distribution is all on the observed value
        Q[x_i] = (haskey(e, X) && (x_i != e[X])) ? 0.0 : enumerate_all(bn.variables, extend(Dict{Any, Any}(e), X, x_i), bn);
    end
    return normalize(Q);
end

#=

    InformationGatheringAgentProgram is a simple, myopic information-gathering agent (Fig. 16.9)

    on a decision network made of the Bayesian network 'bn' (its chance nodes, boolean or discrete), a decision node

    whose values are 'actions', and a utility node 'utility(action, event)' whose parents are

    'utility_variables'. It can request the value of the variables in 'observable', each at the

    cost 'cost(variable)', and 'infer(X, e, bn)' computes the posterior distribution of X.

=#
mutable struct InformationGatheringAgentProgram <: AgentProgram
    bn::AbstractBayesianNetwork
    actions::AbstractVector
    utility::Function
    utility_variables::Array{String, 1}
    observable::Array{String, 1}
    cost::Function
    infer::Function
    observation::Dict

    function InformationGatheringAgentProgram(bn::AbstractBayesianNetwork, actions::AbstractVector, utility::Function,
                                            utility_variables::Array{String, 1}, observable::Array{String, 1}, cost::Function;
                                            infer::Function=enumeration_ask, initial_evidence::Dict=Dict())
        return new(bn, actions, utility, utility_variables, observable, cost, infer, copy(initial_evidence));
    end
end

"""
    expected_utility(igap::InformationGatheringAgentProgram, action, evidence::Dict)

Return the expected utility of 'action' given 'evidence', summing the utility over the
posterior distribution of the parents of the utility node.
"""
function expected_utility(igap::InformationGatheringAgentProgram, action, evidence::Dict)
    local hidden::Array{String, 1} = collect(v for v in igap.utility_variables if (!haskey(evidence, v)));
    local total::Float64 = 0.0;
    local eu::Float64 = 0.0;
    for values in Iterators.product((variable_values(igap.bn, v) for v in hidden)...)
        local event::Dict = merge(evidence, Dict(zip(hidden, values)));
        local p::Float64 = enumerate_all(igap.bn.variables, event, igap.bn);
        total = total + p;
        eu = eu + (p * igap.utility(action, event));
    end
    return eu / total;
end

"""
    best_action(igap::InformationGatheringAgentProgram, evidence::Dict)

Return the action of maximum expected utility given 'evidence' and its expected utility.
"""
function best_action(igap::InformationGatheringAgentProgram, evidence::Dict)
    local best = igap.actions[1];
    local best_eu::Float64 = expected_utility(igap, best, evidence);
    for action in igap.actions[2:end]
        local eu::Float64 = expected_utility(igap, action, evidence);
        if (eu > best_eu)
            best, best_eu = action, eu;
        end
    end
    return best, best_eu;
end

"""
    vpi(igap::InformationGatheringAgentProgram, variable::String)

Return the value of perfect information about 'variable' given the current observation, i.e.,
the expected utility of the best action once 'variable' is known minus that of the best
action now.
"""
function vpi(igap::InformationGatheringAgentProgram, variable::String)
    local distribution = igap.infer(variable, igap.observation, igap.bn);
    local value::Float64 = 0.0;
    for x in variable_values(igap.bn, variable)
        if (distribution[x] > 0)
            value = value + (distribution[x] * last(best_action(igap, merge(igap.observation, Dict(variable=>x)))));
        end
    end
    return value - last(best_action(igap, igap.observation));
end

"""
    execute(igap::InformationGatheringAgentProgram, percept::Dict)

Integrate the percept (a dictionary of observed values) into the decision network and, if the
observation E_j with the highest ratio VPI(E_j) / Cost(E_j) is worth more than it costs, return
the request ("Request", E_j); otherwise return the best action of the decision network.
"""
function execute(igap::InformationGatheringAgentProgram, percept::Dict)
    merge!(igap.observation, percept);
    local candidates::Array{String, 1} = collect(v for v in igap.observable if (!haskey(igap.observation, v)));
    if (!isempty(candidates))
        local values::Array{Float64, 1} = map(v -> vpi(igap, v), candidates);
        local ratios::Array{Float64, 1} = collect(if_(isnan(r), -Inf, r) for r in (values ./ map(igap.cost, candidates)));
        local j::Int64 = argmax(ratios);
        if (values[j] > igap.cost(candidates[j]))
            return ("Request", candidates[j]);
        end
    end
    return first(best_action(igap, igap.observation));
end

"""
    sum_out(key::String, factors::AbstractVector, bn::AbstractBayesianNetwork; trace=nothing)

Eliminate the variable 'key' from 'factors' by multiplying the factors that mention it and summing
it out of their product. If 'trace' is a vector, the pair (key, scope) is pushed to it, where scope
is the Set of the variables of the new factor.
"""
function sum_out(key::String, factors::AbstractVector, bn::AbstractBayesianNetwork; trace::Union{Nothing, AbstractVector}=nothing)
    local result::AbstractVector = [];
    local variable_factors::AbstractVector = [];
    for f in factors
        if (key in f.variables)
            push!(variable_factors, f);
        else
            push!(result, f);
        end
    end
    push!(result, sum_out(pointwise_product(variable_factors, bn), key, bn));
    if (trace !== nothing)
        push!(trace, (key, Set(last(result).variables)));
    end
    return result;
end

"""
    elimination_ask(X::String, e::Dict, bn::BayesianNetwork; order=nothing, trace=nothing)

Return the conditional probability distribution by applying the variable elimination algorithm (Fig. 14.11)
to the given variable 'X', observed event 'e', and Bayesian network 'bn'.

By default the hidden variables are summed out in the reverse of the order of 'bn.variables', as in
the figure; 'order', a vector of the hidden variables, gives another elimination order (the product,
then the sum, of section 13.3.2), and then the factors of all the variables are made first. If
'trace' is a vector, each elimination pushes to it the pair (var, scope), where scope is the Set of
the variables of the factor that summing out var creates.
"""
function elimination_ask(X::String, e::Dict, bn::AbstractBayesianNetwork;
                        order::Union{Nothing, AbstractVector}=nothing, trace::Union{Nothing, AbstractVector}=nothing)
    if (!(X in bn.variables))
        error("elimination_ask(): ", X, " is not a variable of the Bayesian network!");
    end
    local factors::AbstractVector = [];
    e = Dict{Any, Any}(e);
    if (order === nothing)
        for key in reverse(bn.variables)
            push!(factors, make_factor(key, e, bn));
            if (is_hidden(key, X, e))
                factors = sum_out(key, factors, bn, trace=trace);
            end
        end
    else
        local hidden::AbstractVector = collect(key for key in bn.variables if is_hidden(key, X, e));
        if (sort(collect(order)) != sort(hidden))
            error("elimination_ask(): the order must list each hidden variable once: ", hidden, "!");
        end
        factors = collect(make_factor(key, e, bn) for key in bn.variables);
        for key in order
            factors = sum_out(key, factors, bn, trace=trace);
        end
    end
    if (haskey(e, X))
        # X is observed: the product of the factors has no variable left and its value is P(e),
        # which goes to the observed value of X, every other value having probability 0
        local Q::ProbabilityDistribution = ProbabilityDistribution(variable_name=X);
        local p_e::Float64 = only(values(pointwise_product(factors, bn).cpt));
        for x_i in variable_values(bn, X)
            Q[x_i] = (x_i == e[X]) ? p_e : 0.0;
        end
        return normalize(Q);
    end
    return normalize(pointwise_product(factors, bn));
end

function all_events(variables::AbstractVector, bn::AbstractBayesianNetwork, event::Dict)
    # build the events in an array, extending each partial event by the values of one variable
    local events = Dict[event];
    for X in reverse(variables)
        events = [extend(e_1, X, x) for e_1 in events for x in variable_values(bn, X)];
    end
    return events;
end

# Factors are used in variable elimination when evaluating expression
# representations of Bayesian networks.

struct Factor
    variables::AbstractVector
    cpt::Dict

    function Factor(variables::AbstractVector, cpt::Dict)
        return new(variables, cpt);
    end
end

function pointwise_product(f::Factor, other::Factor, bn::AbstractBayesianNetwork)
    local variables::AbstractVector = collect(union(Set(f.variables), Set(other.variables)));
    local cpt::Dict = Dict(collect(Pair(event_values(e, variables), probability(f, e) * probability(other, e))
                                    for e in all_events(variables, bn, Dict())));
    return Factor(variables, cpt);
end

function sum_out(f::Factor, key::String, bn::AbstractBayesianNetwork)
    local variables::AbstractVector = collect(X for X in f.variables if (X != key));
    local cpt::Dict = Dict(collect(Pair(event_values(e, variables), sum(probability(f, extend(e, key, value))
                                                                        for value in variable_values(bn, key)))
                                    for e in all_events(variables, bn, Dict())));
    return Factor(variables, cpt);
end

function normalize(f::Factor)
    if (length(f.variables) != 1)
        error("normalize(): The variables of factor", f, " must be length of 1!");
    end
    return ProbabilityDistribution(variable_name=f.variables[1],
                                    frequencies=Dict(collect(Pair(k, v)
                                                            for ((k,), v) in f.cpt)));
end

function probability(f::Factor, e::Dict)
    return f.cpt[event_values(e, f.variables)];
end

function is_hidden(key::String, X::String, event::Dict)
    return ((key != X) & (!haskey(event, key)));
end

function make_factor(key::String, e::Dict, bn::AbstractBayesianNetwork)
    local node = variable_node(bn, key);
    local variables::AbstractVector = collect(X for X in vcat([key], node.parents) if (!haskey(e, X)));
    local cpt::Dict = Dict(Pair(event_values(e_1, variables), probability(node, e_1[key], e_1))
                                    for e_1 in all_events(variables, bn, e));
    return Factor(variables, cpt);
end

function pointwise_product(factors::AbstractVector, bn::AbstractBayesianNetwork)
    return reduce((function(f_1::Factor, f_2::Factor)
                        return pointwise_product(f_1, f_2, bn);
                    end), factors);
end

# A BayesianNetwork representing the sprinkler network example (Fig. 14.12a)

sprinkler_network = BayesianNetwork([("Cloudy", "", 0.5),
                                    ("Sprinkler", "Cloudy", Dict([Pair(true, 0.10), Pair(false, 0.50)])),
                                    ("Rain", "Cloudy", Dict([Pair(true, 0.80), Pair(false, 0.20)])),
                                    ("WetGrass", "Sprinkler Rain", Dict([Pair((true, true), 0.99),
                                                                        Pair((true, false), 0.90),
                                                                        Pair((false, true), 0.90),
                                                                        Pair((false, false), 0.00)]))]);

# the variables of the vector, or of the Set, 'variables', or the single variable named by a String
variable_set(variables::String) = Set{String}([variables]);
variable_set(variables) = Set{String}(variables);

"""
    markov_blanket(bn::AbstractBayesianNetwork, X::String)

Return the Markov blanket of 'X' in 'bn' (section 13.2.1), as a Set: its parents, its children and
the other parents of its children. Given its Markov blanket, 'X' is conditionally independent of
every other variable of the network.
"""
function markov_blanket(bn::AbstractBayesianNetwork, X::String)
    local parents::Dict = Dict(v => variable_node(bn, v).parents for v in bn.variables);
    local children::AbstractVector = collect(v for v in bn.variables if (X in parents[v]));
    local blanket::Set{String} = union(Set{String}(parents[X]), Set{String}(children));
    for child in children
        union!(blanket, parents[child]);
    end
    return setdiff(blanket, [X]);
end

"""
    d_separated(bn::AbstractBayesianNetwork, X, Y, Z=String[])

Return whether the variables 'X' and 'Y' of 'bn' are d-separated by the variables 'Z' (section
13.2.1), each a variable name or a collection of names, in which case 'X' and 'Y' are conditionally
independent given 'Z' in every distribution the network can carry. The search is the reachability
one of Koller and Friedman (2009, Algorithm 3.1), a form of the Bayes ball of Shachter (1998): a
trail from 'X' is followed node by node, remembering whether it entered the node from a child (going
up) or from a parent (going down). A node not in 'Z' lets the trail through, except that a trail
going down cannot turn up again; a node in 'Z' blocks it, except that a trail going down into a node
with a descendant in 'Z' (a v-structure X -> W <- Y whose common effect W, or one of its
descendants, is observed) turns up to the parents. 'X' and 'Y' are d-separated when no node of 'Y'
is reached.
"""
function d_separated(bn::AbstractBayesianNetwork, X, Y, Z=String[])
    X, Y, Z = variable_set(X), variable_set(Y), variable_set(Z);
    local parents::Dict = Dict(v => variable_node(bn, v).parents for v in bn.variables);
    local children::Dict = Dict(v => collect(w for w in bn.variables if (v in parents[w])) for v in bn.variables);
    # the nodes of Z and their ancestors: those through which a v-structure is active
    local ancestors::Set{String} = Set{String}();
    local frontier::AbstractVector = collect(Z);
    while (!isempty(frontier))
        local v = pop!(frontier);
        if (!(v in ancestors))
            push!(ancestors, v);
            append!(frontier, parents[v]);
        end
    end
    local reached::Set{String} = Set{String}();
    local visited::Set{Tuple{String, Symbol}} = Set{Tuple{String, Symbol}}();
    local trail::AbstractVector = Tuple{String, Symbol}[(x, :up) for x in X];
    while (!isempty(trail))
        local (v, direction) = pop!(trail);
        if ((v, direction) in visited)
            continue;
        end
        push!(visited, (v, direction));
        if (!(v in Z))
            push!(reached, v);
        end
        if ((direction == :up) && !(v in Z))
            append!(trail, [(p, :up) for p in parents[v]]);
            append!(trail, [(c, :down) for c in children[v]]);
        elseif (direction == :down)
            if (!(v in Z))
                append!(trail, [(c, :down) for c in children[v]]);
            end
            if (v in ancestors)
                append!(trail, [(p, :up) for p in parents[v]]);
            end
        end
    end
    return isempty(intersect(reached, Y));
end

"""
    prior_sample(bn::BayesianNetwork)

Return an event as a Dict of 'variable=>value' pairs generated by a sampling algorithm (Fig. 14.13).
"""
function prior_sample(bn::BayesianNetwork)
    local event::Dict = Dict();
    for node in bn.nodes
        event[node.variable] = sample(node, event);
    end
    return event;
end

function prior_sample(bn::BayesianNetwork, rng::MersenneTwister)
    local event::Dict = Dict();
    for node in bn.nodes
        event[node.variable] = sample(node, event, rng);
    end
    return event;
end

function consistent_with(event::Dict, evidence::Dict)
    return all(get(evidence, k, v) == v for (k, v) in event);
end

"""
    rejection_sampling(X::String, e::Dict, bn::BayesianNetwork, N::Int64)

Return an estimate of the probability distribution of variable 'X' by using the 
rejection-sampling algorithm (Fig. 14.14) on the given observed event 'e', Bayesian
network 'bn', and total number of samples to generate 'N'.
"""
function rejection_sampling(X::String, e::Dict, bn::BayesianNetwork, N::Int64)
    if (N < 0)
        error("rejection_sampling(): ", N, " is not a valid number of samples!");
    end
    local counts::Dict = Dict(collect(Pair(x, 0) for x in variable_values(bn, X)));
    for j in 1:N
        local sample::Dict = prior_sample(bn);
        if (consistent_with(sample, e))
            counts[sample[X]] = counts[sample[X]] + 1;
        end
    end
    return ProbabilityDistribution(variable_name=X, frequencies=counts);
end

function rejection_sampling(X::String, e::Dict, bn::BayesianNetwork, N::Int64, mt_rng::MersenneTwister)
    if (N < 0)
        error("rejection_sampling(): ", N, " is not a valid number of samples!");
    end
    local counts::Dict = Dict(collect(Pair(x, 0) for x in variable_values(bn, X)));
    for j in 1:N
        local sample::Dict = prior_sample(bn, mt_rng);
        if (consistent_with(sample, e))
            counts[sample[X]] = counts[sample[X]] + 1;
        end
    end
    return ProbabilityDistribution(variable_name=X, frequencies=counts);
end

function weighted_sample(bn::BayesianNetwork, e::Dict)
    local w::Float64 = 1.0;
    local event::Dict = copy(e);
    for node in bn.nodes
        local X_i::String = node.variable;
        if (haskey(e, X_i))
            w = w * probability(node, e[X_i], event);
        else
            event[X_i] = sample(node, event);
        end
    end
    return event, w;
end

function weighted_sample(bn::BayesianNetwork, e::Dict, mt_rng::MersenneTwister)
    local w::Float64 = 1.0;
    local event::Dict = copy(e);
    for node in bn.nodes
        local X_i::String = node.variable;
        if (haskey(e, X_i))
            w = w * probability(node, e[X_i], event);
        else
            event[X_i] = sample(node, event, mt_rng);
        end
    end
    return event, w;
end

"""
    likelihood_weighting(X::String, e::Dict, bn::BayesianNetwork, N::Int64)

Return an estimate of the probability distribution of variable 'X' by using the
likelihood-weighting algorithm (Fig. 14.15) on the given observed event 'e',
Bayesian network 'bn', and the total number of samples to generate 'N'.
"""
function likelihood_weighting(X::String, e::Dict, bn::BayesianNetwork, N::Int64)
    if (N < 0)
        error("likelihood_weighting(): ", N, " is not a valid number of samples!");
    end
    local W::Dict = Dict(collect(Pair(x, 0.0) for x in variable_values(bn, X)));
    for j in 1:N
        local sample::Dict;
        local weight::Float64;
        sample, weight = weighted_sample(bn, e);
        W[sample[X]] = W[sample[X]] + weight;
    end
    return ProbabilityDistribution(variable_name=X, frequencies=W);
end

function likelihood_weighting(X::String, e::Dict, bn::BayesianNetwork, N::Int64, mt_rng::MersenneTwister)
    if (N < 0)
        error("likelihood_weighting(): ", N, " is not a valid number of samples!");
    end
    local W::Dict = Dict(collect(Pair(x, 0.0) for x in variable_values(bn, X)));
    for j in 1:N
        local sample::Dict;
        local weight::Float64;
        sample, weight = weighted_sample(bn, e, mt_rng);
        W[sample[X]] = W[sample[X]] + weight;
    end
    return ProbabilityDistribution(variable_name=X, frequencies=W);
end

"""
    markov_blanket_sample(X::String, e::Dict, bn::AbstractBayesianNetwork; rng::AbstractRNG=RandomDeviceInstance)

Return a sample from P(X | mb) where 'mb' is the Markov blanket of 'X'.

The Markov blanket of 'X' is composed of its parents, children, and
children's parents.
"""
function markov_blanket_sample(X::String, e::Dict, bn::AbstractBayesianNetwork; rng::AbstractRNG=RandomDeviceInstance)
    local X_node = variable_node(bn, X);
    local Q::ProbabilityDistribution = ProbabilityDistribution(variable_name=X);
    for x_i in variable_values(bn, X)
        local e_i::Dict = extend(e, X, x_i);
        # Using Equation 14.12, we calculate x_i's Markov blanket
        Q[x_i] = probability(X_node, x_i, e) * prod((probability(Y_j, e_i[Y_j.variable], e_i)
                                                    for Y_j in X_node.children), init=1.0);
    end
    normalize(Q);
    # draw a value by inverting the cumulative distribution
    local r::Float64 = rand(rng);
    local x_last = nothing;
    for x_i in variable_values(bn, X)
        r = r - Q[x_i];
        x_last = x_i;
        if (r < 0)
            return x_i;
        end
    end
    return x_last;
end

"""
    gibbs_ask(X::String, e::Dict, bn::AbstractBayesianNetwork, N::Int64; rng::AbstractRNG=RandomDeviceInstance)

Return an estimate of the probability distribution of variable 'X' by using the
Gibbs sampling algorithm (Fig. 14.16) on the given observed event 'e',
Bayesian network 'bn', and the total number of samples to generate 'N'.
"""
function gibbs_ask(X::String, e::Dict, bn::AbstractBayesianNetwork, N::Int64; rng::AbstractRNG=RandomDeviceInstance)
    if (N < 0)
        error("gibbs_ask(): ", N, " is not a valid number of samples!");
    end
    local counts::Dict = Dict(collect(Pair(x, 0.0) for x in variable_values(bn, X)));
    # an observed X is not among the nonevidence variables Z, so it keeps its observed value and
    # every count goes to that value
    local Z::AbstractVector = collect(k for k in bn.variables if (!haskey(e, k)));
    local state::Dict = Dict{Any, Any}(e);
    for Z_i in Z
        state[Z_i] = rand(rng, collect(variable_values(bn, Z_i)));
    end
    for j in 1:N
        for Z_i in Z
            state[Z_i] = markov_blanket_sample(Z_i, state, bn, rng=rng);
            counts[state[X]] = counts[state[X]] + 1;
        end
    end
    return ProbabilityDistribution(variable_name=X, frequencies=counts);
end

export hmm_sample, hmm_mixture, MAZE_HEADINGS, maze_cells, maze_free, maze_move, maze_hmm;

#=

    HiddenMarkovModel is a hidden Markov model with any number of states: transition_model[i][j]

    is P(X_t+1 = j | X_t = i), and the sensor model is either the pair of rows of a boolean

    evidence (sensor_model[1][i] = P(e = true | X = i), sensor_model[2][i] = P(e = false | X = i),

    as in the umbrella world) or a Dict that maps each evidence symbol to the vector of

    P(e | X = i). The prior is the distribution of X_0 (uniform by default), and 'states' names

    the states in the paths of viterbi() (true and false for two states, 1:n otherwise).

=#
struct HiddenMarkovModel
    transition_model::AbstractVector
    sensor_model::Union{AbstractVector, AbstractDict}
    prior::AbstractVector
    states::AbstractVector

    function HiddenMarkovModel(transition_model::AbstractVector, sensor_model::Union{AbstractVector, AbstractDict};
                                states::Union{Nothing, AbstractVector}=nothing)
        local n::Int64 = length(transition_model);
        return HiddenMarkovModel(transition_model, sensor_model, fill(1 / n, n), states=states);
    end

    function HiddenMarkovModel(transition_model::AbstractVector, sensor_model::Union{AbstractVector, AbstractDict}, prior::AbstractVector;
                                states::Union{Nothing, AbstractVector}=nothing)
        local n::Int64 = length(transition_model);
        return new(transition_model, sensor_model, prior,
                    (states === nothing) ? ((n == 2) ? [true, false] : collect(1:n)) : states);
    end
end

"""
    sensor_distribution(hmm::HiddenMarkovModel, ev)

Return the vector of P(ev | X = i) over the states: for boolean evidence the first row of the
sensor model when 'ev' is true and the second otherwise, for a Dict sensor model its entry 'ev'.
"""
function sensor_distribution(hmm::HiddenMarkovModel, ev)
    if (hmm.sensor_model isa AbstractDict)
        return hmm.sensor_model[ev];
    elseif (ev)
        return hmm.sensor_model[1];
    else
        return hmm.sensor_model[2];
    end
end

function backward(hmm::HiddenMarkovModel, b::AbstractVector, ev)
    local prediction::AbstractVector = sensor_distribution(hmm, ev) .* b;
    # b_k(i) = sum_j P(X_k+1 = j | X_k = i) P(e_k+1 | X_k+1 = j) b_k+1(j)
    return normalize_probability_distribution([sum(hmm.transition_model[i] .* prediction) for i in 1:length(prediction)]);
end

function backward(hmm::HiddenMarkovModel, b::AbstractVector)    # evidence at step 0
    return backward(hmm, b, false);
end

"""
    forward(hmm::HiddenMarkovModel, fv::AbstractVector, ev)

Return the next forward message (Fig. 15.4): the message 'fv' projected through the transition
model, weighted by the sensor distribution of the evidence 'ev' and normalized.
"""
function forward(hmm::HiddenMarkovModel, fv::AbstractVector, ev)
    local prediction::AbstractVector = sum(fv[i] .* hmm.transition_model[i] for i in 1:length(fv));
    return normalize_probability_distribution(sensor_distribution(hmm, ev) .* prediction);
end

"""
    forward_backward(hmm::HiddenMarkovModel, ev::AbstractVector, prior::AbstractVector)

Return the smoothed estimates for the steps 1, ..., t given a sequence of t observations
'ev' and the prior distribution on the initial state 'prior' by using the forward-backward
algorithm (Fig. 15.4); with no observations the vector is empty.
"""
function forward_backward(hmm::HiddenMarkovModel, ev::AbstractVector, prior::AbstractVector)
    local t::Int64 = length(ev);
    local n::Int64 = length(prior);
    local fv::AbstractVector = collect(zeros(n) for i in 1:(t + 1));
    local b::AbstractVector = ones(n);
    # The variable 'bv' contains all of the generated backward messages.
    # 'bv' is not required for this algorithm to run.
    local bv::AbstractVector = [b];
    local sv::AbstractVector = collect(zeros(n) for i in 1:(t + 1));

    fv[1] = prior;
    for i in 2:(t + 1)
        fv[i] = forward(hmm, fv[i - 1], ev[i - 1]);
    end
    for i in reverse(1:(t + 1))
        sv[i] = normalize_probability_distribution(fv[i] .* b);
        if ((i - 1) > 0)
            b = backward(hmm, b, ev[i - 1]);
        else
            b = ones(n);
        end
        push!(bv, b);
    end
    # sv[1] is the estimate of the initial state, which the figure does not return
    return sv[2:end];
end

"""
    forward_likelihood(hmm::HiddenMarkovModel, ev::AbstractVector)

Return the likelihood P(e_1:t) of the evidence sequence 'ev' under 'hmm' (section 14.2.1), by the
forward recursion without the normalization: the message l_1:t(x_t) = P(x_t, e_1:t) follows
l_1:t+1 = P(e_t+1 | X_t+1) sum_x_t P(X_t+1 | x_t) l_1:t(x_t), starting from the prior of X_0, and
the likelihood is the sum of the entries of the last message (1 when 'ev' is empty). With the
umbrella world of Fig. 14.2 and the prior <0.5, 0.5>, P(u_1) = 0.5 * 0.9 + 0.5 * 0.2 = 0.55.
"""
function forward_likelihood(hmm::HiddenMarkovModel, ev::AbstractVector)
    local message::AbstractVector = Float64.(hmm.prior);
    for e in ev
        message = sensor_distribution(hmm, e) .* sum(message[i] .* hmm.transition_model[i] for i in 1:length(message));
    end
    return sum(message);
end

# draw an index with the probabilities 'weights' (not necessarily normalized) from one rand(rng)
function draw_index(rng::AbstractRNG, weights::AbstractVector)
    local r::Float64 = rand(rng) * sum(weights);
    local total::Float64 = 0.0;
    for (i, w) in enumerate(weights)
        total = total + w;
        if ((r < total) && (w > 0))
            return i;
        end
    end
    return findlast(w -> w > 0, weights);
end

"""
    hmm_sample(hmm::HiddenMarkovModel, steps::Int64; rng::AbstractRNG=RandomDeviceInstance, prior=nothing)

Sample a run of the HMM: X_0 from the prior (or from the given distribution 'prior' over
hmm.states), then for t = 1..steps a transition and an evidence symbol drawn from the Dict
sensor model, whose symbols are taken in sorted order. Return the states X_1..X_steps and the
evidence e_1..e_steps.
"""
function hmm_sample(hmm::HiddenMarkovModel, steps::Int64; rng::AbstractRNG=RandomDeviceInstance,
                    prior::Union{Nothing, AbstractVector}=nothing)
    local symbols::AbstractVector = sort(collect(keys(hmm.sensor_model)));
    local i::Int64 = draw_index(rng, (prior === nothing) ? hmm.prior : prior);
    local states::AbstractVector = similar(hmm.states, 0);
    local evidence::AbstractVector = similar(symbols, 0);
    for t in 1:steps
        i = draw_index(rng, hmm.transition_model[i]);
        push!(states, hmm.states[i]);
        push!(evidence, symbols[draw_index(rng, [hmm.sensor_model[e][i] for e in symbols])]);
    end
    return states, evidence;
end

"""
    hmm_mixture(hmms::AbstractVector; weights=nothing)

Return the HMM of a process that follows one of the HMMs 'hmms', chosen at the start with the
probabilities 'weights' (uniform by default) and kept for ever (Exercise 15.9): its states are
the pairs (k, state of hmms[k]), its transition model is block diagonal, and its filtered
distribution, summed over each block, is the posterior of each model. The HMMs must have Dict
sensor models.
"""
function hmm_mixture(hmms::AbstractVector; weights::Union{Nothing, AbstractVector}=nothing)
    local w::AbstractVector = (weights === nothing) ? fill(1 / length(hmms), length(hmms)) : weights;
    local sizes::Vector{Int64} = [length(h.transition_model) for h in hmms];
    local n::Int64 = sum(sizes);
    local offsets::Vector{Int64} = cumsum(vcat([0], sizes[1:(end - 1)]));
    local transition::AbstractVector = [zeros(n) for i in 1:n];
    for (h, o, m) in zip(hmms, offsets, sizes)
        for i in 1:m
            transition[o + i][(o + 1):(o + m)] = h.transition_model[i];
        end
    end
    local symbols::AbstractVector = unique(vcat([collect(keys(h.sensor_model)) for h in hmms]...));
    local sensor::Dict = Dict(e => vcat([haskey(h.sensor_model, e) ? Float64.(h.sensor_model[e]) : zeros(m)
                                        for (h, m) in zip(hmms, sizes)]...) for e in symbols);
    local prior::Vector{Float64} = vcat([w_k .* h.prior for (h, w_k) in zip(hmms, w)]...);
    local states::AbstractVector = [(k, s) for (k, h) in enumerate(hmms) for s in h.states];
    return HiddenMarkovModel(transition, sensor, prior, states=states);
end

#=

    The vacuum robot of Section 15.3.2 in a maze: the maze is a vector of strings where '#' is

    a wall, a cell is (row, column) with 1-based indices, north is up, and the sensor reports a

    wall bit for each heading of MAZE_HEADINGS, in that order.

=#
const MAZE_HEADINGS = ["N" => (-1, 0), "S" => (1, 0), "W" => (0, -1), "E" => (0, 1)];

"""
    maze_cells(maze::AbstractVector)

Return the free squares of the maze, row by row.
"""
function maze_cells(maze::AbstractVector)
    return [(r, c) for r in 1:length(maze) for c in 1:length(maze[r]) if (maze[r][c] != '#')];
end

"""
    maze_move(cell::Tuple, heading::String)

Return the square next to 'cell' in the direction of 'heading'.
"""
function maze_move(cell::Tuple, heading::String)
    local (dr, dc) = Dict(MAZE_HEADINGS)[heading];
    return (cell[1] + dr, cell[2] + dc);
end

"""
    maze_free(maze::AbstractVector, cell::Tuple, heading::String)

Return whether the square next to 'cell' in the direction of 'heading' is free.
"""
function maze_free(maze::AbstractVector, cell::Tuple, heading::String)
    local (r, c) = maze_move(cell, heading);
    return (1 <= r <= length(maze)) && (1 <= c <= length(maze[r])) && (maze[r][c] != '#');
end

"""
    maze_hmm(maze::AbstractVector, epsilon::Float64; policy::String="random", bias::Float64=0.0)

Return the localization HMM of the vacuum robot in the maze (Section 15.3.2): the sensor reports
a wall bit for each heading (N, S, W, E), each wrong with probability 'epsilon', and the
transition model follows the policy of the robot: "random", a move to a neighboring square
chosen uniformly, as in the book; "southeast" (Exercise 15.7), with probability 'bias' a move to
the south or east neighbors if there are any, and otherwise a random move; "bump" (Exercise
15.8), going straight as long as it can and taking a new heading at random among the free ones
when it meets an obstacle, with the states (cell, heading). The prior is uniform.
"""
function maze_hmm(maze::AbstractVector, epsilon::Float64; policy::String="random", bias::Float64=0.0)
    local cells::AbstractVector = maze_cells(maze);
    local headings::Vector{String} = [h for (h, d) in MAZE_HEADINGS];
    local states::AbstractVector = (policy == "bump") ? [(cell, h) for cell in cells for h in headings] : cells;
    local index::Dict = Dict(s => i for (i, s) in enumerate(states));
    local transition::AbstractVector = [zeros(length(states)) for s in states];
    local cell_of(s) = (policy == "bump") ? s[1] : s;
    for s in states
        local cell = cell_of(s);
        local free::Vector{String} = [h for h in headings if maze_free(maze, cell, h)];
        if (policy == "bump")
            local moves = (s[2] in free) ? [s[2] => 1.0] : [h => 1 / length(free) for h in free];
            for (h, p) in moves
                transition[index[s]][index[(maze_move(cell, h), h)]] += p;
            end
            continue;
        end
        local moves = [h => 1 / length(free) for h in free];
        local southeast::Vector{String} = [h for h in free if (h in ("S", "E"))];
        if ((policy == "southeast") && !isempty(southeast))
            moves = [h => (1 - bias) / length(free) + ((h in southeast) ? bias / length(southeast) : 0.0) for h in free];
        end
        for (h, p) in moves
            transition[index[s]][index[maze_move(cell, h)]] += p;
        end
    end
    local walls::AbstractVector = [Tuple(!maze_free(maze, cell_of(s), h) for h in headings) for s in states];
    local sensor::Dict = Dict{NTuple{4, Bool}, Vector{Float64}}();
    for bits in Iterators.product((true, false), (true, false), (true, false), (true, false))
        local errors = [count(bits[k] != w[k] for k in 1:4) for w in walls];
        sensor[bits] = [epsilon^d * (1 - epsilon)^(4 - d) for d in errors];
    end
    return HiddenMarkovModel(transition, sensor, states=states);
end

"""
    fixed_lag_smoothing(e_t::Bool, hmm::HiddenMarkovModel, d::Int64, ev::AbstractVector)

Use the online smoothing algorithm (Fig. 15.6) given the evidence 'e_t' and number of steps
to lag for smoothing 'd'. Return a smoothed estimate or 'nothing' if no new time steps were found.
"""
function fixed_lag_smoothing(e_t::Bool, hmm::HiddenMarkovModel, d::Int64, ev::AbstractVector; t::Int64=1)
    local T::Array{Float64, 2} = transpose(reduce(hcat, hmm.transition_model));
    local f::Array{Float64, 2} = reshape(hmm.prior, (1, length(hmm.prior)));
    local B::Array{Float64, 2} = [1.0 0.0; 0.0 1.0];
    local evidence::AbstractVector = [];

    push!(evidence, e_t);
    local O_t::Array{Float64, 2} = Array{Float64, 2}(Diagonal(sensor_distribution(hmm, e_t)));
    if (t > d)
        f = reshape(forward(hmm, vec(f), e_t), (1, length(f)));
        local O_t_minus_d::Array{Float64, 2} = Array{Float64, 2}(Diagonal(sensor_distribution(hmm, ev[t - d])));
        B = inv(O_t_minus_d) * inv(T) * B * T * O_t;
    else
        B = B * T * O_t;
    end
    t = t + 1;

    if (t > d)
        return normalize_probability_distribution(vec(f * B));
    else
        return nothing;
    end
end

"""
    particle_filtering(e::Bool, N::Int64, hmm::HiddenMarkovModel; rng::AbstractRNG=RandomDeviceInstance)

Return a set of samples for the next time step for 2 states variables on
the incoming evidence 'e' and the total number of samples to generate by
using the particle filtering algorithm (Fig. 15.7).
"""
function particle_filtering(e::Bool, N::Int64, hmm::HiddenMarkovModel; rng::AbstractRNG=RandomDeviceInstance)
    local distribution::Array{Float64, 1} = [0.5, 0.5];
    local w::Array{Float64, 1} = zeros(N);

    # Step 1
    distribution = ((distribution[1] .* hmm.transition_model[1]) .+ (distribution[2] .* hmm.transition_model[2]));
    s = [];
    for i in 1:N
        if (rand(rng) < distribution[1])
            push!(s, "A");
        else
            push!(s, "B");
        end
    end

    # Step 2
    for i in 1:N
        if (s[i] == "A")
            w[i] = sensor_distribution(hmm, e)[1] * distribution[1];
        elseif (s[i] == "B")
            w[i] = sensor_distribution(hmm, e)[2] * distribution[2];
        end
    end
    w = normalize_probability_distribution(w);

    # Step 3
    s = weighted_sample_with_replacement(s, w, N, rng=rng);

    return s;
end

#=

    MonteCarloLocalizationMap is a 2D map of the environment.

    The indices of empty cells in the environment are collected during initialization.

=#
struct MonteCarloLocalizationMap
    map::AbstractMatrix
    empty::AbstractVector
    rng::Union{Nothing, MersenneTwister}

    function MonteCarloLocalizationMap(m::AbstractMatrix; rng::Union{Nothing, MersenneTwister}=nothing)
        local mclm::MonteCarloLocalizationMap = new(m, [], rng);
        for i in 1:size(m)[1]
            for j in 1:size(m)[2]
                if (m[i, j] == 0)
                    push!(mclm.empty, (i, j));
                end
            end
        end
        return mclm;
    end
end

"""
    sample(mclm::MonteCarloLocalizationMap)

Return a random kinematic state in the given map 'mclm'. 
"""
function sample(mclm::MonteCarloLocalizationMap)
    local position::Tuple;
    local orientation::Int64;
    if (mclm.rng === nothing)
        position = rand(RandomDeviceInstance, mclm.empty);
        orientation = rand(RandomDeviceInstance, collect(1:4));
    else
        position = rand(mclm.rng, mclm.empty);
        orientation = rand(mclm.rng, collect(1:4));
    end
    local kinematic_state::Tuple = (position..., orientation);
    return kinematic_state;
end

"""
    ray_cast(mclm::MonteCarloLocalizationMap, sensor_num::Int64, kinematic_state::Tuple)

Return the distance to the nearest obstacle or map boundary in the direction of the given sensor 'sensor_num'.
"""
function ray_cast(mclm::MonteCarloLocalizationMap, sensor_num::Int64, kinematic_state::Tuple)
    local position::Tuple = kinematic_state[1:2];
    local orientation::Int64 = kinematic_state[3];
    local delta::Tuple = ((Int64(sensor_num % 2 == 0) * (sensor_num - 1)), (Int64(sensor_num % 2 == 1) * (2 - sensor_num)));
    for i in 1:orientation
        delta = (delta[2], -delta[1]);
    end
    local range_count::Int64 = 0;
    while ((0 < position[1] <= size(mclm.map)[1]) && (0 < position[2] <= size(mclm.map)[2]) && (mclm.map[position[1], position[2]] == 0))
        position = (position[1] + delta[1], position[2] + delta[2]);
        range_count = range_count + 1;
    end
    return range_count;
end

"""
    monte_carlo_localization(a::Dict, z::Tuple, N::Int64, motion_model_sample::Function, sensor_model::Function, m::MonteCarloLocalizationMap)
    monte_carlo_localization(a::Dict, z::Tuple, N::Int64, motion_model_sample::Function, sensor_model::Function, m::MonteCarloLocalizationMap, S::AbstractVector)

Return an array of samples for the next time step by using a Monte Carlo localization algorithm (Fig. 25.9) on the given robot velocities 'a',
the range sensor scans 'z', the number of weights and samples to use in the update cycle 'N', the sample function of the motion model
(P(X' | X, v, w)) 'motion_model_sample', the range sensor noise model (P(z | z*)) 'sensor_model', and the 2D map of the environment 'm'.

If an array of samples for the next time step 'S' is given as an argument, the function skips the initialization process and runs the update
cycle on the given samples from 'S'.
"""
function monte_carlo_localization(a::Dict, z, N::Int64, motion_model_sample::Function, sensor_model::Function, m; rng::AbstractRNG=RandomDeviceInstance)
    local M::Int64 = length(z);
    local S_prime::AbstractVector = Array{Any, 1}(fill(nothing, N));
    # The local variable 'W' is unused after being defined as a vector of weights of size N.
    local W_prime::AbstractVector = Array{Any, 1}(fill(nothing, N));
    local v = a["v"];
    # an integral angular velocity stays an integer, as the discrete map needs
    local w = (a["w"] isa Real && isinteger(a["w"])) ? Int64(a["w"]) : a["w"];

    # /* initialization phase */
    local S::AbstractVector = collect(sample(m) for i in 1:N);  # In this method, S is not given as an argument.

    # /* update cycle */
    for i in 1:N
        S_prime[i] = motion_model_sample(S[i], v, w);
        W_prime[i] = 1.0;
        for j in 1:M
            local z_prime = ray_cast(m, (j - 1), S_prime[i]);
            W_prime[i] = W_prime[i] * sensor_model(z[j], z_prime);
        end
    end

    if (all(iszero, W_prime))
        # every pose is ruled out by the scan, so WEIGHTED-SAMPLE-WITH-REPLACEMENT is undefined
        # (Fig. 25.9): the robot is lost and the moved particles are resampled uniformly
        fill!(W_prime, 1.0);
    end
    S = weighted_sample_with_replacement(S_prime, W_prime, N, rng=rng);
    return S;
end

function monte_carlo_localization(a::Dict, z, N::Int64, motion_model_sample::Function, sensor_model::Function, m, S::AbstractVector; rng::AbstractRNG=RandomDeviceInstance)
    local M::Int64 = length(z);
    local S_prime::AbstractVector = Array{Any, 1}(fill(nothing, N));
    # The local variable 'W' is unused after being defined as a vector of weights of size N.
    local W_prime::AbstractVector = Array{Any, 1}(fill(nothing, N));
    local v = a["v"];
    # an integral angular velocity stays an integer, as the discrete map needs
    local w = (a["w"] isa Real && isinteger(a["w"])) ? Int64(a["w"]) : a["w"];

    # /* initialization phase */
    # In this method, S is given as an argument.

    # /* update cycle */
    for i in 1:N
        S_prime[i] = motion_model_sample(S[i], v, w);
        W_prime[i] = 1.0;
        for j in 1:M
            local z_prime = ray_cast(m, (j - 1), S_prime[i]);
            W_prime[i] = W_prime[i] * sensor_model(z[j], z_prime);
        end
    end

    if (all(iszero, W_prime))
        # every pose is ruled out by the scan, so WEIGHTED-SAMPLE-WITH-REPLACEMENT is undefined
        # (Fig. 25.9): the robot is lost and the moved particles are resampled uniformly
        fill!(W_prime, 1.0);
    end
    S = weighted_sample_with_replacement(S_prime, W_prime, N, rng=rng);
    return S;
end


"""
    gen_possible_events(variables::AbstractVector, P::JointProbabilityDistribution)

Return all the events (Dicts) that assign a value of 'P' to each of the given variables.
"""
function gen_possible_events(variables::AbstractVector, P::JointProbabilityDistribution)
    local events = Dict[];
    local backtrack;
    backtrack = function(vars::AbstractVector, event::Dict)
        if (isempty(vars))
            push!(events, event);
            return;
        end
        for value in values(P, first(vars))
            backtrack(vars[2:end], extend(event, first(vars), value));
        end
    end
    backtrack(collect(variables), Dict());
    return events;
end

"""
    is_independent(variables::AbstractVector, P::JointProbabilityDistribution)

Return whether the given variables are mutually independent in the joint distribution 'P'
(section 12.4), i.e., whether the distribution of each one does not change given any values of the others.
"""
function is_independent(variables::AbstractVector, P::JointProbabilityDistribution; epsilon::Float64=1e-09)
    for var in variables
        local others = [v for v in variables if (v != var)];
        local distribution = enumerate_joint_ask(var, Dict(), P);
        for e in gen_possible_events(others, P)
            local conditional = enumerate_joint_ask(var, e, P);
            if (any(abs(conditional[k] - distribution[k]) > epsilon for k in values(P, var)))
                return false;
            end
        end
    end
    return true;
end

"""
    gaussian_probability(parameters::Dict, event::Dict, value::Real)

Return the density at 'value' of a linear Gaussian node (section 13.2.3) whose continuous parents
take the values in 'event': the mean is b + sum(a[k] * event[k]) and the deviation is sigma.
"""
function gaussian_probability(parameters::Dict, event::Dict, value::Real)
    local mu = parameters["b"] + sum((parameters["a"][k] * v for (k, v) in event), init=0.0);
    local sigma = parameters["sigma"];
    return 1 / (sigma * sqrt(2 * pi)) * exp(-0.5 * ((value - mu) / sigma)^2);
end

"""
    logistic_probability(parameters::Dict, event::Dict, value::Bool)

Return the probability that a boolean node with continuous parents takes the value 'value', by
the logistic (soft threshold) function of the parents' values in 'event' (section 13.2.3).
"""
function logistic_probability(parameters::Dict, event::Dict, value::Bool)
    local buff::Float64 = prod(((v - parameters["mu"]) / parameters["sigma"] for (_, v) in event), init=1.0);
    local p = 1 - 1 / (1 + exp(-4 / sqrt(2 * pi) * buff));
    return value ? p : 1 - p;
end

#=

    ContinuousBayesianNetworkNode is a node of a hybrid Bayesian network (section 13.2.3): its

    discrete parents 'd_parents' select the parameters in 'parameters', with which a continuous

    ("c") node has a linear Gaussian density, and a discrete ("d") node a logistic probability,

    of the values of the continuous parents 'c_parents'.

=#
struct ContinuousBayesianNetworkNode
    variable::String
    d_parents::Array{String, 1}
    c_parents::Array{String, 1}
    parents::Array{String, 1}
    parameters::Dict
    node_type::String
    children::AbstractVector

    function ContinuousBayesianNetworkNode(name::String, d_parents::String, c_parents::String, parameters::Dict, node_type::String)
        local d = map(String, split(d_parents));
        local c = map(String, split(c_parents));
        return new(name, d, c, vcat(d, c), parameters, node_type, []);
    end
end

"""
    continuous_probability(node::ContinuousBayesianNetworkNode, value, c_event::Dict, d_event::Dict)

Return the probability (density) of 'value' given the values of the continuous parents in
'c_event' and of the discrete parents in 'd_event'.
"""
function continuous_probability(node::ContinuousBayesianNetworkNode, value, c_event::Dict, d_event::Dict)
    local d_values = event_values(d_event, node.d_parents);
    local parameters = node.parameters[(length(d_values) == 1) ? first(d_values) : d_values];
    if (node.node_type == "c")
        return gaussian_probability(parameters, c_event, value);
    else
        return logistic_probability(parameters, c_event, value);
    end
end

#=

    DecisionNetwork is a decision network (section 15.5) wrapping the Bayesian network 'bn' of its

    chance nodes, with the decision 'action', the inference method 'infer' (e.g., enumeration_ask)

    and the utility function 'utility(action, state)'.

=#
struct DecisionNetwork
    bn::AbstractBayesianNetwork
    action::Any
    infer::Function
    utility::Function
end

best_action(dn::DecisionNetwork) = dn.action;

get_utility(dn::DecisionNetwork, action, state) = dn.utility(action, state);

"""
    get_expected_utility(dn::DecisionNetwork, action, evidence::Dict)

Return the expected utility of the action given the evidence, by inferring the distribution of
the outcome variable 'action' in the network.
"""
function get_expected_utility(dn::DecisionNetwork, action, evidence::Dict)
    local distribution = dn.infer(action, evidence, dn.bn);
    return sum((p * get_utility(dn, action, outcome) for (outcome, p) in distribution.probabilities), init=0.0);
end

"""
    viterbi(hmm::HiddenMarkovModel, ev::AbstractVector)

Return the most likely sequence of hmm.states (true for the first of two states) given the
observations 'ev' of the hidden Markov model, and the probabilities m_1:t of the best paths that
end in them, divided by P(e_1) since the recursion starts from forward(prior, e_1), by the Viterbi
algorithm (Equation 14.11).
"""
function viterbi(hmm::HiddenMarkovModel, ev::AbstractVector)
    local t::Int64 = length(ev);
    local n::Int64 = length(hmm.transition_model);
    if (t == 0)
        # the most likely sequence of no states is the empty one
        return similar(hmm.states, 0), Float64[];
    end
    local m = Vector{Vector{Float64}}(undef, t);
    # the recursion starts with m_1 = forward(P(X_0), e_1)
    m[1] = forward(hmm, hmm.prior, ev[1]);
    # the maximizing predecessors
    local backtracking = Vector{Vector{Int64}}();
    for i in 2:t
        # candidates[j][k] is the probability of the best path that reaches state j from state k
        local candidates = [[hmm.transition_model[k][j] * m[i - 1][k] for k in 1:n] for j in 1:n];
        m[i] = sensor_distribution(hmm, ev[i]) .* [maximum(c) for c in candidates];
        push!(backtracking, [argmax(c) for c in candidates]);
    end
    local ml_probabilities = zeros(Float64, t);
    local ml_indices = zeros(Int64, t);
    # the most likely sequence is built backwards from the final state with the largest probability
    local i_max::Int64 = argmax(m[t]);
    for i in t:-1:1
        ml_probabilities[i] = m[i][i_max];
        ml_indices[i] = i_max;
        if (i > 1)
            i_max = backtracking[i - 1][i_max];
        end
    end
    return [hmm.states[i] for i in ml_indices], ml_probabilities;
end

"""
    baum_welch(hmm::HiddenMarkovModel, observations::AbstractVector; iterations::Int64=100)

Return the hidden Markov model learned from the boolean observations by the Baum-Welch algorithm
(section 20.3.3), the EM algorithm that starts from the parameters of 'hmm' and alternates a
scaled forward-backward pass, which computes the smoothed marginals of the states and of the
transitions (E-step), with the re-estimation of the prior, transition and sensor models from
the expected counts (M-step). A single observation has no transition to count, so the transition
model is kept, and no observations leave the whole model unchanged.
"""
function baum_welch(hmm::HiddenMarkovModel, observations::AbstractVector; iterations::Int64=100)
    local A::Matrix{Float64} = permutedims(reduce(hcat, hmm.transition_model));
    local prior::Vector{Float64} = collect(Float64, hmm.prior);
    # sensor[1, :] = P(e = true | state), sensor[2, :] = P(e = false | state)
    local sensor::Matrix{Float64} = permutedims(reduce(hcat, hmm.sensor_model));
    local obs = collect(Bool, observations);
    local n, t_max = length(prior), length(obs);
    if (t_max == 0)
        # no observations give no expected counts: the model is left as it is
        return HiddenMarkovModel([A[i, :] for i in 1:n], [sensor[1, :], sensor[2, :]], prior);
    end
    for _ in 1:iterations
        local B = permutedims(reduce(hcat, [e ? sensor[1, :] : sensor[2, :] for e in obs]));
        # E-step: the scaled forward (alpha) and backward (beta) messages
        local alpha, c = zeros(t_max, n), zeros(t_max);
        alpha[1, :] = prior .* B[1, :];
        c[1] = sum(alpha[1, :]);
        alpha[1, :] ./= c[1];
        for t in 2:t_max
            alpha[t, :] = B[t, :] .* vec(permutedims(alpha[t - 1, :]) * A);
            c[t] = sum(alpha[t, :]);
            alpha[t, :] ./= c[t];
        end
        local beta = zeros(t_max, n);
        beta[t_max, :] .= 1.0;
        for t in (t_max - 1):-1:1
            beta[t, :] = (A * (B[t + 1, :] .* beta[t + 1, :])) ./ c[t + 1];
        end
        local gamma = alpha .* beta;
        gamma ./= sum(gamma, dims=2);
        local xi = zeros(t_max - 1, n, n);
        for t in 1:(t_max - 1)
            xi[t, :, :] = alpha[t, :] .* A .* permutedims(B[t + 1, :] .* beta[t + 1, :]);
            xi[t, :, :] ./= sum(xi[t, :, :]);
        end
        # M-step: re-estimate the parameters from the expected counts
        prior = gamma[1, :];
        if (t_max > 1)
            # a single observation has no transition, so the transition model is kept
            A = dropdims(sum(xi, dims=1), dims=1) ./ vec(sum(gamma[1:(t_max - 1), :], dims=1));
        end
        local p_true = vec(sum(gamma[obs, :], dims=1)) ./ vec(sum(gamma, dims=1));
        sensor = permutedims(hcat(p_true, 1 .- p_true));
    end
    return HiddenMarkovModel([A[i, :] for i in 1:n], [sensor[1, :], sensor[2, :]], prior);
end

#=

    KalmanFilter is the Kalman filter (section 14.4) of the linear Gaussian model

        x_{t+1} = F x_t + noise, with covariance Sigma_x (the transition model),

        z_t = H x_t + noise, with covariance Sigma_z (the sensor model),

    whose forward message stays Gaussian, i.e., a mean vector and a covariance matrix.

=#
struct KalmanFilter
    F::Matrix{Float64}
    H::Matrix{Float64}
    Sigma_x::Matrix{Float64}
    Sigma_z::Matrix{Float64}

    function KalmanFilter(transition_model, sensor_model, transition_noise, sensor_noise)
        # a number is a 1x1 matrix and a vector a row, as numpy.atleast_2d does
        local as_matrix = (x -> (x isa Number) ? fill(Float64(x), 1, 1) :
                                (x isa AbstractVector) ? Matrix{Float64}(reshape(x, 1, :)) : Matrix{Float64}(x));
        return new(as_matrix(transition_model), as_matrix(sensor_model), as_matrix(transition_noise), as_matrix(sensor_noise));
    end
end

"""
    predict(kf::KalmanFilter, mean::AbstractVector, cov::AbstractMatrix)

Return the mean and covariance of the Gaussian estimate projected one step forward.
"""
function predict(kf::KalmanFilter, mean::AbstractVector, cov::AbstractMatrix)
    return kf.F * mean, kf.F * cov * transpose(kf.F) + kf.Sigma_x;
end

"""
    update(kf::KalmanFilter, mean::AbstractVector, cov::AbstractMatrix, z)

Return the mean and covariance of the predicted Gaussian estimate conditioned on the observation
'z', with the Kalman gain of Equation 14.21.
"""
function update(kf::KalmanFilter, mean::AbstractVector, cov::AbstractMatrix, z)
    local K = cov * transpose(kf.H) * inv(kf.H * cov * transpose(kf.H) + kf.Sigma_z);
    local zv = (z isa Number) ? [Float64(z)] : collect(Float64, z);
    return mean + K * (zv - kf.H * mean), (Matrix{Float64}(I, size(cov)...) - K * kf.H) * cov;
end

"""
    filter(kf::KalmanFilter, mean::AbstractVector, cov::AbstractMatrix, z)

Return the Gaussian estimate after one prediction and the update with the observation 'z'.
"""
function filter(kf::KalmanFilter, mean::AbstractVector, cov::AbstractMatrix, z)
    local m, c = predict(kf, mean, cov);
    return update(kf, m, c, z);
end

"""
    kalman_filter(kf::KalmanFilter, mean0, cov0, observations::AbstractVector)

Run the Kalman filter on the observations from the Gaussian prior N(mean0, cov0) and return the
array of the filtered (mean, covariance) estimates, one per observation (section 14.4).
"""
function kalman_filter(kf::KalmanFilter, mean0, cov0, observations::AbstractVector)
    local mean = (mean0 isa Number) ? [Float64(mean0)] : collect(Float64, mean0);
    local cov = (cov0 isa Number) ? fill(Float64(cov0), 1, 1) : Matrix{Float64}(cov0);
    local estimates = Tuple{Vector{Float64}, Matrix{Float64}}[];
    for z in observations
        mean, cov = filter(kf, mean, cov, z);
        push!(estimates, (mean, cov));
    end
    return estimates;
end

#=

    DynamicBayesianNetwork is a dynamic Bayesian network (section 14.5) of a stationary first-order

    Markov process, given by the node specifications of the state variables at slice 0 ('prior'),

    of the state variables at a slice given the previous one ('transition', where the parent

    '<var>_prev' is the variable <var> at the previous slice) and of the evidence variables at a

    slice ('sensors'). It is unrolled into a BayesianNetwork over the slices 0 to t.

=#
struct DynamicBayesianNetwork
    prior::AbstractVector
    transition::AbstractVector
    sensors::AbstractVector
end

function rename_slice_parents(parents::String, t::Int64, t_prev::Int64)
    return [endswith(p, "_prev") ? string(p[1:(end - 5)], "_", t_prev) : string(p, "_", t) for p in split(parents)];
end

"""
    unroll(dbn::DynamicBayesianNetwork, steps::Int64)

Return the BayesianNetwork over the slices 0 to 'steps', with the evidence at the slices 1 to 'steps'.
"""
function unroll(dbn::DynamicBayesianNetwork, steps::Int64)
    local specs = Any[(string(var, "_0"), rename_slice_parents(parents, 0, 0), cpt) for (var, parents, cpt) in dbn.prior];
    for t in 1:steps
        for (var, parents, cpt) in vcat(dbn.transition, dbn.sensors)
            push!(specs, (string(var, "_", t), rename_slice_parents(parents, t, t - 1), cpt));
        end
    end
    return BayesianNetwork(specs);
end

"""
    filter(dbn::DynamicBayesianNetwork, evidence::AbstractVector, query::String; infer::Function=elimination_ask)

Return the distribution of the state variable 'query' at the last slice given the evidence, an
array of Dicts of the observed values at the slices 1, 2, ..., by exact inference on the unrolled network.
"""
function filter(dbn::DynamicBayesianNetwork, evidence::AbstractVector, query::String; infer::Function=elimination_ask)
    local steps = length(evidence);
    local e = Dict(string(var, "_", t)=>val for (t, obs) in enumerate(evidence) for (var, val) in obs);
    return infer(string(query, "_", steps), e, unroll(dbn, steps));
end

#=

    ContinuousMonteCarloLocalizationMap is a continuous 2D map for the Monte Carlo localization

    (Fig. 25.10): the arena [0, width] x [0, height] holds rectangular obstacles (x0, y0, x1, y1),

    a kinematic state is (x, y, heading) and the range sensors at the angles 'sensors' (relative

    to the heading) return the distance to the nearest wall.

=#
struct ContinuousMonteCarloLocalizationMap
    width::Float64
    height::Float64
    obstacles::Vector{NTuple{4, Float64}}
    sensors::Vector{Float64}
    segments::Vector{Tuple{Tuple{Float64, Float64}, Tuple{Float64, Float64}}}
    rng::AbstractRNG

    function ContinuousMonteCarloLocalizationMap(width::Real, height::Real; obstacles=(),
                                                sensors=(0, pi / 2, pi, 3 * pi / 2), rng::AbstractRNG=RandomDeviceInstance)
        local w, h = Float64(width), Float64(height);
        local obs = [NTuple{4, Float64}(o) for o in obstacles];
        local segments = [((0.0, 0.0), (w, 0.0)), ((w, 0.0), (w, h)), ((w, h), (0.0, h)), ((0.0, h), (0.0, 0.0))];
        for (x0, y0, x1, y1) in obs
            append!(segments, [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]);
        end
        return new(w, h, obs, collect(Float64, sensors), segments, rng);
    end
end

"""
    in_free_space(m::ContinuousMonteCarloLocalizationMap, x::Real, y::Real)

Return whether (x, y) is inside the arena and outside every obstacle.
"""
function in_free_space(m::ContinuousMonteCarloLocalizationMap, x::Real, y::Real)
    return (0 <= x <= m.width && 0 <= y <= m.height &&
            !any(x0 <= x <= x1 && y0 <= y <= y1 for (x0, y0, x1, y1) in m.obstacles));
end

function sample(m::ContinuousMonteCarloLocalizationMap)
    while (true)
        local x, y = rand(m.rng) * m.width, rand(m.rng) * m.height;
        if (in_free_space(m, x, y))
            return (x, y, rand(m.rng) * 2 * pi);
        end
    end
end

"""
    ray_cast(m::ContinuousMonteCarloLocalizationMap, sensor_num::Int64, kinematic_state::Tuple)

Return the distance from the robot to the nearest wall along the sensor 'sensor_num' (counted
from 0, as in monte_carlo_localization()), the smallest positive intersection of the ray with a wall.
"""
function ray_cast(m::ContinuousMonteCarloLocalizationMap, sensor_num::Int64, kinematic_state::Tuple)
    local x, y, heading = kinematic_state;
    local angle = heading + m.sensors[sensor_num + 1];
    local dx, dy = cos(angle), sin(angle);
    local nearest = Inf;
    for ((ax, ay), (bx, by)) in m.segments
        local ex, ey = bx - ax, by - ay;
        local denom = ex * (-dy) + ey * dx;
        if (abs(denom) < 1e-12)
            continue;   # the ray is parallel to the wall
        end
        local t = (ex * (y - ay) - ey * (x - ax)) / denom;      # the distance along the ray
        local u = ((x - ax) * (-dy) + (y - ay) * dx) / denom;   # the position along the wall
        if (t >= 0 && 0 <= u <= 1)
            nearest = min(nearest, t);
        end
    end
    return nearest;
end

export ProbabilisticWumpusAgentProgram, danger;

#=

    ProbabilisticWumpusAgentProgram is a hybrid wumpus agent (Exercise 13.31) that, when no

    unvisited square is provably safe, takes the risk with the least probability of death,

    computed as in section 13.6: the pits are independent a priori, each with probability

    pit_probability (except in [1, 1]), the wumpus is equally likely in every square but [1, 1],

    and the posterior of a pit sums the prior of the pit configurations of the frontier that agree

    with the breezes perceived, while that of the wumpus counts the squares that agree with the

    stenches. The logical part is that of OneCNFWumpusAgentProgram with the extra symbols, i.e.,

    everything that the percepts entail.

=#
mutable struct ProbabilisticWumpusAgentProgram <: AbstractOneCNFWumpusAgentProgram
    dimrow::Int64
    extra_symbols::Bool
    belief::Dict{Expression, Bool}
    location::Tuple{Int64, Int64}
    heading::Int64
    visited::Set{Tuple{Int64, Int64}}
    observations::Dict{Tuple{Int64, Int64}, Tuple{Bool, Bool}}
    risks::Vector{Any}
    plan::Vector{String}
    pit_probability::Float64

    function ProbabilisticWumpusAgentProgram(dimrow::Int64=4; pit_probability::Float64=0.2)
        return new(dimrow, true, Dict{Expression, Bool}(), (1, 1), 1, Set([(1, 1)]),
                    Dict{Tuple{Int64, Int64}, Tuple{Bool, Bool}}(), [], String[], pit_probability);
    end
end

"""
    danger(ap::ProbabilisticWumpusAgentProgram)

Return a Dict that maps every square to P(pit or wumpus) given the percepts.
"""
function danger(ap::ProbabilisticWumpusAgentProgram)
    local pits, models, wumpus_squares = wumpus_models(ap.dimrow, ap.belief);
    local p = ap.pit_probability;
    local weights = [prod((v ? p : 1 - p) for v in m; init=1.0) for m in models];
    local result = Dict{Tuple{Int64, Int64}, Float64}();
    for square in [(x, y) for x in 1:ap.dimrow for y in 1:ap.dimrow]
        local p_pit::Float64;
        local i = findfirst(==(square), pits);
        if (i !== nothing)
            p_pit = sum(w for (w, m) in zip(weights, models) if m[i]; init=0.0) / sum(weights);
        else
            local known = get(ap.belief, pit(square...), nothing);
            p_pit = (known === nothing) ? p : (known ? 1.0 : 0.0);
        end
        local p_wumpus = (square in wumpus_squares) ? 1 / length(wumpus_squares) : 0.0;
        result[square] = 1 - (1 - p_pit) * (1 - p_wumpus);
    end
    return result;
end

"""
    choose_risk(ap::ProbabilisticWumpusAgentProgram, candidates)

Return the square among the 'candidates' with the least probability of death.
"""
function choose_risk(ap::ProbabilisticWumpusAgentProgram, candidates::AbstractVector)
    local d = danger(ap);
    return candidates[argmin([d[s] for s in candidates])];
end
