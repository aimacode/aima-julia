
using DelimitedFiles
using Random
using LinearAlgebra

import Base: getindex, copy;

export euclidean_distance, mean_square_error, root_mean_square_error,
        mean_error, manhattan_distance, mean_boolean_error, hamming_distance, gaussian,
        DataSet, set_problem, attribute_index, check_dataset_fields,
        check_example, update_values, add_example, remove_examples, sanitize, summarize, copy,
        classes_to_numbers, split_values_by_classes, find_means_and_deviations,
        AbstractCountingProbabilityDistribution,
        CountingProbabilityDistribution, add, smooth_for_observation, getindex, top, sample,
        AbstractLearner, PluralityLearner, predict,
        AbstractNaiveBayesModel, NaiveBayesLearner, NaiveBayesSimpleModel,
        NaiveBayesDiscreteModel, NaiveBayesContinuousModel, NearestNeighborLearner,
        truncated_svd,
        AbstractDecisionTreeNode, DecisionLeafNode, DecisionForkNode, classify,
        DecisionTreeLearner, plurality_value, decision_tree_learning,
        RandomForest, data_bagging, feature_bagging,
        DecisionListLearner, decision_list_learning,
        NeuralNetworkUnit, NeuralNetworkLearner, neural_network,
        back_propagation_learning!, random_weights,
        PerceptronLearner, EnsembleLearner,
        weighted_mode, weighted_majority, AdaBoostLearner, adaboost!, weighted_replicate, learning_curve,
        partition_dataset, cross_validation, cross_validation_wrapper,
        RestaurantDataSet, SyntheticRestaurantDataSet,
        MajorityDataSet, ParityDataSet, XorDataSet, ContinuousXorDataSet,
        LinearRegressionLearner, LogisticLinearLearner, WeightedLearner,
        parse_csv, train_test_split, accuracy_score, r2_score, error_ratio, grade_learner,
        leave_one_out_cross_validation,
        linear_kernel, polynomial_kernel, rbf_kernel, svm_dual_smo,
        SVC, SVR, fit!, predict_score, MultiClassLearner,
        gaussian_mixture_em, naive_bayes_em;

function euclidean_distance(X::AbstractVector, Y::AbstractVector)
    return sqrt(sum(((x - y)^2) for (x, y) in zip(X, Y)));
end

function mean_square_error(X::AbstractVector, Y::AbstractVector)
    return mean(((x - y)^2) for (x, y) in zip(X, Y));
end

function root_mean_square_error(X::AbstractVector, Y::AbstractVector)
    return sqrt(mean_square_error(X, Y));
end

function mean_error(X::AbstractVector, Y::AbstractVector)
    return mean(abs(x - y) for (x, y) in zip(X, Y));
end

function manhattan_distance(X::AbstractVector, Y::AbstractVector)
    return sum(abs(x - y) for (x, y) in zip(X, Y));
end

function mean_boolean_error(X::AbstractVector, Y::AbstractVector)
    return mean((x != y) for (x, y) in zip(X, Y));
end

function hamming_distance(X::AbstractVector, Y::AbstractVector)
    return sum((x != y) for (x, y) in zip(X, Y));
end

"""
    gaussian(mean::Float64, standard_deviation::Float64, x::Number)

Return the probability density of the gaussian distribution for variable 'x' given
the mean 'mean' and standard deviation 'standard_deviation'.
"""
function gaussian(mean::Number, standard_deviation::Number, x::Number)
    return ((Float64(1)/(sqrt(2 * pi) * Float64(standard_deviation))) *
            (Base.MathConstants.e^(-0.5*((Float64(x) - Float64(mean))/Float64(standard_deviation))^2)));
end

#=

    DataSet is a data set used by machine learning algorithms.

=#
mutable struct DataSet
    name::String
    source::String
    examples::AbstractMatrix
    attributes::AbstractVector
    attributes_names::AbstractVector
    values::AbstractVector
    exclude::AbstractVector
    distance::Function
    inputs::AbstractVector
    target::Int64

    function DataSet(;name::String="", source::String="", attributes::Union{Nothing, AbstractVector}=nothing,
                    attributes_names::Union{Nothing, String, AbstractVector}=nothing,
                    examples::Union{Nothing, String, AbstractMatrix}=nothing,
                    values::Union{Nothing, AbstractVector}=nothing,
                    inputs::Union{Nothing, String, AbstractVector}=nothing, target::Union{Int64, String}=-1,
                    exclude::AbstractVector=[], distance::Function=mean_boolean_error)
        # Use a matrix instead of array of arrays
        local examples_array::AbstractMatrix;
        if (typeof(examples) <: String)
            examples_array = readdlm(examples, ',');
        elseif (typeof(examples) <: Nothing)
            # 'name'.csv must be in current directory.
            examples_array = readdlm(name*".csv", ',');
        else
            examples_array = examples;
        end
        examples_array = map((function(element)
                                if (typeof(element) <: AbstractString)
                                    return strip(element);
                                else
                                    return element;
                                end
                            end),
                            examples_array);
        local attributes_array::AbstractVector;
        if (typeof(attributes) <: Nothing)
            attributes_array = collect(1:getindex(size(examples_array), 2));
        else
            attributes_array = attributes;
        end
        local attributes_names_array::AbstractVector;
        if (typeof(attributes_names) <: String)
            attributes_names_array = map(String, split(attributes_names));
        elseif (!(typeof(attributes_names) <: Nothing) && (length(attributes_names) != 0))
            attributes_names_array = attributes_names;
        else
            attributes_names_array = attributes_array;
        end
        local values_is_set::Bool;
        local new_values::AbstractVector;
        if (typeof(values) <: Nothing)
            values_is_set = false;
            new_values = [];
        else
            values_is_set = true;
            new_values = values;
        end

        # Construct new DataSet without 'inputs' and 'target' fields.
        local ds::DataSet = new(name, source, examples_array, attributes_array, attributes_names_array,
                                new_values, exclude, distance);

        # Set 'inputs' and 'target' fields of newly constructed DataSet.
        set_problem(ds, target, inputs, exclude);
        check_dataset_fields(ds, values_is_set);

        return ds;
    end

    function DataSet(name::String,
                    source::String,
                    examples::AbstractMatrix,
                    attributes::AbstractVector,
                    attributes_names::AbstractVector,
                    values::AbstractVector,
                    exclude::AbstractVector,
                    distance::Function,
                    inputs::AbstractVector,
                    target::Int64)
        return new(name, source, examples, attributes, attributes_names, values, exclude, distance, inputs, target);
    end
end

function set_problem(ds::DataSet, target::Int64, inputs::Nothing, exclude::AbstractVector)
    ds.target = attribute_index(ds, target);
    local mapped_exclude::AbstractVector = map(attribute_index, (ds for i in exclude), exclude);
    ds.inputs = collect(a for a in ds.attributes if ((a != ds.target) && (!(a in mapped_exclude))));
    if (length(ds.values) == 0)
        update_values(ds);
    end
    nothing;
end

function set_problem(ds::DataSet, target::Int64, inputs::AbstractVector, exclude::AbstractVector)
    ds.target = attribute_index(ds, target);
    ds.inputs = removeall(inputs, ds.target);
    if (length(ds.values) == 0)
        update_values(ds);
    end
    nothing;
end

function set_problem(ds::DataSet, target::String, inputs::Nothing, exclude::AbstractVector)
    ds.target = attribute_index(ds, target);
    local mapped_exclude::AbstractVector = map(attribute_index, (ds for i in exclude), exclude);
    ds.inputs = collect(a for a in ds.attributes if ((a != ds.target) && (!(a in mapped_exclude))));
    if (length(ds.values) == 0)
        update_values(ds);
    end
    nothing;
end

function set_problem(ds::DataSet, target::String, inputs::AbstractVector, exclude::AbstractVector)
    ds.target = attribute_index(ds, target);
    ds.inputs = removeall(inputs, ds.target);
    if (length(ds.values) == 0)
        update_values(ds);
    end
    nothing;
end

function attribute_index(ds::DataSet, attribute::String)
    return utils.index(ds.attributes_names, attribute);
end

function attribute_index(ds::DataSet, attribute::Int64)
    # Julia counts from 1.
    if (attribute < 0)
        return length(ds.attributes) + attribute + 1;
    elseif (attribute > 0)
        return attribute;
    else
        error("attribute_index: \"", attribute, "\" is not a valid index for an array!");
    end
end

function check_dataset_fields(ds::DataSet, values_bool::Bool)
    if (length(ds.attributes_names) != length(ds.attributes))
        error("check_dataset_fields(): The lengths of 'attributes_names' and 'attributes' must match!");
    elseif (!(ds.target in ds.attributes))
        error("check_dataset_fields(): The target attribute was not found in 'attributes'!");
    elseif (ds.target in ds.inputs)
        error("check_dataset_fields(): The target attribute should not be in the inputs!");
    elseif (!issubset(Set(ds.inputs), Set(ds.attributes)))
        error("check_dataset_fields(): The 'inputs' field must be a subset of 'attributes'!");
    end
    if (values_bool)
        check_example(ds, ds.examples);
    end
    nothing;
end

function check_example(ds::DataSet, example::AbstractVector)
    if (length(ds.values) != 0)
        for attribute in ds.attributes
            if (!(example[attribute] in ds.values[attribute]))
                error("check_example(): Found bad value ", example[attribute], " for attribute ",
                        ds.attributes_names[attribute], " in ", example, "!");
            end
        end
    end
    nothing;
end

function check_example(ds::DataSet, examples::AbstractMatrix)
    for r in 1:size(examples, 1)
        check_example(ds, examples[r, :]);
    end
    nothing;
end

function update_values(ds::DataSet)
    # the values in the order in which they are first seen, the same on every Julia version
    ds.values = collect(unique(ds.examples[:, i]) for i in 1:size(ds.examples)[2]);
    nothing;
end

function add_example(ds::DataSet, example::AbstractVector)
    check_example(ds, example);
    vcat(ds.examples, transpose(example));
    nothing;
end

function remove_examples(ds::DataSet)
    local updated_examples::AbstractVector = [];
    for i in size(ds.examples)[1]
        if (!("" in ds.examples[i, :]))
            push!(update_examples, transpose(ds.examples[i, :]));
        end
    end
    ds.examples = reduce(vcat, Array{Any, 2}(undef, 0, 0), updated_examples);
    update_values(ds);
end

function remove_examples(ds::DataSet, value::String)
    local updated_examples::AbstractVector = [];
    for i in size(ds.examples)[1]
        if (!(value in ds.examples[i, :]))
            push!(update_examples, transpose(ds.examples[i, :]));
        end
    end
    ds.examples = reduce(vcat, Array{Any, 2}(undef, 0, 0), updated_examples);
    update_values(ds);
end

"""
    sanitize(ds::DataSet, example::AbstractVector)

Return a copy of the given array 'example', such that non-input attributes are removed.
"""
function sanitize(ds::DataSet, example::AbstractVector)
    local sanitized_example::AbstractVector = [];
    for (i, example_item) in enumerate(example)
        if (i in ds.inputs)
            push!(sanitized_example, example_item);
        end
    end
    return sanitized_example;
end

"""
    classes_to_numbers(ds::DataSet, classes::Nothing)
    classes_to_numbers(ds::DataSet, classes::AbstractVector)

Set the classifications of each example in ds.examples as numbers based on the given 'classes'.
"""
function classes_to_numbers(ds::DataSet, classes::Nothing)
    local new_classes::AbstractVector = sort(ds.values[ds.target]);
    for i in 1:size(ds.examples)[1]
        local index_val::Int64 = utils.index(new_classes, ds.examples[i, ds.target]);
        if (index_val == -1)
            error("classes_to_numbers(): Could not find ", ds.examples[i, ds.target], " in ", new_classes, "!");
        end
        ds.examples[i, ds.target] = index_val;
    end
    nothing;
end

function classes_to_numbers(ds::DataSet, classes::AbstractVector)
    local new_classes::AbstractVector;
    if (length(classes) == 0)
        new_classes = sort(ds.values[ds.target]);
    else
        new_classes = classes;
    end
    for i in 1:size(ds.examples)[1]
        local index_val::Int64 = utils.index(new_classes, ds.examples[i, ds.target]);
        if (index_val == -1)
            error("classes_to_numbers(): Could not find ", ds.examples[i, ds.target], " in ", new_classes, "!");
        end
        ds.examples[i, ds.target] = index_val;
    end
    nothing;
end

function split_values_by_classes(ds::DataSet)
    local buckets::Dict = Dict();
    for example in (ds.examples[i, :] for i in 1:size(ds.examples)[1])
        # remove the target from the item
        local item::AbstractVector = collect(value for (i, value) in enumerate(example) if (i != ds.target));
        push!(get!(buckets, example[ds.target], []), item);
    end

    return buckets;
end

function find_means_and_deviations(ds::DataSet)
    # the means and deviations of each class are indexed by the input attributes; the sample
    # deviation of a single example is undefined, so a class of one example takes the deviation
    # of the attribute over all the examples (1 if there is a single example in all)
    local means::Dict = Dict();
    local deviations::Dict = Dict();
    local spread = Dict(a => ((size(ds.examples, 1) > 1) ? std(Float64.(ds.examples[:, a])) : 1.0) for a in ds.inputs);
    for target_name in ds.values[ds.target]
        local examples = ds.examples[ds.examples[:, ds.target] .== target_name, :];
        means[target_name] = Dict(a => mean(Float64.(examples[:, a])) for a in ds.inputs);
        deviations[target_name] = Dict(a => ((size(examples, 1) > 1) ? std(Float64.(examples[:, a])) : spread[a]) for a in ds.inputs);
    end
    return means, deviations;
end

function summarize(ds::DataSet)
    return @sprintf("<DataSet(%s): %d examples, %d attributes>", ds.name, length(ds.examples), length(ds.attributes));
end

copy(ds::DataSet) = DataSet(identity(ds.name),
                            identity(ds.source),
                            copy(ds.examples),
                            copy(ds.attributes),
                            copy(ds.attributes_names),
                            copy(ds.values),
                            copy(ds.exclude),
                            ds.distance,
                            copy(ds.inputs),
                            identity(ds.target));

abstract type AbstractCountingProbabilityDistribution end;

#=

    CountingProbabilityDistribution is a probability distribution for counting

    observations. Unlike the other implementations of AbstractProbabilityDistribution,

    CountingProbabilityDistribution calculates the key's probability when

    accessing the CountingProbabilityDistribution by the given key.

=#
mutable struct CountingProbabilityDistribution <: AbstractCountingProbabilityDistribution
    dict::Dict
    number_of_observations::Int64
    default::Int64
    sample_function::Union{Nothing, Function}

    function CountingProbabilityDistribution(observations::AbstractVector; default::Int64=0)
        local cpd::CountingProbabilityDistribution = new(Dict(), 0, default, nothing);
        for observation in observations
            add(cpd, observation);
        end
        return cpd;
    end

    function CountingProbabilityDistribution(; default::Int64=0)
        local cpd::CountingProbabilityDistribution = new(Dict(), 0, default, nothing);
        return cpd;
    end
end

"""
    add(cpd::T, observation) where {T <: AbstractCountingProbabilityDistribution}

Add observation 'observation' to the probability distribution 'cpd'.
"""
function add(cpd::T, observation) where {T <: AbstractCountingProbabilityDistribution}
    smooth_for_observation(cpd, observation);
    cpd.dict[observation] = cpd.dict[observation] + 1;
    cpd.number_of_observations = cpd.number_of_observations + 1;
    cpd.sample_function = nothing;
    nothing;
end

"""
    smooth_for_observation(cpd::T, observation) where {T <: AbstractCountingProbabilityDistribution}

Initialize observation 'observation' in the distribution 'cpd' if the observation doesn't
exist in the distribution yet.
"""
function smooth_for_observation(cpd::T, observation) where {T <: AbstractCountingProbabilityDistribution}
    if (!(observation in keys(cpd.dict)))
        cpd.dict[observation] = cpd.default;
        cpd.number_of_observations = cpd.number_of_observations + cpd.default;
        cpd.sample_function = nothing;
    end
    nothing;
end

"""
    getindex(cpd::T, key) where {T <: AbstractCountingProbabilityDistribution}

Return the probability of the given 'key': 0 while nothing has been observed (and there is no smoothing),
since there is no count to divide by.
"""
function getindex(cpd::T, key) where {T <: AbstractCountingProbabilityDistribution}
    smooth_for_observation(cpd, key);
    (cpd.number_of_observations == 0) && return 0.0;
    return (Float64(cpd.dict[key]) / Float64(cpd.number_of_observations));
end

"""
    top(cpd::T, n::Int64) where {T <: AbstractCountingProbabilityDistribution}

Return an array of (observation_count, observation) tuples such that the array
does not exceed length 'n'.
"""
function top(cpd::T, n::Int64) where {T <: AbstractCountingProbabilityDistribution}
    local observations::AbstractVector = sort(collect(reverse((i...,)) for i in cpd.dict),
                                                lt=(function(p1::Tuple{Number, Any}, p2::Tuple{Number, Any})
                                                        return (p1[1] > p2[1]);
                                                    end));
    if (length(observations) <= n)
        return observations;
    else
        return observations[1:n];
    end
end

"""
    sample(cpd::CountingProbabilityDistribution)

Return a random sample from the probability distribution 'cpd'.
"""
function sample(cpd::CountingProbabilityDistribution)
    if (cpd.sample_function === nothing)
        cpd.sample_function = weighted_sampler(collect(keys(cpd.dict)), collect(values(cpd.dict)));
    end
    return cpd.sample_function();
end

abstract type AbstractLearner end;

struct PluralityLearner{T} <: AbstractLearner
    most_popular::T

    function PluralityLearner{T}(mp::T) where T
        return new(mp);
    end
end

function PluralityLearner(ds::DataSet)
    most_popular = mode(example[ds.target]
                        for example in (ds.examples[i, :] for i in 1:size(ds.examples)[1]));
    return PluralityLearner{typeof(most_popular)}(most_popular);
end

function predict(pl::PluralityLearner, example::AbstractVector)
    return pl.most_popular;
end

abstract type AbstractNaiveBayesModel end;

#=

    NaiveBayesLearner is a learner that chooses to uses either a continuous model, discrete model,

    or a conditional probability model (if 'simple' keyword is given as true). The discrete model

    adds 'smoothing' pseudocounts to every value (add-one smoothing by default); with smoothing 0

    its probabilities are the maximum-likelihood estimates, and a value never observed with a

    class has probability 0 for it.

=#
struct NaiveBayesLearner <: AbstractLearner
    model::AbstractNaiveBayesModel

    function NaiveBayesLearner(ds::DataSet; continuous::Bool=true, smoothing::Int64=1)
        if (continuous)
            return new(NaiveBayesContinuousModel(ds));
        else
            return new(NaiveBayesDiscreteModel(ds, smoothing=smoothing));
        end
    end

    # The expected type of distribution 'd' is Dict.
    function NaiveBayesLearner(d::Dict; simple::Bool=false)
        if (simple)
            return new(NaiveBayesSimpleModel(d));
        else
            error("NaiveBayesLearner(): The values of 'simple' should be true! "*
                    "If the expected model is either continuous or discrete, try passing a DataSet rather than an Dict!");
        end
    end
end

function predict(nbl::NaiveBayesLearner, example::AbstractVector)
    return predict(nbl.model, example);
end

function predict(nbl::NaiveBayesLearner, example::String)
    return predict(nbl.model, example);
end

#=

    NaiveBayesSimpleModel is a simple naive bayes classifier that is initialized with

    a dictionary of classifications to CountingProbabilityDistributions.

    Each key-value pair of the dictionary is in the form:
    
        (classification, probability)=>CountingProbabilityDistribution

=#
struct NaiveBayesSimpleModel <: AbstractNaiveBayesModel
    target_distribution::Dict
    attributes_distributions::Dict

    function NaiveBayesSimpleModel(distribution::Dict)
        return new(Dict(collect((classification, p)
                                for (classification, p) in keys(distribution))),
                    Dict(collect((classification, cpd)
                                for ((classification, p), cpd) in distribution)));
    end
end

function predict(nbsm::NaiveBayesSimpleModel, example::AbstractVector)
    return argmax(collect(keys(nbsm.target_distribution)),
                (function(target)
                    local attribute_distribution::AbstractCountingProbabilityDistribution = nbsm.attributes_distributions[target];
                    return (nbsm.target_distribution[target] * prod(attribute_distribution[attribute] for attribute in example));
                end));
end

function predict(nbsm::NaiveBayesSimpleModel, example::String)
    return argmax(collect(keys(nbsm.target_distribution)),
                (function(target)
                    local attribute_distribution::AbstractCountingProbabilityDistribution = nbsm.attributes_distributions[target];
                    return (nbsm.target_distribution[target] * prod(attribute_distribution[attribute] for attribute in example));
                end));
end

#=

    NaiveBayesDiscreteModel contains the frequencies of the input attribute values depending

    on their corresponding target value.

=#
mutable struct NaiveBayesDiscreteModel <: AbstractNaiveBayesModel
    dataset::DataSet
    target_values::AbstractVector
    target_distribution::CountingProbabilityDistribution
    attributes_distributions::Dict

    function NaiveBayesDiscreteModel(ds::DataSet; smoothing::Int64=1)
        # a distribution with 'smoothing' pseudocounts for each of the values
        local counter = function(values)
            local cpd = CountingProbabilityDistribution(default=smoothing);
            for v in values
                smooth_for_observation(cpd, v);
            end
            return cpd;
        end
        # a tie goes to the first class of the values of the target, which are in the order in which the
        # examples show them unless the values are given
        local nbdm::NaiveBayesDiscreteModel = new(ds, ds.values[ds.target], counter(ds.values[ds.target]));
        nbdm.attributes_distributions = Dict(Pair((val, attribute), counter(ds.values[attribute]))
                                            for val in nbdm.target_values
                                            for attribute in ds.inputs);
        for example in (ds.examples[i, :] for i in 1:size(ds.examples)[1])
            target_value = example[ds.target];
            add(nbdm.target_distribution, target_value);
            for attribute in ds.inputs
                add(nbdm.attributes_distributions[(target_value, attribute)], example[attribute]);
            end
        end
        return nbdm;
    end
end

function predict(nbdm::NaiveBayesDiscreteModel, example::AbstractVector)
    # a value outside the domain of its attribute was never counted for any class, so it says
    # nothing about the class and its attribute is left out instead of zeroing every product
    local known = [attribute for attribute in nbdm.dataset.inputs
                    if (example[attribute] in nbdm.dataset.values[attribute])];
    return argmax(nbdm.target_values,
                    (function(target_value)
                        return (nbdm.target_distribution[target_value] *
                                prod((nbdm.attributes_distributions[(target_value, attribute)][example[attribute]]
                                    for attribute in known), init=1.0));
                    end));
end

#=

    NaiveBayesContinuousModel contains the frequencies of the target values and the

    mean and deviations for the input attribute values for each target value.

=#
mutable struct NaiveBayesContinuousModel <: AbstractNaiveBayesModel
    dataset::DataSet
    target_values::AbstractVector
    target_distribution::CountingProbabilityDistribution
    means::Dict
    deviations::Dict

    function NaiveBayesContinuousModel(ds::DataSet)
        local nbcm::NaiveBayesContinuousModel = new(ds,
                                                    ds.values[ds.target],
                                                    CountingProbabilityDistribution(ds.values[ds.target]));
        nbcm.means, nbcm.deviations = find_means_and_deviations(ds);
        return nbcm;
    end
end

function predict(nbcm::NaiveBayesContinuousModel, example::AbstractVector)
    return argmax(nbcm.target_values,
                    (function(target_value)
                        local p::Float64 = nbcm.target_distribution[target_value];
                        for attribute in nbcm.dataset.inputs
                            p = p * gaussian(nbcm.means[target_value][attribute],
                                            nbcm.deviations[target_value][attribute],
                                            example[attribute]);
                        end
                        return p;
                    end));
end

#=

    NearestNeighborLearner uses the k-nearest neighbors lookup for predictions.

=#
struct NearestNeighborLearner <: AbstractLearner
    dataset::DataSet
    k::Int64

    function NearestNeighborLearner(ds::DataSet)
        return new(ds, 1);
    end

    function NearestNeighborLearner(ds::DataSet, k::Int64)
        return new(ds, k);
    end
end

function nearest_neighbor_predict_isless(t1::Tuple, t2::Tuple)
    return (t1[1] < t2[1]);
end

function predict(nnl::NearestNeighborLearner, example::AbstractVector)
    local best_distances::AbstractVector = sort(collect((nnl.dataset.distance(dataset_example, example), dataset_example)
                                                        for dataset_example in (nnl.dataset.examples[i, :] for i in 1:size(nnl.dataset.examples)[1])),
                                                lt=nearest_neighbor_predict_isless);
    if (length(best_distances) > nnl.k)
        best_distances = best_distances[1:nnl.k];
    end
    return mode(dataset_example[nnl.dataset.target] for (distance, dataset_example) in best_distances);
end

function truncated_svd_gram_schmidt_orthogonalization(M::Array{T, 1}, eigenvectors_m, eigenvectors_n, m, n) where {T <: Number}
    for ev_i_m in eigenvectors_m
        proj_ev_i_m = (dot(M[1:n], ev_i_m) * ev_i_m)
        M[1:n] = collect(m_i - proj_ev_i_m_i for (m_i, proj_ev_i_m_i) in zip(M[1:n], proj_ev_i_m))
    end
    for ev_i_n in eigenvectors_n
        proj_ev_i_n = (dot(M[n + 1:end], ev_i_n) * ev_i_n)
        M[n + 1:end] = collect(n_i - proj_ev_i_n_i for (n_i, proj_ev_i_n_i) in zip(M[n + 1:end], proj_ev_i_n))
    end
    return M
end

function truncated_svd_gram_schmidt_orthonormalization(M::Array{T, 1}, eigenvectors_m, eigenvectors_n, m, n) where {T <: Number}
    M = truncated_svd_gram_schmidt_orthogonalization(M, eigenvectors_m, eigenvectors_n, m, n)
    # normalize resulting vectors for orthonormalization
    M = vcat(collect(m_i/norm(M[1:n]) for m_i in M[1:n]), collect(n_i/norm(M[n + 1:end]) for n_i in M[n + 1:end]))
    return M
end

"""
    truncated_svd(A::Array{T, 2}; num_of_eigenvalues=2, max_iterations=1000, epsilon::Float64=1e-10) where {T <: AbstractFloat}

Return the computed approximations of the left-singular vectors, right-singular vectors,
and singular values for the given matrix 'A'.

Note: This implementation of the truncated SVD uses the Gram-Schmidt process for orthogonalization, 
which is known for numerical instability. When computing for very small singular values, this
function will return erroneous values in place of the expected singular values. 

For example, 'truncated_svd([1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16], num_of_eigenvalues=4)' will
generate approximations for the first 2 singular values (38.6227 and 2.07132) of the given matrix 
but not the last 2 singular values (7.60977e-16 and 3.86064e-16) of the given matrix.
"""
function truncated_svd(A::Array{T, 2}; num_of_eigenvalues=2, max_iterations=1000, epsilon::Float64=1e-10) where {T <: AbstractFloat}
    local m::Int = size(A, 1)
    local n::Int = size(A, 2)

    local Y::Array{T, 2} = zeros(T, (m + n), (m + n))
    #     [0 A^T]
    # Y = [A 0]
    for i in 1:m
        for j in 1:n
            # copy A to Y
            Y[n + i, j] = A[i, j]
            # copy A^T to Y
            Y[j, n + i] = A[i, j]
        end
    end

    local eigenvectors_m::Array{Array{T, 1}} = Array{Array{T, 1}}([])
    local eigenvectors_n::Array{Array{T, 1}} = Array{Array{T, 1}}([])
    local eigenvalues::Array{T, 1} = Array{T, 1}([])

    for ev_i in 1:num_of_eigenvalues
        # vector of (m + n) numbers
        X = rand(RandomDeviceInstance, T, (m + n))
        X = truncated_svd_gram_schmidt_orthonormalization(X, eigenvectors_m, eigenvectors_n, m, n)
        for i in 1:max_iterations
            previous_X = X
            X = Y*X
            X = truncated_svd_gram_schmidt_orthonormalization(X, eigenvectors_m, eigenvectors_n, m, n)
            # check for convergence
            if (norm(collect(p_x_i - x_i for (p_x_i, x_i) in zip(previous_X, X))) <= epsilon)
                break
            end
        end
        projected_X = Y * X
        new_eigenvalue = sum(projected_X)/sum(X)
        ev_m = X[1:n]
        ev_n = X[n + 1:end]
        if (new_eigenvalue < 0)
            new_eigenvalue = -new_eigenvalue
            ev_m = -ev_m
            ev_n = ev_n
        end
        push!(eigenvalues, new_eigenvalue)
        push!(eigenvectors_m, ev_m)
        push!(eigenvectors_n, ev_n)
    end
    return eigenvectors_m, eigenvectors_n, eigenvalues
end

truncated_svd(A::Array{T, 2}; kwargs...) where {T <: Integer} = truncated_svd(map(Float64, A); kwargs...)

abstract type AbstractDecisionTreeNode end;

struct DecisionLeafNode{T} <: AbstractDecisionTreeNode
    result::T

    function DecisionLeafNode{T}(result::T) where T
        return new(result);
    end
end

function classify(dl::DecisionLeafNode, example::AbstractVector)
    return dl.result;
end

DecisionLeafNode(result) = DecisionLeafNode{typeof(result)}(result);

struct DecisionForkNode <: AbstractDecisionTreeNode
    attribute::Int64
    attribute_name::Union{Nothing, Int64, String}
    default_child::Union{Nothing, DecisionLeafNode}
    branches::Dict

    function DecisionForkNode(attribute::Int64;
                        attribute_name::Union{Int64, String, Nothing}=nothing,
                        default_child::Union{DecisionLeafNode, Nothing}=nothing,
                        branches::Union{Dict, Nothing}=nothing)
        local new_attribute_name::Union{Nothing, Int64, String};
        local new_branches::Dict;
        if (typeof(attribute_name) <: Nothing)
            new_attribute_name = attribute;
        else
            new_attribute_name = attribute_name;
        end
        if (typeof(branches) <: Nothing)
            new_branches = Dict();
        else
            new_branches = branches;
        end
        return new(attribute, new_attribute_name, default_child, new_branches);
    end
end

function classify(df::DecisionForkNode, example::AbstractVector)
    attribute_value = example[df.attribute];
    if (haskey(df.branches, attribute_value))
        return classify(df.branches[attribute_value], example);
    else
        return classify(df.default_child, example);
    end
end

function add(dfn::DecisionForkNode, key, subtree)
    dfn.branches[key] = subtree;
    nothing;
end

function summarize(dfn::DecisionForkNode)
    return @sprintf("DecisionForkNode(%s, %s, %s)", repr(dfn.attribute), repr(dfn.attribute_name), repr(dfn.branches));
end

"""
    information_content(values::AbstractVector)

Return the number of bits that represent the probability distribution of non-zero values in 'values'.
"""
function information_content(values::AbstractVector)
    local probabilities::Array{Float64, 1} = normalize(removeall(values, 0), 1);
    if (length(probabilities) == 0)
        return Float64(0);
    else
        return sum((-p * log2(p)) for p in probabilities);
    end
end

function information_gain_content(dataset::DataSet, examples::AbstractMatrix)
    return information_content(collect(count((function(example)
                                            return (example[dataset.target] == value);
                                        end), (examples[i,:] for i in 1:size(examples)[1]))
                                    for value in dataset.values[dataset.target]));
end

"""
    matrix_vcat(args::Vararg)

Returns an empty matrix when vcat() returns an empty vector, otherwise return vcat(args).
"""
function matrix_vcat(args::Vararg)
    if (length(args) == 0)
        return Array{Any, 2}(undef, 0, 0);
    else
        return vcat(args...,);
    end
end

"""
    filter_examples_by_attribute(dataset::DataSet, attribute::Int64, examples::AbstractMatrix)

Return a Base.Generator of (value_i, examples_i) tuples for each value of 'attribute'.
"""
function filter_examples_by_attribute(dataset::DataSet, attribute::Int64, examples::AbstractMatrix)
    return ((value, matrix_vcat((reshape(ex_i, (1, length(ex_i)))
                                                    for ex_i in (examples[i,:] for i in 1:size(examples)[1])
                                                    if (ex_i[attribute] == value))...,))
            for value in dataset.values[attribute]);
end

"""
    information_gain(dataset::DataSet, attribute::Int64, examples::AbstractMatrix)

Return the expected reduction in entropy from testing the attribute 'attribute' given
the dataset 'dataset' and matrix 'examples'.
"""
function information_gain(dataset::DataSet, attribute::Int64, examples::AbstractMatrix)
    local N::Float64 = Float64(size(examples)[1]);
    local remainder::Float64 = Float64(sum(((size(examples_i)[1]/N)
                                            * information_gain_content(dataset, examples_i)
                                            for (value, examples_i) in filter_examples_by_attribute(dataset, attribute, examples))));
    return (Float64(information_gain_content(dataset, examples)) - remainder);
end

"""
    plurality_value(dataset::DataSet, examples::AbstractMatrix)

Return a DecisionLeafNode with the result field set to the most common output value
in the given matrix 'examples' (using argmax_random_tie()). 
"""
function plurality_value(dataset::DataSet, examples::AbstractMatrix; rng::AbstractRNG=RandomDeviceInstance)
    return DecisionLeafNode(argmax_random_tie(dataset.values[dataset.target],
                                            (function(value)
                                                return count((function(example::AbstractVector)
                                                                return (example[dataset.target] == value);
                                                            end), (examples[i,:] for i in 1:size(examples)[1]));
                                            end), rng=rng));
end

"""
    decision_tree_learning(dataset::DataSet, examples::AbstractMatrix, attributes::AbstractVector; parent_examples::AbstractMatrix=Array{Any, 2}(undef, 0, 0))

Return a decision tree as a DecisionLeafNode or a DecisionForkNode by applying the decision-tree
learning algorithm (Fig. 18.5) on the given dataset 'dataset', example matrix 'example', attributes
vector 'attributes', and parent examples 'parent_examples'.
"""
function decision_tree_learning(dataset::DataSet, examples::AbstractMatrix, attributes::AbstractVector; parent_examples::AbstractMatrix=Array{Any, 2}(undef, 0, 0),
                                max_depth::Union{Nothing, Int64}=nothing, rng::AbstractRNG=RandomDeviceInstance)
    # examples is empty
    if (size(examples)[1] == 0)
        return plurality_value(dataset, parent_examples, rng=rng);
    # examples have the same classification
    elseif (all((example[dataset.target] == examples[1, dataset.target])
                for example in (examples[i, :] for i in 1:size(examples)[1])))
        return DecisionLeafNode(examples[1, dataset.target]);
    # attributes is empty, or the tree reached its maximum depth
    elseif (length(attributes) == 0 || max_depth == 0)
        return plurality_value(dataset, examples, rng=rng);
    else
        local A::Int64 = argmax_random_tie(attributes,
                                            (function(attribute)
                                                return information_gain(dataset, attribute, examples);
                                            end), rng=rng);
        local tree::DecisionForkNode = DecisionForkNode(A,
                                                    attribute_name=dataset.attributes_names[A],
                                                    default_child=plurality_value(dataset, examples, rng=rng));
        for (v_k, exs) in filter_examples_by_attribute(dataset, A, examples)
            local subtree::AbstractDecisionTreeNode = decision_tree_learning(dataset, exs, removeall(attributes, A), parent_examples=examples,
                                                                            max_depth=((max_depth === nothing) ? nothing : max_depth - 1), rng=rng);
            add(tree, v_k, subtree);
        end
        return tree;
    end
end

struct DecisionTreeLearner <: AbstractLearner
    decision_tree::AbstractDecisionTreeNode

    # the ties among values and attributes are broken at random by 'rng'
    function DecisionTreeLearner(dataset::DataSet; rng::AbstractRNG=RandomDeviceInstance)
        return new(decision_tree_learning(dataset, dataset.examples, dataset.inputs, rng=rng));
    end

    # The decision tree of at most 'max_depth' levels of tests, the size of the model that
    # cross_validation_wrapper() selects (section 19.4.1).
    function DecisionTreeLearner(dataset::DataSet, max_depth::Int64; rng::AbstractRNG=RandomDeviceInstance)
        return new(decision_tree_learning(dataset, dataset.examples, dataset.inputs, max_depth=max_depth, rng=rng));
    end
end

function predict(dtl::DecisionTreeLearner, example::AbstractVector)
    return classify(dtl.decision_tree, example);
end

function data_bagging(dataset::DataSet; rng::AbstractRNG=RandomDeviceInstance)
    local n::Int64 = size(dataset.examples)[1];
    local sampled_examples::AbstractVector = weighted_sample_with_replacement(collect(dataset.examples[i, :]
                                                                                    for i in 1:size(dataset.examples)[1]), ones(n), n, rng=rng);
    return reduce(vcat, (reshape(sample_example, (1, length(sample_example)))
                        for sample_example in sampled_examples));
end

function data_bagging(dataset::DataSet, m::Int64; rng::AbstractRNG=RandomDeviceInstance)
    local n::Int64 = size(dataset.examples)[1];
    local sampled_examples::AbstractVector = weighted_sample_with_replacement(collect(dataset.examples[i, :]
                                                                                    for i in 1:size(dataset.examples)[1]), ones(n), m, rng=rng);
    return reduce(vcat, (reshape(sample_example, (1, length(sample_example)))
                        for sample_example in sampled_examples));
end

function feature_bagging(dataset::DataSet; p::Float64=0.7, rng::AbstractRNG=RandomDeviceInstance)
    local inputs::AbstractVector = collect(i for i in dataset.inputs if (rand(rng) < p));
    if (length(inputs) == 0)
        return dataset.inputs;
    else
        return inputs;
    end
end

struct RandomForest <: AbstractLearner
    predictors::Array{DecisionTreeLearner, 1}

    function RandomForest(dataset::DataSet; n::Int64=5, rng::AbstractRNG=RandomDeviceInstance)
        local predictors::Array{DecisionTreeLearner, 1} = collect(DecisionTreeLearner(DataSet(examples=data_bagging(dataset, rng=rng),
                                                                                                    attributes=dataset.attributes,
                                                                                                    attributes_names=dataset.attributes_names,
                                                                                                    target=dataset.target,
                                                                                                    inputs=feature_bagging(dataset, rng=rng)), rng=rng)
                                                                        for i in 1:n);
        return new(predictors);
    end
end

function predict(rf::RandomForest, example::AbstractVector)
    return mode(predict(predictor, example) for predictor in rf.predictors);
end

"""
    find_test_outcomes_from_examples(ds::DataSet, examples::Set; max_literals::Int64=3)

Return a test (a conjunction of at most 'max_literals' literals attribute = value), the outcome
shared by all the examples that pass it, and the set of these examples, choosing among the
shortest tests the one that matches the most examples; return (nothing, nothing, nothing) if
there is no such test.
"""
function find_test_outcomes_from_examples(ds::DataSet, examples::Set; max_literals::Int64=3)
    local literals = unique([(a, e[a]) for e in examples for a in ds.inputs]);
    local subsets(items, k) = (k == 0) ? [[]] : [vcat([items[i]], rest) for i in 1:length(items)
                                                                        for rest in subsets(items[(i + 1):end], k - 1)];
    for k in 1:max_literals
        local best = nothing;
        for conjunction in subsets(literals, k)
            # a conjunction with two literals on the same attribute matches nothing
            length(Set(a for (a, v) in conjunction)) == k || continue;
            local matched = Set(e for e in examples if all(e[a] == v for (a, v) in conjunction));
            if (!isempty(matched) && length(Set(e[ds.target] for e in matched)) == 1 &&
                (best === nothing || length(matched) > length(best[3])))
                best = (conjunction, first(matched)[ds.target], matched);
            end
        end
        if (!(best === nothing))
            local conjunction = best[1];
            return (example -> all(example[a] == v for (a, v) in conjunction)), best[2], best[3];
        end
    end
    return nothing, nothing, nothing;
end

"""
    decision_list_learning(ds::DataSet, examples::Set)

Return an array of (test::Function, outcome) tuples by using the decision list learning
algorithm (Fig. 18.11) on the given dataset 'ds' and a set of examples 'examples', or 'nothing'
(failure) when no test matches a nonempty subset of the examples that agree on the outcome.
"""
function decision_list_learning(ds::DataSet, examples::Set)
    if (length(examples) == 0)
        return [((function(examples::AbstractVector)
                        return true;
                    end), false)];
    end
    t, output, examples_t = find_test_outcomes_from_examples(ds, examples);
    if (typeof(t) <: Nothing)
        return nothing;
    end
    local rest = decision_list_learning(ds, setdiff(examples, examples_t));
    return (rest === nothing) ? nothing : vcat(Any[(t, output)], rest);
end

struct DecisionListLearner <: AbstractLearner
    decision_list::Union{Nothing, AbstractVector}     # nothing when the learning failed

    function DecisionListLearner(dataset::DataSet)
        return new(decision_list_learning(dataset, Set(dataset.examples[i, :]
                                                        for i in 1:size(dataset.examples)[1])));
    end
end

function predict(dll::DecisionListLearner, examples::AbstractVector)
    if (dll.decision_list === nothing)
        error("predict(): no decision list is consistent with the training examples!");
    end
    for (test, outcome) in dll.decision_list
        if (test(examples))
            return outcome;
        end
    end
    error("predict(): All tests in the generated decision list failed for ", examples, "!");
end

#=

    NeuralNetworkUnit is an unit (node) in a multilayer neural network.

=#
mutable struct NeuralNetworkUnit
    weights::AbstractVector
    inputs::AbstractVector
    value   # can be any DataType, but check for Nothing DataType later
    activation::Function

    function NeuralNetworkUnit()
        return new([], [], nothing, sigmoid);
    end

    function NeuralNetworkUnit(weights::AbstractVector, inputs::AbstractVector)
        return new(weights, inputs, nothing, sigmoid);
    end
end

"""
    neural_network(input_units::Int64, hidden_layers_sizes::Array{Int64, 1}, output_units::Int64)

Return an untrained neural network by using the given the number of input units 'input_units', the
hidden layers' sizes (the hidden layers should not include the input and output layers) in
'hidden_layers_sizes', and the number of output units 'output_units'.
"""
function neural_network(input_units::Int64, hidden_layers_sizes::Array{Int64, 1}, output_units::Int64)
    local layers_sizes::AbstractVector = Array{Int64, 1}();
    if (length(hidden_layers_sizes) == 0)
        push!(layers_sizes, input_units);
        push!(layers_sizes, output_units);
    else
        push!(layers_sizes, input_units);
        append!(layers_sizes, hidden_layers_sizes);
        push!(layers_sizes, output_units);
    end
    local network::AbstractVector = collect(collect(NeuralNetworkUnit()
                                                    for node in 1:layer_size)
                                            for layer_size in layers_sizes);
    for i in 2:length(network)
        for n in network[i]
            for k in network[i - 1]
                push!(n.inputs, k);
                push!(n.weights, 0.0);
            end
        end
    end
    return network;
end

function back_propagation_initialize_examples(examples::AbstractMatrix, idx_i::AbstractVector, idx_t::Int64, o_units::Int64)
    local inputs::Dict = Dict();
    local targets::Dict = Dict();

    for i in 1:size(examples)[1]
        local example::AbstractVector = examples[i, :];
        inputs[i] = collect(example[idx] for idx in idx_i);
        if (o_units > 1)
            local t::AbstractVector = collect(0.0 for j in 1:o_units);
            t[example[idx_t]] = 1.0;
            targets[i] = t;
        else
            targets[i] = [example[idx_t]];
        end
    end
    return inputs, targets;
end

"""
    random_weights(bound_1::Real, bound_2::Real, num_weights::Int64; rng::AbstractRNG=RandomDeviceInstance)

Return an array of 'num_weights' weights that are randomly generated with the
bounds 'bound_1' and 'bound_2'.
"""
function random_weights(bound_1::Real, bound_2::Real, num_weights::Int64; rng::AbstractRNG=RandomDeviceInstance)
    local minimum_value::Real = min(bound_1, bound_2);
    return collect((minimum_value + (rand(rng) * abs(bound_1 - bound_2)))
                    for i in 1:num_weights);
end

"""
    back_propagation_learning!(dataset::DataSet, network::AbstractVector, learning_rate::Float64, epochs::Int64; rng::AbstractRNG=RandomDeviceInstance)

Return the trained neural network by applying the back-propagation algorithm (Fig. 18.24) on the
given multilayer neural network 'network', dataset 'dataset', learning rate 'learning_rate', and
the number of epochs 'epochs'.
"""
function back_propagation_learning!(dataset::DataSet, network::AbstractVector, learning_rate::Float64, epochs::Int64; rng::AbstractRNG=RandomDeviceInstance)
    for layer in network
        for unit in layer
            unit.weights = random_weights(-0.5, 0.5, length(unit.weights), rng=rng);
        end
    end
    local output_units::AbstractVector = network[end];
    local input_units::AbstractVector = network[1];
    local num_output_units::Int64 = length(output_units);
    local inputs::Dict;
    local targets::Dict;
    local layer::AbstractVector;

    inputs, targets = back_propagation_initialize_examples(dataset.examples, dataset.inputs, dataset.target, num_output_units);

    for epoch in 1:epochs
        for x in 1:size(dataset.examples)[1]
            local input_value::AbstractVector = inputs[x];
            local target_value::AbstractVector = targets[x];

            # Activate the input layer.
            for (v, u) in zip(input_value, input_units)
                u.value = v;
            end

            # Propagate the inputs forward.
            for layer in network[2:end]
                for unit in layer
                    local in_j::Real = dot(collect(unit_input.value
                                                    for unit_input in unit.inputs),
                                                    unit.weights);
                    unit.value = unit.activation(in_j);
                end
            end

            # Initialize deltas array with empty vectors.
            local delta::AbstractVector = collect([] for i in 1:length(network));

            # Compute the errors of the mean squared error function.
            local errors::AbstractVector = collect((target_value[i] - output_units[i].value)
                                                for i in 1:num_output_units);
            delta[end] = collect((sigmoid_derivative(output_units[i].value) * errors[i])
                                for i in 1:num_output_units);

            # Propagate the deltas backward from ouput layer to input layer.
            local num_hidden_layers::Int64 = length(network) - 2;
            for i in reverse(2:(num_hidden_layers + 1))
                layer = network[i];
                local num_hidden_units::Int64 = length(layer);
                local next_layer::AbstractVector = network[i + 1];
                w = collect(collect(unit.weights[j]
                                    for unit in next_layer)
                            for j in 1:num_hidden_units);

                delta[i] = collect((sigmoid_derivative(layer[j].value) * dot(w[j], delta[i + 1]))
                                    for j in 1:num_hidden_units);
            end

            # Update every weight in network by using the deltas.
            for i in 2:length(network)
                layer = network[i];
                local previous_layer_values::AbstractVector = collect(unit.value for unit in network[i - 1]);
                local num_units::Int64 = length(layer);
                for j in 1:num_units
                    layer[j].weights = (layer[j].weights + ((learning_rate * delta[i][j]) * previous_layer_values));
                end
            end
        end
    end
    return network;
end

#=

    NeuralNetworkLearner contains a multilayer feed-forward neural network that is

    trained by the back-propagation algorithm with the dataset 'dataset', learning rate

    'learning_rate', and number of epochs (our criterion for stopping training) 'epochs'.

=#
mutable struct NeuralNetworkLearner <: AbstractLearner
    network::AbstractVector

    function NeuralNetworkLearner(dataset::DataSet;
                                hidden_layers_sizes::AbstractVector=[3],
                                learning_rate::Float64=0.01,
                                epochs::Int64=100,
                                rng::AbstractRNG=RandomDeviceInstance)
        local num_input_units::Int64 = length(dataset.inputs);
        local num_output_units::Int64 = length(dataset.values[dataset.target]);
        local nnl::NeuralNetworkLearner = new(neural_network(num_input_units, hidden_layers_sizes, num_output_units));
        nnl.network = back_propagation_learning!(dataset, nnl.network, learning_rate, epochs, rng=rng);
        return nnl;
    end
end

"""
    predict(nnl::NeuralNetworkLearner, example::AbstractVector)

Return a prediction for the given 'example' by using the logistic regression hypothesis on the
values of 'example' and the weights of each respective unit in the neural network 'nnl.network'.
"""
function predict(nnl::NeuralNetworkLearner, example::AbstractVector)
    local input_units::AbstractVector = nnl.network[1];

    # Set the values of the input units to the values of example.
    for (v, u) in zip(example, input_units)
        u.value = v;
    end

    # Propagate the example values forward.
    for layer in nnl.network[2:end]
        for unit in layer
            local in_j::Real = dot(collect(unit_input.value
                                            for unit_input in unit.inputs),
                                            unit.weights);
            unit.value = unit.activation(in_j);
        end
    end

    local prediction::Int64 = utils.index(nnl.network[end], argmax(nnl.network[end],
                                                                    (function(unit::NeuralNetworkUnit)
                                                                        return unit.value;
                                                                    end)));
    if (prediction < 0)
        error("predict(): NeuralNetworkLearner returned invalid array index '", prediction, "'!");
    else
        return prediction;
    end
end

#=

    PerceptronLearner contains a neural network where hidden layers are not used.

    The neural network is trained by the back-propagation algorithm with the given

    dataset 'dataset'.

=#
mutable struct PerceptronLearner <: AbstractLearner
    network::AbstractVector

    function PerceptronLearner(dataset::DataSet;
                                learning_rate::Float64=0.01,
                                epochs::Int64=100,
                                rng::AbstractRNG=RandomDeviceInstance)
        local num_input_units::Int64 = length(dataset.inputs);
        local num_output_units::Int64 = length(dataset.values[dataset.target]);
        local hidden_layers_sizes::AbstractVector = Array{Int64, 1}();
        local pl::PerceptronLearner = new(neural_network(num_input_units, hidden_layers_sizes, num_output_units));
        pl.network = back_propagation_learning!(dataset, pl.network, learning_rate, epochs, rng=rng);
        return pl;
    end
end

"""
    predict(pl::PerceptronLearner, example::AbstractVector)

Return a prediction for the given 'example' by using the logistic regression hypothesis on the
values of 'example' and the weights of each respective unit in the neural network 'pl.network'.
"""
function predict(pl::PerceptronLearner, example::AbstractVector)
    local output_units::AbstractVector = pl.network[end];

    # Propagate the example values forward.
    for unit in output_units
        unit.value = unit.activation(dot(example, unit.weights));
    end

    local prediction::Int64 = utils.index(pl.network[end], argmax(pl.network[end],
                                                                (function(unit::NeuralNetworkUnit)
                                                                    return unit.value;
                                                                end)));
    if (prediction < 0)
        error("predict(): PerceptronLearner returned invalid array index '", prediction, "'!");
    else
        return prediction;
    end
end

#=

    LinearRegressionLearner creates a linear model by applying multivariate

    linear regression to the given dataset. The regressands are assumed to be

    real numbers.

=#
struct LinearRegressionLearner <: AbstractLearner
    dataset::DataSet
    weights::AbstractVector

    function LinearRegressionLearner(dataset::DataSet;
                                    learning_rate::Float64=0.01,
                                    epochs::Int64=100,
                                    rng::AbstractRNG=RandomDeviceInstance)
        # the inputs of each example, with the dummy input x_0 = 1.0 of the intercept
        local examples = [Float64.(vcat(1.0, dataset.examples[r, dataset.inputs])) for r in 1:size(dataset.examples, 1)];
        local targets = [Float64(dataset.examples[r, dataset.target]) for r in 1:size(dataset.examples, 1)];
        local w = [-0.5 + rand(rng) for _ in 1:(length(dataset.inputs) + 1)];
        for _ in 1:epochs
            # batch gradient descent on the squared error loss (section 19.6.3)
            local error = [t - dot(w, x) for (x, t) in zip(examples, targets)];
            w = w .+ learning_rate .* (sum(error[r] .* examples[r] for r in 1:length(examples)) ./ length(examples));
        end
        return new(dataset, w);
    end
end

function predict(lrl::LinearRegressionLearner, example::AbstractVector)
    return dot(lrl.weights, vcat(1.0, Float64.(example[lrl.dataset.inputs])));
end

#=

    EnsembleLearner is a learner that uses an ensemble of hypotheses generated by the given

    learner constructors to vote on the best classification when predicting.

=#
struct EnsembleLearner <: AbstractLearner
    predictors::AbstractVector

    function EnsembleLearner(dataset::DataSet, learners::AbstractVector)
        # a parametric learner such as PluralityLearner is a UnionAll, not a DataType
        if (!(all(((learner isa Type) && (learner <: AbstractLearner))
                    for learner in learners)))
            error("EnsembleLearner(): All items in learners must be a subtype of AbstractLearner!");
        end
        return new(collect(learner(dataset) for learner in learners));
    end
end

function predict(el::EnsembleLearner, example::AbstractVector)
    return mode(predict(predictor, example) for predictor in el.predictors);
end

"""
    weighted_mode(values::String, weights::AbstractVector)
    weighted_mode(values::AbstractVector, weights::AbstractVector)

Return the value from 'values' with the largest cumulative weight; a tie goes to the value that
occurs first.
"""
function weighted_mode(values::String, weights::AbstractVector)
    return weighted_mode(map(String, collect([c] for c in map(Char, Vector{UInt8}(values)))), weights);
end

function weighted_mode(values::AbstractVector, weights::AbstractVector)
    # a tie goes to the value that occurs first in 'values'
    local distinct::AbstractVector = unique(values);
    local totals::AbstractVector = [sum(w for (v, w) in zip(values, weights) if (v == d)) for d in distinct];
    return distinct[argmax(totals)];
end

"""
    weighted_majority(predictors::AbstractVector, weights::AbstractVector)

Return a function that returns the highest weighted vote based on the
weights and predict() methods for the given learners 'predictors'.
"""
function weighted_majority(predictors::AbstractVector, weights::AbstractVector)
    return (function(example::AbstractVector)
                return weighted_mode(collect(predict(predictor, example)
                                            for predictor in predictors),
                                    weights);
            end);
end

"""
    weighted_replicate(seq::AbstractVector, weights::AbstractVector, n::Int64)
    weighted_replicate(seq::AbstractMatrix, weights::AbstractVector, n::Int64)

Return an array of 'n' examples where each example is proportional to the corresponding
weight in the given weights array 'weights'. These 'n' examples are sampled from the given
array 'seq' by using weighted_sample_with_replacement().
"""
function weighted_replicate(seq::AbstractVector, weights::AbstractVector, n::Int64; rng::AbstractRNG=RandomDeviceInstance)
    if (length(seq) != length(weights))
        error("weighted_replicate(): The length of 'seq' and 'weights' must match!");
    end

    local normalized_weights::Array{Float64, 1} = normalize(weights, 1);
    local integer_multiples::Array{Int64, 1} = collect(Int64(floor(weight * n))
                                                        for weight in normalized_weights);
    local fractions::Array{Float64, 1} = collect(((weight * n) % 1) for weight in normalized_weights);

    return append!(reduce(vcat, 
                            collect(fill(x, num_x)
                                    for (x, num_x) in zip(seq, integer_multiples)),
                            init=[]),
                    weighted_sample_with_replacement(seq, fractions, (n - sum(integer_multiples)), rng=rng));
end

function weighted_replicate(seq::AbstractMatrix, weights::AbstractVector, n::Int64; rng::AbstractRNG=RandomDeviceInstance)
    if (size(seq)[1] != length(weights))
        error("weighted_replicate(): The length of 'seq' and 'weights' must match!");
    end
    # replicate the indices of the rows, then take the rows
    local rows::AbstractVector = weighted_replicate(collect(1:size(seq)[1]), weights, n, rng=rng);
    return seq[Int64.(rows), :];
end

function reweighted_dataset(dataset::DataSet, weights::AbstractVector, n::Int64; rng::AbstractRNG=RandomDeviceInstance)
    local dataset_copy::DataSet = copy(dataset);
    dataset_copy.examples = weighted_replicate(dataset_copy.examples, weights, n, rng=rng);
    return dataset_copy;
end

function reweighted_dataset(dataset::DataSet, weights::AbstractVector; rng::AbstractRNG=RandomDeviceInstance)
    local n::Int64 = size(dataset.examples)[1];
    local dataset_copy::DataSet = copy(dataset);
    dataset_copy.examples = weighted_replicate(dataset_copy.examples, weights, n, rng=rng);
    return dataset_copy;
end


#=

    AdaBoostLearner contains the weights and hypotheses generated by adaboost!().

=#
mutable struct AdaBoostLearner <: AbstractLearner
    h::AbstractVector
    z::AbstractVector
    hypothesis::Function

    function AdaBoostLearner(dataset::DataSet, L::Type, K::Int64; rng::AbstractRNG=RandomDeviceInstance)
        if (!(L <: AbstractLearner))
            error("AdaBoostLearner(): The learner ", L, " is not a subtype of AbstractLearner!");
        end
        local abl::AdaBoostLearner = new(Array{AbstractLearner, 1}(), Array{Float64, 1}());
        abl.hypothesis = adaboost!(abl, dataset, L, K, rng=rng);
        return abl;
    end
end

function predict(abl::AdaBoostLearner, example::AbstractVector)
    return abl.hypothesis(example);
end

"""
    adaboost!(abl::AdaBoostLearner, dataset::DataSet, L::Type, K::Int64; rng::AbstractRNG=RandomDeviceInstance)

Return a weighted-majority hypothesis by using the AdaBoost algorithm (Fig. 18.34)
on the given dataset 'dataset', learning algorithm 'L', and number of hypotheses to
use in ensemble learning 'K'.

This function sets abl.h to the vector of 'K' hypotheses and abl.z to the vector
of 'K' hypothesis weights.
"""
function adaboost!(abl::AdaBoostLearner, dataset::DataSet, L::Type, K::Int64; rng::AbstractRNG=RandomDeviceInstance)
    local examples = [dataset.examples[i, :] for i in 1:size(dataset.examples)[1]];
    local w::AbstractVector = fill((1/length(examples)), length(examples));
    local epsilon::Float64 = 1.0 / (2 * length(examples));
    for k in 1:K
        local h_k::AbstractLearner = L(reweighted_dataset(dataset, w, rng=rng));
        push!(abl.h, h_k);
        local error::Float64 = sum((weight for (example, weight) in zip(examples, w)
                                    if (example[dataset.target] != predict(h_k, example))), init=0.0);
        # avoid the division by 0 for the error rates of 0 and 1
        error = clamp(error, epsilon, 1 - epsilon);
        for (j, example) in enumerate(examples)
            if (example[dataset.target] == predict(h_k, example))
                w[j] = w[j] * error / (1 - error);
            end
        end
        w = normalize(w, 1);
        push!(abl.z, log((1.0 - error)/error));
    end
    return weighted_majority(abl.h, abl.z);
end

"""
    grade_learner(learner::AbstractLearner, tests::AbstractVector)

Return a score for the given learner 'learner' and the tests 'tests' (an array of (example, output)).
"""
function grade_learner(learner::AbstractLearner, tests::AbstractVector)
    return mean(Float64(predict(learner, X) == y) for (X, y) in tests);
end

"""
    error_ratio(learner::AbstractLearner, dataset::DataSet, examples::Union{Nothing, AbstractMatrix}=nothing, verbose::Int64=0)

Return the proportion of examples that were not correctly predicted.

If 'verbose' is set to 0, this function will not print extra messages.
If 'verbose' is set to 1, this function will print messages when a prediction fails.
If 'verbose' is set to 2 or more, this function will print messages for each prediction made.
"""
function error_ratio(learner::AbstractLearner, dataset::DataSet, examples::Union{Nothing, AbstractMatrix}=nothing, verbose::Int64=0)
    local new_examples::AbstractMatrix;
    if (typeof(examples) <: Nothing)
        new_examples = dataset.examples;
    else
        new_examples = examples;
    end
    if (size(new_examples)[1] == 0)
        return 0.0;
    end
    local correct::Float64 = 0.0;
    for example in (new_examples[i, :] for i in 1:size(new_examples)[1])
        desired = example[dataset.target];
        output = predict(learner, sanitize(dataset, example));
        if (output == desired)
            correct = correct + 1;
            if (verbose >= 2)
                println("   OK:  Got ", desired, " for ", example, "!");
            end
        elseif (verbose > 0)
            println("WRONG: Got ", output, ", expected ", desired, " for ", example, "!");
        end
    end
    return 1.0 - (correct / size(new_examples)[1]);
end

"""
    partition_dataset(dataset::DataSet, start_index::Real, end_index::Real)

Partition the examples of the given dataset 'dataset' into a set of examples for training
and a separate set of examples for validation.
"""
function partition_dataset(dataset::DataSet, start_index::Real, end_index::Real)
    local int_start::Int64 = Int64(floor(start_index));
    local int_end::Int64 = Int64(floor(end_index));
    local training_set::AbstractMatrix = vcat(dataset.examples[1:(int_start - 1), :],
                                                dataset.examples[int_end:end, :]);
    local validation_set::AbstractMatrix = dataset.examples[int_start:(int_end - 1), :];
    return training_set, validation_set;
end

function cross_validation(learner::Type, model_size::Int64, k::Int64, dataset::DataSet, trials::Int64; rng::AbstractRNG=RandomDeviceInstance)
    local error_T::AbstractVector = [];
    local error_V::AbstractVector = [];
    for i in 1:trials
        new_error_T, new_error_V = cross_validation(learner, model_size, k, dataset, rng=rng);
        push!(error_T, new_error_T);
        push!(error_V, new_error_V);
    end
    return mean(error_T), mean(error_V);
end

function cross_validation(learner::Type, model_size::Int64, k::Int64, dataset::DataSet; rng::AbstractRNG=RandomDeviceInstance)
    local fold_errT::Float64 = 0.0;
    local fold_errV::Float64 = 0.0;
    local original_set::AbstractMatrix = dataset.examples;
    local n::Int64 = size(original_set)[1];
    # the folds are taken from the examples shuffled
    dataset.examples = original_set[shuffle(rng, 1:n), :];
    local shuffled_set::AbstractMatrix = dataset.examples;
    for fold in 1:k
        local training_set::AbstractMatrix;
        local validation_set::AbstractMatrix;
        training_set, validation_set = partition_dataset(dataset, ((fold - 1) * n / k) + 1, (fold * n / k) + 1);
        dataset.examples = training_set;
        # 'model_size' is the size of the model, e.g., the depth of a decision tree (section 19.4.1)
        local h::AbstractLearner = learner(dataset, model_size);
        fold_errT = fold_errT + error_ratio(h, dataset, training_set);
        fold_errV = fold_errV + error_ratio(h, dataset, validation_set);
        dataset.examples = shuffled_set;
    end
    dataset.examples = original_set;
    return (fold_errT/k), (fold_errV/k);
end

"""
    cross_validation_wrapper(learner::Type, dataset::DataSet; trials::Int64=1, k::Int64=10, rng::AbstractRNG=RandomDeviceInstance)

Apply the cross-validation algorithm (Fig. 18.8) on the given learning algorithm 'learner',
the number of equal subsets to make from splitting the dataset 'k', the dataset 'dataset',
and the number of trials to make for a specific size 'trials'.

Return a trained learner if the errors from the training sets converge, otherwise raise an error
for reaching the max Int64 value before integer overflow.
"""
function cross_validation_wrapper(learner::Type, dataset::DataSet; trials::Int64=1, k::Int64=10, rng::AbstractRNG=RandomDeviceInstance)
    local error_training::Array{Float64, 1} = Array{Float64, 1}();
    local error_validation::Array{Float64, 1} = Array{Float64, 1}();
    local model_size::Int64 = 1;
    while (true)
        local errT::Float64;
        local errV::Float64;

        errT, errV = cross_validation(learner, model_size, k, dataset, trials, rng=rng);
        push!(error_training, errT);
        push!(error_validation, errV);

        # when the training error has converged, return the learner of the size with the lowest validation error
        if (length(error_training) > 1 &&
            abs(error_training[end - 1] - errT) <= (0.000001 * max(abs(error_training[end - 1]), abs(errT))))
            return learner(dataset, argmin(error_validation));
        end

        if (model_size == typemax(Int64))
            error("cross_validation(): The 'size' variable will integer overflow!");
        end
        model_size = model_size + 1;
    end
end

"""
    leave_one_out_cross_validation(learner::Type, dataset::DataSet)

Apply the leave-one-out cross-validation algorithm (LOOCV) on the given learning algorithm 'learner'
and the dataset 'dataset'. The number of equal subsets to make from splitting the dataset, 'k', is
set to the number of examples in the dataset.
"""
function leave_one_out_cross_validation(learner::Type, dataset::DataSet)
    return cross_validation_wrapper(learner, dataset, k=size(dataset.examples)[1]);
end

"""
    learning_curve(learner::Type, dataset::DataSet; trials::Int64=10, sizes::AbstractVector=[], rng::AbstractRNG=RandomDeviceInstance)

Return an array of (size, score) tuples which represent the data points of our learning curve.
"""
function learning_curve(learner::Type, dataset::DataSet; trials::Int64=10, sizes::AbstractVector=[], rng::AbstractRNG=RandomDeviceInstance)
    local n::Int64 = size(dataset.examples)[1];
    if (length(sizes) == 0)
        sizes = collect(2:2:(n - 2));
    end
    local original_set::AbstractMatrix = dataset.examples;
    # the accuracy on the other examples of the learner trained on 'n_train' examples drawn at random
    local learning_curve_score::Function = (function(n_train::Int64)
                                                local shuffled::AbstractMatrix = original_set[shuffle(rng, 1:n), :];
                                                dataset.examples = shuffled[1:n_train, :];
                                                local h::AbstractLearner = learner(dataset);
                                                dataset.examples = original_set;
                                                return (1.0 - error_ratio(h, dataset, shuffled[(n_train + 1):end, :]));
                                            end);
    local data_points::AbstractVector = collect((n_train, mean(learning_curve_score(n_train) for i in 1:trials))
                                                for n_train in sizes);
    dataset.examples = original_set;
    return data_points;
end

# The following variables are DataSets read from the aima-data repository.
orings_dataset = DataSet(name="orings", examples=joinpath(AIMAJULIA_DIRECTORY, "aima-data", "orings.csv"), target="Distressed",
                        attributes_names="Rings Distressed Temperature Pressure Flightnumber");

zoo_dataset = DataSet(name="zoo", examples=joinpath(AIMAJULIA_DIRECTORY, "aima-data", "zoo.csv"), target="type", exclude=["name"],
                    attributes_names=["name", "hair", "feathers", "eggs", "milk", "airborne",
                                    "aquatic", "predator", "toothed", "backbone", "breathes",
                                    "venomous", "fins", "legs", "tail", "domestic", "catsize", "type"]);

iris_dataset = DataSet(name="iris", examples=joinpath(AIMAJULIA_DIRECTORY, "aima-data", "iris.csv"));

"""
    RestaurantDataSet(;examples::Union{Nothing, String, AbstractMatrix}=nothing)

Return a new DataSet based on the restaurant waiting examples (Fig. 18.3).
"""
function RestaurantDataSet(;examples::Union{Nothing, String, AbstractMatrix}=nothing)
    if (typeof(examples) <: Nothing)
        return DataSet(name="restaurant", target="Wait", examples=joinpath(AIMAJULIA_DIRECTORY, "aima-data", "restaurant.csv"),
                        attributes_names=["Alternate", "Bar", "Fri/Sat", "Hungry", "Patrons", "Price",
                                        "Raining", "Reservation", "Type", "WaitEstimate", "Wait"]);
    else

        return DataSet(name="restaurant", target="Wait", examples=examples,
                        attributes_names=["Alternate", "Bar", "Fri/Sat", "Hungry", "Patrons", "Price",
                                        "Raining", "Reservation", "Type", "WaitEstimate", "Wait"]);
    end
end

restaurant_dataset = RestaurantDataSet();

# The decision tree for deciding whether to wait for a table (Fig. 18.2).
waiting_decision_tree = DecisionForkNode(attribute_index(restaurant_dataset, "Patrons"),
                                    attribute_name="Patrons",
                                    branches=Dict([Pair("None", DecisionLeafNode("No")),
                                                    Pair("Some", DecisionLeafNode("Yes")),
                                                    Pair("Full", DecisionForkNode(attribute_index(restaurant_dataset, "WaitEstimate"),
                                                                            attribute_name="WaitEstimate",
                                                                            branches=Dict([Pair(">60", DecisionLeafNode("No")),
                                                                                            Pair("0-10", DecisionLeafNode("Yes")),
                                                                                            Pair("30-60", DecisionForkNode(attribute_index(restaurant_dataset, "Alternate"),
                                                                                                                        attribute_name="Alternate",
                                                                                                                        branches=Dict([Pair("No", DecisionForkNode(attribute_index(restaurant_dataset, "Reservation"),
                                                                                                                                                                attribute_name="Reservation",
                                                                                                                                                                branches=Dict([Pair("Yes", DecisionLeafNode("Yes")),
                                                                                                                                                                            Pair("No", DecisionForkNode(attribute_index(restaurant_dataset, "Bar"),
                                                                                                                                                                                                    attribute_name="Bar",
                                                                                                                                                                                                    branches=Dict([Pair("No", DecisionLeafNode("No")),
                                                                                                                                                                                                                    Pair("Yes", DecisionLeafNode("Yes"))])))]))),
                                                                                                                                        Pair("Yes", DecisionForkNode(attribute_index(restaurant_dataset, "Fri/Sat"),
                                                                                                                                                                    attribute_name="Fri/Sat",
                                                                                                                                                                    branches=Dict([Pair("No", DecisionLeafNode("No")),
                                                                                                                                                                                    Pair("Yes", DecisionLeafNode("Yes"))])))]))),
                                                                                            Pair("10-30", DecisionForkNode(attribute_index(restaurant_dataset, "Hungry"),
                                                                                                                        attribute_name="Hungry",
                                                                                                                        branches=Dict([Pair("No", DecisionLeafNode("Yes")),
                                                                                                                                        Pair("Yes", DecisionForkNode(attribute_index(restaurant_dataset, "Alternate"),
                                                                                                                                                                attribute_name="Alternate",
                                                                                                                                                                branches=Dict([Pair("No", DecisionLeafNode("Yes")),
                                                                                                                                                                                Pair("Yes", DecisionForkNode(attribute_index(restaurant_dataset, "Raining"),
                                                                                                                                                                                                        attribute_name="Raining",
                                                                                                                                                                                                        branches=Dict([Pair("No", DecisionLeafNode("No")),
                                                                                                                                                                                                                        Pair("Yes", DecisionLeafNode("Yes"))])))])))])))])))]));

"""
    SyntheticRestaurantDataSet(n::Int64)
    SyntheticRestaurantDataSet()

Return a new restaurant dataset with 'n' examples (generates 20 examples when not
given a specific value).
"""
function SyntheticRestaurantDataSet(n::Int64)
    local examples_array::AbstractVector = [];
    for i in 1:n
        local new_example::AbstractVector = Array{Any, 1}(map((function(col::AbstractVector)
                                                                    return rand(RandomDeviceInstance, col);
                                                                end),
                                                                restaurant_dataset.values));
        new_example[restaurant_dataset.target] = classify(waiting_decision_tree, new_example);
        push!(examples_array, reshape(new_example, (1, length(new_example))));
    end
    return RestaurantDataSet(examples=Array{Any, 2}(matrix_vcat(examples_array...,)));
end

function SyntheticRestaurantDataSet()
    local examples_array::AbstractVector = [];
    for i in 1:20
        local new_example::AbstractVector = Array{Any, 1}(map((function(col::AbstractVector)
                                                                    return rand(RandomDeviceInstance, col);
                                                                end),
                                                                restaurant_dataset.values));
        new_example[restaurant_dataset.target] = classify(waiting_decision_tree, new_example);
        push!(examples_array, reshape(new_example, (1, length(new_example))));
    end
    return RestaurantDataSet(examples=Array{Any, 2}(matrix_vcat(examples_array...,)));
end

# The following artificial DataSets are generated randomly.
"""
    MajorityDataSet(k::Int64, n::Int64)

Return a DataSet of n k-bit examples for a majority problem. 'k' random bits are generated
randomly for each example. The target attribute is 1 if more than half the 'k' bits are 1,
otherwise the target attribute is 0.
"""
function MajorityDataSet(k::Int64, n::Int64)
    local examples_array::AbstractVector = [];
    for i in 1:n
        local bit_domain::AbstractVector = [0, 1];
        local bits::AbstractVector = collect(rand(RandomDeviceInstance, bit_domain) for i in 1:k);
        push!(bits, Int64(sum(bits)>(k/2)));
        push!(examples_array, reshape(bits, (1, length(bits))));
    end
    return DataSet(name="majority", examples=Array{Any, 2}(matrix_vcat(examples_array...,)));
end

"""
    ParityDataSet(k::Int64, n::Int64; name::String="parity")

Return a DataSet of n k-bit examples for a parity problem. 'k' random bits are generated
randomly for each example. The target attribute is 1 if an odd amount of 'k' bits are 1,
otherwise the target attribute is 0.
"""
function ParityDataSet(k::Int64, n::Int64; name::String="parity")
    local examples_array::AbstractVector = [];
    for i in 1:n
        local bit_domain::AbstractVector = [0, 1];
        local bits::AbstractVector = collect(rand(RandomDeviceInstance, bit_domain) for i in 1:k);
        push!(bits, Int64(sum(bits) % 2));
        push!(examples_array, reshape(bits, (1, length(bits))));
    end
    return DataSet(name=name, examples=Array{Any, 2}(matrix_vcat(examples_array...,)));
end

"""
    XorDataSet(n::Int64)

Return a DataSet of n 2-bit examples where 2 random bits are generated randomly for each
example. The target attribute is 1 only if 1 of the randomly generated bits is 1, otherwise
the target attribute is 0.
"""
function XorDataSet(n::Int64)
    return ParityDataSet(2, n, name="xor");
end

"""
    ContinuousXorDataSet(n::Int64)

Return a DataSet where each example consists of 2 random floats that are uniformly generated
in [0, 2). The target attribute is the xor of the floor of floats casted as integers.
"""
function ContinuousXorDataSet(n::Int64)
    local examples_array::AbstractVector = [];
    for i in 1:n
        local x::Float64;
        local y::Float64;
        x, y = (rand(RandomDeviceInstance) * 2, rand(RandomDeviceInstance) * 2);
        local example::AbstractVector = Array{Any, 1}();
        push!(example, x);
        push!(example, y);
        push!(example, (Int64(floor(x)) != Int64(floor(y))));
        push!(examples_array, reshape(example, (1, length(example))));
    end
    return DataSet(name="continuous xor", examples=Array{Any, 2}(matrix_vcat(examples_array...,)));
end


"""
    parse_csv(input::String; delim::Char=',')

Return the array of the rows of the comma-separated text 'input', skipping the blank lines,
with the fields that look like numbers converted to numbers.
"""
function parse_csv(input::String; delim::Char=',')
    local num_or_str = function(s)
        local t = strip(s);
        local n = tryparse(Int64, t);
        n === nothing && (n = tryparse(Float64, t));
        return (n === nothing) ? String(t) : n;
    end
    return [Any[num_or_str(f) for f in split(line, delim)] for line in split(input, '\n') if (!isempty(strip(line)))];
end

"""
    train_test_split(dataset::DataSet, test_split::Float64)

Return the first examples of the dataset for training and the last fraction 'test_split' of them for testing.
"""
function train_test_split(dataset::DataSet, test_split::Float64)
    local n = size(dataset.examples, 1);
    local train_size = n - Int64(floor(n * test_split));
    return dataset.examples[1:train_size, :], dataset.examples[(train_size + 1):n, :];
end

"""
    accuracy_score(y_pred::AbstractArray, y_true::AbstractArray)

Return the fraction of the predictions that match the true values.
"""
function accuracy_score(y_pred::AbstractArray, y_true::AbstractArray)
    size(y_pred) == size(y_true) || error("accuracy_score(): the arrays must have the same size!");
    return mean(y_pred .== y_true);
end

"""
    r2_score(y_pred::AbstractArray, y_true::AbstractArray)

Return the coefficient of determination R^2 of the predictions.
"""
function r2_score(y_pred::AbstractArray, y_true::AbstractArray)
    size(y_pred) == size(y_true) || error("r2_score(): the arrays must have the same size!");
    return 1.0 - sum((y_pred .- y_true).^2) / sum((y_true .- mean(y_true)).^2);
end

#=

    The kernels of the support vector machines (section 19.7.5), between the rows of X and of Y.

=#
linear_kernel(X::AbstractMatrix, Y::AbstractMatrix=X) = X * transpose(Y);

polynomial_kernel(X::AbstractMatrix, Y::AbstractMatrix=X; degree::Real=2.0) = (1.0 .+ X * transpose(Y)).^degree;

function rbf_kernel(X::AbstractMatrix, Y::AbstractMatrix=X; gamma::Union{Nothing, Real}=nothing)
    local g = (gamma === nothing) ? 1.0 / size(X, 2) : gamma;
    return exp.(-g .* (-2.0 .* (X * transpose(Y)) .+ sum(X .* X, dims=2) .+ transpose(sum(Y .* Y, dims=2))));
end

"""
    svm_dual_smo(P::AbstractMatrix, q::AbstractVector, s::AbstractVector, C::Real; tol::Float64=1e-6, max_iterations::Int64=1000000)

Return the solution of the quadratic program of the dual of the support vector machines,
minimize a'Pa / 2 + q'a subject to s'a = 0 and 0 <= a <= C with s in {-1, 1}, by the sequential
minimal optimization with the maximal violating pair (Platt 1998, Fan, Chen and Lin 2005).
"""
function svm_dual_smo(P::AbstractMatrix, q::AbstractVector, s::AbstractVector, C::Real; tol::Float64=1e-6, max_iterations::Int64=1000000)
    local m = length(q);
    local a = zeros(Float64, m);
    local G = collect(Float64, q);     # the gradient P a + q
    for _ in 1:max_iterations
        local i, j = 0, 0;
        local g_max, g_min = -Inf, Inf;
        for t in 1:m
            local v = -s[t] * G[t];
            if (((s[t] > 0 && a[t] < C) || (s[t] < 0 && a[t] > 0)) && v > g_max)
                g_max, i = v, t;
            end
            if (((s[t] > 0 && a[t] > 0) || (s[t] < 0 && a[t] < C)) && v < g_min)
                g_min, j = v, t;
            end
        end
        if (i == 0 || j == 0 || g_max - g_min < tol)
            break;
        end
        # move along a_i += s_i t, a_j -= s_j t, which keeps s'a = 0
        local curvature = max(P[i, i] + P[j, j] - 2 * s[i] * s[j] * P[i, j], 1e-12);
        local step = min((g_max - g_min) / curvature,
                        (s[i] > 0) ? C - a[i] : a[i],
                        (s[j] > 0) ? a[j] : C - a[j]);
        local delta_i, delta_j = s[i] * step, -s[j] * step;
        a[i] = a[i] + delta_i;
        a[j] = a[j] + delta_j;
        G .+= view(P, :, i) .* delta_i .+ view(P, :, j) .* delta_j;
    end
    return a;
end

#=

    SVC is the support vector classifier (section 19.7.5) trained in its dual form, with the kernel

    'kernel' (linear_kernel, polynomial_kernel, rbf_kernel or any function of two matrices) and the

    penalty 'C' of the soft margin. The classes are -1 and 1.

=#
mutable struct SVC
    kernel::Function
    C::Float64
    sv_idx::Vector{Int64}
    sv::Matrix{Float64}
    sv_y::Vector{Float64}
    alphas::Vector{Float64}
    w::Union{Nothing, Vector{Float64}}
    b::Float64

    SVC(;kernel::Function=linear_kernel, C::Real=1.0) = new(kernel, Float64(C), Int64[], zeros(0, 0), Float64[], Float64[], nothing, 0.0);
end

"""
    fit!(svc::SVC, X::AbstractMatrix, y::AbstractVector)

Train the classifier on the samples in the rows of X with the classes y in {-1, 1}.
"""
function fit!(svc::SVC, X::AbstractMatrix, y::AbstractVector)
    local Xf, yf = Matrix{Float64}(X), collect(Float64, y);
    local K = svc.kernel(Xf, Xf);
    local alphas = svm_dual_smo(K .* (yf * transpose(yf)), -ones(length(yf)), yf, svc.C);
    local sv = alphas .> 1e-5;
    svc.sv_idx = findall(sv);
    svc.sv, svc.sv_y, svc.alphas = Xf[sv, :], yf[sv], alphas[sv];
    svc.w = (svc.kernel === linear_kernel) ? vec(transpose(svc.alphas .* svc.sv_y) * svc.sv) : nothing;
    svc.b = mean(svc.sv_y[n] - sum(svc.alphas .* svc.sv_y .* K[svc.sv_idx[n], sv]) for n in 1:length(svc.alphas));
    return svc;
end

"""
    predict_score(svc::SVC, X::AbstractMatrix)

Return the signed distances (scores) of the samples in the rows of X from the separator.
"""
function predict_score(svc::SVC, X::AbstractMatrix)
    if (svc.w === nothing)
        return vec(transpose(svc.alphas .* svc.sv_y) * svc.kernel(svc.sv, Matrix{Float64}(X))) .+ svc.b;
    end
    return Matrix{Float64}(X) * svc.w .+ svc.b;
end

predict(svc::SVC, X::AbstractMatrix) = sign.(predict_score(svc, X));

#=

    SVR is the support vector regressor trained in its dual form, with the epsilon-insensitive loss.

=#
mutable struct SVR
    kernel::Function
    C::Float64
    epsilon::Float64
    sv::Matrix{Float64}
    alphas_p::Vector{Float64}
    alphas_n::Vector{Float64}
    w::Union{Nothing, Vector{Float64}}
    b::Float64

    SVR(;kernel::Function=linear_kernel, C::Real=1.0, epsilon::Real=0.1) =
        new(kernel, Float64(C), Float64(epsilon), zeros(0, 0), Float64[], Float64[], nothing, 0.0);
end

"""
    fit!(svr::SVR, X::AbstractMatrix, y::AbstractVector)

Train the regressor on the samples in the rows of X with the target values y.
"""
function fit!(svr::SVR, X::AbstractMatrix, y::AbstractVector)
    local Xf, yf = Matrix{Float64}(X), collect(Float64, y);
    local m = length(yf);
    local K = svr.kernel(Xf, Xf);
    local alphas = svm_dual_smo([K -K; -K K], vcat(-yf, yf) .+ svr.epsilon, vcat(ones(m), -ones(m)), svr.C);
    local a_p, a_n = alphas[1:m], alphas[(m + 1):end];
    local sv = (a_p .> 1e-5) .| (a_n .> 1e-5);
    local sv_idx, sv_y = findall(sv), yf[sv];
    svr.sv, svr.alphas_p, svr.alphas_n = Xf[sv, :], a_p[sv], a_n[sv];
    svr.w = (svr.kernel === linear_kernel) ? vec(transpose(svr.alphas_p .- svr.alphas_n) * svr.sv) : nothing;
    # on the support vectors the error is epsilon, above the tube if alpha_p > alpha_n and below it otherwise;
    # without support vectors all the points are inside the tube of the zero function, centred on their range
    svr.b = isempty(sv_idx) ? (maximum(yf) + minimum(yf)) / 2 : mean(sv_y[n] - sum((svr.alphas_p .- svr.alphas_n) .* K[sv_idx[n], sv]) - sign(svr.alphas_p[n] - svr.alphas_n[n]) * svr.epsilon
                for n in 1:length(sv_idx));
    return svr;
end

function predict(svr::SVR, X::AbstractMatrix)
    if (svr.w === nothing)
        return vec(transpose(svr.alphas_p .- svr.alphas_n) * svr.kernel(svr.sv, Matrix{Float64}(X))) .+ svr.b;
    end
    return Matrix{Float64}(X) * svr.w .+ svr.b;
end

#=

    MultiClassLearner extends the binary classifier 'clf' to many classes, by the one-vs-rest ("ovr")

    or the one-vs-one ("ovo") decision function.

=#
mutable struct MultiClassLearner
    clf::Any
    decision_function::String
    labels::AbstractVector
    classifiers::AbstractVector

    function MultiClassLearner(clf; decision_function::String="ovr")
        if (!(decision_function in ("ovr", "ovo")))
            error("MultiClassLearner(): the decision function must be either \"ovr\" or \"ovo\"!");
        end
        return new(clf, decision_function, [], []);
    end
end

"""
    fit!(mcl::MultiClassLearner, X::AbstractMatrix, y::AbstractVector)

Train one classifier per class (one-vs-rest) or one per pair of classes (one-vs-one).
"""
function fit!(mcl::MultiClassLearner, X::AbstractMatrix, y::AbstractVector)
    mcl.labels = sort(unique(y));
    mcl.classifiers = [];
    if (mcl.decision_function == "ovr")
        for label in mcl.labels
            push!(mcl.classifiers, fit!(deepcopy(mcl.clf), X, [(v == label) ? 1.0 : -1.0 for v in y]));
        end
    else
        for i in 1:length(mcl.labels), j in (i + 1):length(mcl.labels)
            local idx = findall(v -> v == mcl.labels[i] || v == mcl.labels[j], y);
            push!(mcl.classifiers, fit!(deepcopy(mcl.clf), X[idx, :], [(v == mcl.labels[j]) ? 1.0 : -1.0 for v in y[idx]]));
        end
    end
    return mcl;
end

"""
    predict(mcl::MultiClassLearner, X::AbstractMatrix)

Return the predicted classes of the samples in the rows of X.
"""
function predict(mcl::MultiClassLearner, X::AbstractMatrix)
    local n, n_class = size(X, 1), length(mcl.labels);
    local scores = zeros(n, n_class);
    if (mcl.decision_function == "ovr")
        for i in 1:n_class
            scores[:, i] = predict_score(mcl.classifiers[i], X);
        end
    else
        local id = 0;
        for i in 1:n_class, j in (i + 1):n_class
            id = id + 1;
            local res = predict(mcl.classifiers[id], X);
            scores[res .< 0, i] .+= 1.0;
            scores[res .> 0, j] .+= 1.0;
        end
    end
    return [mcl.labels[argmax(scores[r, :])] for r in 1:n];
end

#=

    LogisticLinearLearner is the linear classifier with the logistic threshold (section 19.6.5),

    trained by gradient descent on the squared error loss.

=#
struct LogisticLinearLearner <: AbstractLearner
    dataset::DataSet
    weights::Vector{Float64}

    function LogisticLinearLearner(dataset::DataSet; learning_rate::Float64=0.01, epochs::Int64=100, rng::AbstractRNG=RandomDeviceInstance)
        local examples = [Float64.(vcat(1.0, dataset.examples[r, dataset.inputs])) for r in 1:size(dataset.examples, 1)];
        local targets = [Float64(dataset.examples[r, dataset.target]) for r in 1:size(dataset.examples, 1)];
        local w = [-0.5 + rand(rng) for _ in 1:(length(dataset.inputs) + 1)];
        for _ in 1:epochs
            local y = [sigmoid(dot(w, x)) for x in examples];
            local delta = (targets .- y) .* sigmoid_derivative.(y);
            w = w .+ learning_rate .* (sum(delta[r] .* examples[r] for r in 1:length(examples)) ./ length(examples));
        end
        return new(dataset, w);
    end
end

predict(lll::LogisticLinearLearner, example::AbstractVector) = sigmoid(dot(lll.weights, vcat(1.0, Float64.(example[lll.dataset.inputs]))));

"""
    WeightedLearner(learner)

Return the function (dataset, weights) -> learner(dataset with the examples replicated in
proportion to the weights), which gives a weight to each example of a learner without weights.
"""
WeightedLearner(learner) = ((dataset::DataSet, weights::AbstractVector) -> learner(reweighted_dataset(dataset, weights)));

"""
    gaussian_mixture_em(data::AbstractMatrix, k::Int64; epsilon::Float64=1e-4, max_iterations::Int64=100, rng::AbstractRNG=RandomDeviceInstance)

Fit a mixture of 'k' Gaussians to the points in the rows of 'data' by the EM algorithm (section 20.3.1):
the E-step computes the responsibilities p_ij = P(C = i | x_j), the M-step refits the weight, mean and
covariance of each component to the weighted points, until the log likelihood improves by less
than 'epsilon'. Return a Dict with the "weights", "means" (k x d), "covariances" and "responsibilities" (n x k).
"""
function gaussian_mixture_em(data::AbstractMatrix, k::Int64; epsilon::Float64=1e-4, max_iterations::Int64=100, rng::AbstractRNG=RandomDeviceInstance)
    local X = Matrix{Float64}(data);
    local n, d = size(X);
    local density = function(mean, covariance)
        local diff = X .- transpose(mean);
        return vec(exp.(-0.5 .* sum((diff * inv(covariance)) .* diff, dims=2))) ./ sqrt((2 * pi)^d * det(covariance));
    end
    # uniform weights, the means at k distinct random points, the covariances at the sample covariance
    local weights = fill(1 / k, k);
    local means = X[randperm(rng, n)[1:k], :];
    local covariances = [cov(X) for _ in 1:k];
    local log_likelihood = -Inf;
    local responsibilities = zeros(n, k);
    for _ in 1:max_iterations
        # E-step: p_ij = alpha P(x_j | C = i) P(C = i)
        for i in 1:k
            responsibilities[:, i] = weights[i] .* density(means[i, :], covariances[i]);
        end
        local point_likelihoods = vec(sum(responsibilities, dims=2));
        responsibilities ./= point_likelihoods;
        # M-step
        local counts = vec(sum(responsibilities, dims=1));
        weights = counts ./ n;
        means = (transpose(responsibilities) * X) ./ counts;
        for i in 1:k
            local diff = X .- transpose(means[i, :]);
            # regularize the covariance against the degenerate maximum with zero variance
            covariances[i] = (transpose(diff .* responsibilities[:, i]) * diff) ./ counts[i] .+ 1e-6 .* Matrix{Float64}(I, d, d);
        end
        local new_log_likelihood = sum(log.(point_likelihoods));
        if (abs(new_log_likelihood - log_likelihood) < epsilon)
            break;
        end
        log_likelihood = new_log_likelihood;
    end
    return Dict("weights"=>weights, "means"=>means, "covariances"=>covariances, "responsibilities"=>responsibilities);
end

"""
    naive_bayes_em(data::AbstractMatrix, k::Int64; epsilon::Float64=1e-4, max_iterations::Int64=100, rng::AbstractRNG=RandomDeviceInstance, initial_probabilities=nothing, initial_weights=nothing)

Learn by the EM algorithm (section 20.3.2) a naive Bayes model with a hidden class of 'k' values from the
binary feature vectors in the rows of 'data', e.g., the bags of candy, starting from the k x d matrix
'initial_probabilities' if given, otherwise from random distinct components, and from the class weights
'initial_weights' if given, otherwise uniform. Return a Dict with the class "weights", the "probabilities"
(k x d, P(feature f = 1 | class i)) and the "responsibilities" of the last expectation step.
"""
function naive_bayes_em(data::AbstractMatrix, k::Int64; epsilon::Float64=1e-4, max_iterations::Int64=100, rng::AbstractRNG=RandomDeviceInstance,
                        initial_probabilities::Union{Nothing, AbstractMatrix}=nothing, initial_weights::Union{Nothing, AbstractVector}=nothing)
    local X = Matrix{Float64}(data);
    local n, d = size(X);
    local weights = (initial_weights === nothing) ? fill(1 / k, k) : collect(Float64, initial_weights);
    # the components must start out distinct, as a symmetric start is a fixed point of EM
    local theta = (initial_probabilities === nothing) ? 0.25 .+ 0.5 .* rand(rng, k, d) : Matrix{Float64}(initial_probabilities);
    local log_likelihood = -Inf;
    local responsibilities = zeros(n, k);
    for _ in 1:max_iterations
        for i in 1:k
            responsibilities[:, i] = weights[i] .* vec(prod(transpose(theta[i, :]).^X .* (1 .- transpose(theta[i, :])).^(1 .- X), dims=2));
        end
        local point_likelihoods = vec(sum(responsibilities, dims=2));
        responsibilities ./= point_likelihoods;
        local counts = vec(sum(responsibilities, dims=1));
        weights = counts ./ n;
        theta = clamp.((transpose(responsibilities) * X) ./ counts, 1e-9, 1 - 1e-9);
        local new_log_likelihood = sum(log.(point_likelihoods));
        if (abs(new_log_likelihood - log_likelihood) < epsilon)
            break;
        end
        log_likelihood = new_log_likelihood;
    end
    return Dict("weights"=>weights, "probabilities"=>theta, "responsibilities"=>responsibilities);
end
