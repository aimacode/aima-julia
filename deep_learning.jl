
export Activation, Sigmoid, ReLU, ELU, LeakyReLU, Tanh, SoftMax, SoftPlus, Linear, derivative,
        AbstractLayer, InputLayer, OutputLayer, DenseLayer, ConvLayer1D, MaxPoolingLayer1D,
        BatchNormalizationLayer, forward!,
        gaussian_kernel, conv1D, mean_squared_error_loss, init_examples, get_batch,
        back_propagation, stochastic_gradient_descent, adam,
        DeepNeuralNetworkLearner, DeepPerceptronLearner, train!;

#=

    Deep learning (Chapter 21 of the 4th edition): networks of layers trained by back-propagation

    with stochastic gradient descent or Adam. The parts of aima-python that rely on Keras (the

    recurrent network and the autoencoder) are not ported.

=#

abstract type Activation end;

struct Sigmoid <: Activation end
struct ReLU <: Activation end
struct ELU <: Activation
    alpha::Float64
    ELU(;alpha::Float64=0.01) = new(alpha);
end
struct LeakyReLU <: Activation
    alpha::Float64
    LeakyReLU(;alpha::Float64=0.01) = new(alpha);
end
struct Tanh <: Activation end
struct SoftMax <: Activation end
struct SoftPlus <: Activation end
struct Linear <: Activation end

(a::Sigmoid)(x::Real) = 1 / (1 + exp(-x));
(a::ReLU)(x::Real) = max(0, x);
(a::ELU)(x::Real) = (x > 0) ? x : a.alpha * (exp(x) - 1);
(a::LeakyReLU)(x::Real) = max(x, a.alpha * x);
(a::Tanh)(x::Real) = tanh(x);
(a::SoftMax)(x::AbstractVector) = exp.(x) ./ sum(exp.(x));
(a::SoftPlus)(x::Real) = log(1 + exp(x));
(a::Linear)(x) = x;

"""
    derivative(a::Activation, value)

Return the derivative of the activation, given the output 'value' of the unit for the sigmoid,
ReLU, ELU, leaky ReLU and tanh, and given the input for the softplus.
"""
derivative(a::Sigmoid, value::Real) = value * (1 - value);
derivative(a::ReLU, value::Real) = (value > 0) ? 1.0 : 0.0;
derivative(a::ELU, value::Real) = (value > 0) ? 1.0 : a.alpha * exp(value);
derivative(a::LeakyReLU, value::Real) = (value > 0) ? 1.0 : a.alpha;
derivative(a::Tanh, value::Real) = 1 - value^2;
derivative(a::SoftMax, x) = ones(size(x));
derivative(a::SoftPlus, x::Real) = 1 / (1 + exp(-x));
derivative(a::Linear, x) = (x isa Real) ? 1.0 : ones(size(x));

abstract type AbstractLayer end;

"""
    forward!(layer::AbstractLayer, inputs)

Return the outputs of the layer for the given inputs, keeping them (and the inputs) in the layer.
"""
function forward! end

mutable struct InputLayer <: AbstractLayer
    values::Vector{Float64}
    InputLayer(size::Int64=3) = new(zeros(size));
end

function forward!(layer::InputLayer, inputs::AbstractVector)
    length(inputs) == length(layer.values) || error("forward!(): the input has the wrong size!");
    layer.values = collect(Float64, inputs);
    return layer.values;
end

# The softmax output layer (section 21.2.2).
mutable struct OutputLayer <: AbstractLayer
    values::Vector{Float64}
    activation::Activation
    OutputLayer(size::Int64=3; activation::Activation=SoftMax()) = new(zeros(size), activation);
end

function forward!(layer::OutputLayer, inputs::AbstractVector)
    length(inputs) == length(layer.values) || error("forward!(): the input has the wrong size!");
    layer.values = layer.activation(collect(Float64, inputs));
    return layer.values;
end

# A dense layer: each of its units applies the activation to the weighted sum of the inputs.
mutable struct DenseLayer <: AbstractLayer
    weights::Matrix{Float64}
    activation::Activation
    inputs::Vector{Float64}
    values::Vector{Float64}

    function DenseLayer(in_size::Int64=3, out_size::Int64=3; activation::Activation=Sigmoid(), rng::AbstractRNG=RandomDeviceInstance)
        return new(rand(rng, out_size, in_size) .- 0.5, activation, zeros(in_size), zeros(out_size));
    end
end

function forward!(layer::DenseLayer, inputs::AbstractVector)
    layer.inputs = collect(Float64, inputs);
    layer.values = layer.activation.(layer.weights * layer.inputs);
    return layer.values;
end

"""
    gaussian_kernel(size::Int64=3)

Return a 1D Gaussian kernel of the given size, centred in the middle, with deviation 0.1.
"""
gaussian_kernel(size::Int64=3) = [gaussian((size - 1) / 2, 0.1, x) for x in 0:(size - 1)];

"""
    conv1D(x::AbstractVector, k::AbstractVector)

Return the 1D convolution of 'x' with the kernel 'k', of the length of the longer of the two and
centred as the full convolution (numpy.convolve with mode "same").
"""
function conv1D(x::AbstractVector, k::AbstractVector)
    local n, m = length(x), length(k);
    local full = [sum(x[i] * k[j - i + 1] for i in max(1, j - m + 1):min(j, n)) for j in 1:(n + m - 1)];
    local start = div(min(n, m) - 1, 2);
    return full[(start + 1):(start + max(n, m))];
end

# A 1D convolution layer: each unit convolves its channel with a Gaussian kernel.
mutable struct ConvLayer1D <: AbstractLayer
    kernels::Vector{Vector{Float64}}
    values::Vector{Vector{Float64}}
    ConvLayer1D(size::Int64=3; kernel_size::Int64=3) = new([gaussian_kernel(kernel_size) for _ in 1:size], [Float64[] for _ in 1:size]);
end

function forward!(layer::ConvLayer1D, features::AbstractVector)
    length(features) == length(layer.kernels) || error("forward!(): the input has the wrong number of channels!");
    layer.values = [conv1D(f, k) for (f, k) in zip(features, layer.kernels)];
    return layer.values;
end

# A 1D max pooling layer: each unit takes the maxima of its channel over windows of 'kernel_size'.
mutable struct MaxPoolingLayer1D <: AbstractLayer
    kernel_size::Int64
    values::Vector{Vector{Float64}}
    MaxPoolingLayer1D(size::Int64=3; kernel_size::Int64=3) = new(kernel_size, [Float64[] for _ in 1:size]);
end

function forward!(layer::MaxPoolingLayer1D, features::AbstractVector)
    length(features) == length(layer.values) || error("forward!(): the input has the wrong number of channels!");
    local k = layer.kernel_size;
    layer.values = [[maximum(f[i:(i + k - 1)]) for i in 1:(length(f) - k + 1)] for f in features];
    return layer.values;
end

# The batch normalization layer (section 21.3.3), with the weights [beta, gamma].
mutable struct BatchNormalizationLayer <: AbstractLayer
    weights::Vector{Float64}
    eps::Float64
    values::Vector{Float64}
    BatchNormalizationLayer(size::Int64; eps::Float64=0.001) = new([0.0, 0.0], eps, zeros(size));
end

function forward!(layer::BatchNormalizationLayer, inputs::AbstractVector)
    local mu = mean(inputs);
    local stderr = std(inputs);
    layer.values = [(x - mu) * layer.weights[1] / sqrt(layer.eps + stderr^2) + layer.weights[2] for x in inputs];
    return layer.values;
end

"""
    mean_squared_error_loss(x::AbstractVector, y::AbstractVector)

Return the mean of the squared differences of 'x' and 'y'.
"""
mean_squared_error_loss(x::AbstractVector, y::AbstractVector) = sum((x .- y).^2) / length(x);

"""
    init_examples(examples::AbstractMatrix, idx_i::AbstractVector, idx_t::Int64, o_units::Int64)

Return the inputs and the targets of the examples (rows), the targets one-hot encoded when
there are many output units.
"""
function init_examples(examples::AbstractMatrix, idx_i::AbstractVector, idx_t::Int64, o_units::Int64)
    local inputs = [collect(Float64, examples[r, idx_i]) for r in 1:size(examples, 1)];
    local targets = [(o_units > 1) ? [Float64(c == examples[r, idx_t]) for c in 1:o_units] : [Float64(examples[r, idx_t])]
                    for r in 1:size(examples, 1)];
    return inputs, targets;
end

"""
    get_batch(examples::AbstractMatrix, batch_size::Int64=1)

Return the batches of 'batch_size' consecutive examples.
"""
get_batch(examples::AbstractMatrix, batch_size::Int64=1) =
    [examples[i:min(i + batch_size - 1, size(examples, 1)), :] for i in 1:batch_size:size(examples, 1)];

"""
    back_propagation(inputs::AbstractVector, targets::AbstractVector, net::AbstractVector, loss::Function)

Return the gradients of the weights of the dense layers of the network (nothing for the other
layers) summed over the batch of inputs and targets, and the loss of the batch, by the
back-propagation algorithm (section 21.4).
"""
function back_propagation(inputs::AbstractVector, targets::AbstractVector, net::AbstractVector, loss::Function)
    local gradients = Any[(layer isa DenseLayer) ? zeros(size(layer.weights)) : nothing for layer in net];
    local batch_loss = 0.0;
    for (x, t) in zip(inputs, targets)
        local out = x;
        for layer in net[2:end]
            out = forward!(layer, out);
        end
        batch_loss = batch_loss + loss(t, out);
        local previous = out .- t;
        for i in length(net):-1:2
            local layer = net[i];
            local delta = previous .* [derivative(layer.activation, v) for v in layer.values];
            previous = vec(transpose(delta) * layer.weights);
            gradients[i] .+= delta * transpose(layer.inputs);
        end
    end
    return gradients, batch_loss;
end

"""
    stochastic_gradient_descent(dataset::DataSet, net::AbstractVector, loss::Function; epochs::Int64=1000, l_rate::Float64=0.01, batch_size::Int64=1, verbose::Bool=false, rng::AbstractRNG=RandomDeviceInstance)

Train the network on the dataset by minibatch stochastic gradient descent (section 21.4) and return it.
"""
function stochastic_gradient_descent(dataset::DataSet, net::AbstractVector, loss::Function; epochs::Int64=1000, l_rate::Float64=0.01,
                                    batch_size::Int64=1, verbose::Bool=false, rng::AbstractRNG=RandomDeviceInstance)
    local o_units = length(last(net).values);
    for e in 1:epochs
        local total_loss = 0.0;
        local examples = dataset.examples[randperm(rng, size(dataset.examples, 1)), :];
        for batch in get_batch(examples, batch_size)
            local inputs, targets = init_examples(batch, dataset.inputs, dataset.target, o_units);
            local gs, batch_loss = back_propagation(inputs, targets, net, loss);
            for (layer, g) in zip(net, gs)
                (g === nothing) || (layer.weights .-= l_rate .* g);
            end
            total_loss = total_loss + batch_loss;
        end
        verbose && println("epoch:", e, ", total_loss:", total_loss);
    end
    return net;
end

"""
    adam(dataset::DataSet, net::AbstractVector, loss::Function; epochs::Int64=1000, rho::Tuple=(0.9, 0.999), delta::Float64=1e-8, l_rate::Float64=0.001, batch_size::Int64=1, verbose::Bool=false, rng::AbstractRNG=RandomDeviceInstance)

Train the network on the dataset by the Adam optimizer (section 21.4) and return it.
"""
function adam(dataset::DataSet, net::AbstractVector, loss::Function; epochs::Int64=1000, rho::Tuple=(0.9, 0.999), delta::Float64=1e-8,
            l_rate::Float64=0.001, batch_size::Int64=1, verbose::Bool=false, rng::AbstractRNG=RandomDeviceInstance)
    local o_units = length(last(net).values);
    local s = Any[(layer isa DenseLayer) ? zeros(size(layer.weights)) : nothing for layer in net];
    local r = deepcopy(s);
    local t = 0;
    for e in 1:epochs
        local total_loss = 0.0;
        local examples = dataset.examples[randperm(rng, size(dataset.examples, 1)), :];
        for batch in get_batch(examples, batch_size)
            t = t + 1;
            local inputs, targets = init_examples(batch, dataset.inputs, dataset.target, o_units);
            local gs, batch_loss = back_propagation(inputs, targets, net, loss);
            for (i, (layer, g)) in enumerate(zip(net, gs))
                if (!(g === nothing))
                    s[i] = rho[1] .* s[i] .+ (1 - rho[1]) .* g;
                    r[i] = rho[2] .* r[i] .+ (1 - rho[2]) .* g.^2;
                    local s_hat = s[i] ./ (1 - rho[1]^t);
                    local r_hat = r[i] ./ (1 - rho[2]^t);
                    layer.weights .-= l_rate .* s_hat ./ (sqrt.(r_hat) .+ delta);
                end
            end
            total_loss = total_loss + batch_loss;
        end
        verbose && println("epoch:", e, ", total_loss:", total_loss);
    end
    return net;
end

#=

    DeepNeuralNetworkLearner is a dense multilayer network with the given hidden layers, trained

    by 'optimizer' (stochastic_gradient_descent or adam) on the squared error loss; it predicts

    the class (from 1) of the output unit with the largest value.

=#
mutable struct DeepNeuralNetworkLearner <: AbstractLearner
    dataset::DataSet
    net::Vector{AbstractLayer}
    l_rate::Float64
    epochs::Int64
    batch_size::Int64
    optimizer::Function
    loss::Function
    rng::AbstractRNG

    function DeepNeuralNetworkLearner(dataset::DataSet, hidden_layer_sizes::AbstractVector; l_rate::Float64=0.01, epochs::Int64=1000,
                                    batch_size::Int64=10, optimizer::Function=stochastic_gradient_descent,
                                    loss::Function=mean_squared_error_loss, rng::AbstractRNG=RandomDeviceInstance)
        local sizes = vcat(length(dataset.inputs), hidden_layer_sizes, length(dataset.values[dataset.target]));
        local net = AbstractLayer[InputLayer(first(sizes))];
        for i in 1:(length(sizes) - 1)
            push!(net, DenseLayer(sizes[i], sizes[i + 1], rng=rng));
        end
        return new(dataset, net, l_rate, epochs, batch_size, optimizer, loss, rng);
    end
end

"""
    DeepPerceptronLearner(dataset::DataSet; kwargs...)

Return the single-layer network (a perceptron with the sigmoid) trained as a DeepNeuralNetworkLearner.
"""
DeepPerceptronLearner(dataset::DataSet; kwargs...) = DeepNeuralNetworkLearner(dataset, Int64[]; kwargs...);

"""
    train!(learner::DeepNeuralNetworkLearner)

Train the network of the learner on its dataset and return the learner.
"""
function train!(learner::DeepNeuralNetworkLearner)
    learner.optimizer(learner.dataset, learner.net, learner.loss, epochs=learner.epochs, l_rate=learner.l_rate,
                    batch_size=learner.batch_size, rng=learner.rng);
    return learner;
end

function predict(learner::DeepNeuralNetworkLearner, example::AbstractVector)
    local out = collect(Float64, example[1:length(learner.dataset.inputs)]);
    for layer in learner.net[2:end]
        out = forward!(layer, out);
    end
    return argmax(out);
end
