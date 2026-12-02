using Test;

using Random;

using LinearAlgebra;

using aima;

# The following deep learning tests are ported from the aima-python tests of deep_learning.py

iris_tests = [([5.0, 3.1, 0.9, 0.1], 1), ([5.1, 3.5, 1.0, 0.0], 1), ([4.9, 3.3, 1.1, 0.1], 1),
            ([6.0, 3.0, 4.0, 1.1], 2), ([6.1, 2.2, 3.5, 1.0], 2), ([5.9, 2.5, 3.3, 1.1], 2),
            ([7.5, 4.1, 6.2, 2.3], 3), ([7.3, 4.0, 6.1, 2.4], 3), ([7.0, 3.3, 6.1, 2.5], 3)];

function iris_dataset()
    local iris = DataSet(name="iris", examples="./aima-data/iris.csv");
    classes_to_numbers(iris, map(SubString{String}, ["setosa", "versicolor", "virginica"]));
    return iris;
end

let iris = iris_dataset()
    local nnl_gd = train!(DeepNeuralNetworkLearner(iris, [4], l_rate=0.15, epochs=100, rng=MersenneTwister(1)));
    @test grade_learner(nnl_gd, iris_tests) > 0.7;
    @test error_ratio(nnl_gd, iris) < 0.15;
    local nnl_adam = train!(DeepNeuralNetworkLearner(iris, [4], l_rate=0.001, epochs=200, optimizer=adam, rng=MersenneTwister(1)));
    @test grade_learner(nnl_adam, iris_tests) > 0.7;
    @test error_ratio(nnl_adam, iris) < 0.15;
end

let iris = iris_dataset()
    local pl_gd = train!(DeepPerceptronLearner(iris, l_rate=0.01, epochs=100, rng=MersenneTwister(1)));
    @test grade_learner(pl_gd, iris_tests) == 1;
    @test error_ratio(pl_gd, iris) < 0.2;
    local pl_adam = train!(DeepPerceptronLearner(iris, l_rate=0.01, epochs=100, optimizer=adam, rng=MersenneTwister(1)));
    @test grade_learner(pl_adam, iris_tests) == 1;
    @test error_ratio(pl_adam, iris) < 0.2;
end

# the activations and their derivatives
@test Sigmoid()(0) == 0.5 && derivative(Sigmoid(), 0.5) == 0.25;
@test ReLU()(-1) == 0 && ReLU()(2) == 2 && derivative(ReLU(), 2) == 1.0;
@test LeakyReLU()(-1) == -0.01 && ELU()(1) == 1 && Tanh()(0) == 0.0;
@test SoftMax()([0.0, 0.0]) == [0.5, 0.5];

# the layers
# [Equation 21.8] the kernel is not flipped, and an even kernel covers one element more to the right
@test conv1D([1, 2, 3], [0, 1, 0.5]) == [2.0, 3.5, 3.0];
@test conv1D([1, 2, 3, 4, 5], [1, 1]) == [3, 5, 7, 9, 5];
@test conv1D([1, 2, 3, 4], [1, 0, -1]) == [-2, -2, -2, 3];
@test conv1D([1, 2, 3, 4], [1, -1]) == [-1, -1, -1, 4];
let conv = ConvLayer1D(2, kernel_size=3), pool = MaxPoolingLayer1D(2, kernel_size=2)
    @test length(forward!(conv, [[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])[1]) == 3;
    @test forward!(pool, [[1.0, 3.0, 2.0], [4.0, 0.0, 5.0]]) == [[3.0, 3.0], [4.0, 5.0]];
end
let bn = BatchNormalizationLayer(3)
    bn.weights = [1.0, 0.5];
    local out = forward!(bn, [1.0, 2.0, 3.0]);
    @test out[2] == 0.5 && out[1] < 0.5 < out[3];
end
@test forward!(OutputLayer(2), [1.0, 1.0]) == [0.5, 0.5];
@test length(get_batch(reshape(collect(1:10), 5, 2), 2)) == 3;

# [Section 21.4] stochastic gradient descent on a perceptron for the iris dataset
let iris = iris_dataset(), rng = MersenneTwister(1)
    local net = AbstractLayer[InputLayer(4), DenseLayer(4, 3, rng=rng)];
    local before = sum(back_propagation(init_examples(iris.examples, iris.inputs, iris.target, 3)..., net, mean_squared_error_loss)[2]);
    @test stochastic_gradient_descent(iris, net, mean_squared_error_loss, epochs=50, l_rate=0.01, batch_size=5, rng=rng) === net;
    local after = sum(back_propagation(init_examples(iris.examples, iris.inputs, iris.target, 3)..., net, mean_squared_error_loss)[2]);
    @test after < before / 2;
end

# [Section 21.6] a simple recurrent network learns to recognize the binary sequences that start with 1,
# which needs the memory of the first element until the end of the sequence
let sequences = [[[Float64(b)] for b in digits(n, base=2, pad=5)] for n in 0:31]
    local labels = [Float64(s[1][1]) for s in sequences];
    local rnn = SimpleRNNLearner((sequences, labels), hidden_size=8, epochs=300, l_rate=0.1, rng=MersenneTwister(1));
    @test count((predict(rnn, s) > 0.5) == (l == 1) for (s, l) in zip(sequences, labels)) == 32;
    @test 0 < predict(rnn, sequences[1]) < 1;
end

# [Section 21.7.1] a linear autoencoder with 2 units reconstructs the points of a plane in 4 dimensions
let rng = MersenneTwister(1), u = [1.0, 0.0, 1.0, 0.0] ./ sqrt(2), v = [0.0, 1.0, 0.0, -1.0] ./ sqrt(2)
    local inputs = [a .* u .+ b .* v for (a, b) in zip(randn(rng, 50), randn(rng, 50))];
    local untrained = AutoencoderLearner(inputs, 2, epochs=0, rng=MersenneTwister(2));
    local al = AutoencoderLearner(inputs, 2, epochs=300, l_rate=0.01, batch_size=5, rng=MersenneTwister(2));
    @test length(encode(al, inputs[1])) == 2 && length(predict(al, inputs[1])) == 4;
    @test reconstruction_error(al, inputs) < 1e-3 < reconstruction_error(untrained, inputs);
    # a point off the plane is not reconstructed
    @test norm(predict(al, [1.0, 0.0, -1.0, 0.0]) - [1.0, 0.0, -1.0, 0.0]) > 0.5;
end

# edge cases

# a kernel of one element scales the input, a kernel longer than the input keeps the length of the
# input (equation 21.8 with zero padding)
@test conv1D([1.0, 2.0, 3.0], [1.0]) == [1.0, 2.0, 3.0];
@test conv1D([1.0, 2.0, 3.0], [0.0]) == [0.0, 0.0, 0.0];
@test conv1D([1.0], [1.0, 1.0, 1.0]) == [1.0];
@test conv1D([1, 2, 3], [1, 2, 3, 4, 5]) == [26, 20, 14];

# max pooling with a window of 1 is the identity, with a window as long as the channel its maximum
@test forward!(MaxPoolingLayer1D(1, kernel_size=1), [[1.0, 3.0, 2.0]]) == [[1.0, 3.0, 2.0]];
@test forward!(MaxPoolingLayer1D(1, kernel_size=3), [[1.0, 3.0, 2.0]]) == [[3.0]];

# batch normalization of a constant input: every value is the shift
let bn = BatchNormalizationLayer(3)
    bn.weights = [1.0, 0.5];
    @test forward!(bn, [2.0, 2.0, 2.0]) == [0.5, 0.5, 0.5];
end

# batches larger than the examples give one batch, batches of 1 one per example
@test length(get_batch(reshape(collect(1:10), 5, 2), 10)) == 1;
@test length(get_batch(reshape(collect(1:10), 5, 2), 1)) == 5;

# 0 epochs leave the weights as they are, for both optimizers
let iris = iris_dataset()
    for optimizer in (stochastic_gradient_descent, adam)
        local net = AbstractLayer[InputLayer(4), DenseLayer(4, 3, rng=MersenneTwister(1))];
        local weights = copy(net[2].weights);
        optimizer(iris, net, mean_squared_error_loss, epochs=0, rng=MersenneTwister(1));
        @test net[2].weights == weights;
    end
end

# an untrained recurrent network on the empty sequence: the hidden state is 0 and the output sigmoid(0)
let rnn = SimpleRNNLearner(([[[0.0]], [[1.0]]], [0.0, 1.0]), hidden_size=2, epochs=0, rng=MersenneTwister(1))
    @test predict(rnn, []) == 0.5;
end

# a network with no layer above the inputs is the identity, and a dense layer of zero weights gives
# the activation of 0 whatever the input
@test forward!(InputLayer(3), [1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0];
let layer = DenseLayer(3, 2, rng=MersenneTwister(1))
    layer.weights = zeros(2, 3);
    @test forward!(layer, [5.0, -1.0, 2.0]) == [0.5, 0.5];
end

# the optimizers on a data set of a single example of class 2 (of 2): the loss of the example falls,
# and the trained network predicts its class
let ds = DataSet(examples=[0.3 0.8 2], attributes=[1, 2, 3], target=3)
    ds.values[3] = [1, 2];
    for optimizer in (stochastic_gradient_descent, adam), seed in 1:3
        local net = AbstractLayer[InputLayer(2), DenseLayer(2, 2, rng=MersenneTwister(seed))];
        local inputs, targets = init_examples(ds.examples, ds.inputs, ds.target, 2);
        local before = last(back_propagation(inputs, targets, net, mean_squared_error_loss));
        optimizer(ds, net, mean_squared_error_loss, epochs=200, l_rate=0.1, rng=MersenneTwister(seed));
        @test last(back_propagation(inputs, targets, net, mean_squared_error_loss)) < before;
        local learner = DeepPerceptronLearner(ds, epochs=300, l_rate=0.5, batch_size=1, optimizer=optimizer, rng=MersenneTwister(seed));
        train!(learner);
        @test predict(learner, [0.3, 0.8]) == 2;
    end
end

# a recurrent network on sequences of a single element separates the two classes
let rnn = SimpleRNNLearner(([[[0.0]], [[1.0]]], [0.0, 1.0]), hidden_size=2, epochs=300, l_rate=0.5, rng=MersenneTwister(1))
    @test predict(rnn, [[1.0]]) > 0.5 > predict(rnn, [[0.0]]);
end

# an autoencoder of a single input reconstructs it, and with 0 epochs keeps the weights drawn for it
let x = [1.0, -2.0, 0.5]
    local al = AutoencoderLearner([x], 2, epochs=500, l_rate=0.05, batch_size=1, rng=MersenneTwister(3));
    @test reconstruction_error(al, [x]) < 1e-3;
    local untrained = AutoencoderLearner([x], 2, epochs=0, rng=MersenneTwister(3));
    local rng = MersenneTwister(3);
    @test untrained.net[2].weights == DenseLayer(3, 2, rng=rng).weights && untrained.net[3].weights == DenseLayer(2, 3, rng=rng).weights;
end
