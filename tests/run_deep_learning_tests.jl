include("../aima.jl");

using Test;

using Random;

using Main.aima;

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
@test conv1D([1, 2, 3], [0, 1, 0.5]) == [1.0, 2.5, 4.0];
@test conv1D([1, 2, 3, 4, 5], [1, 1]) == [1, 3, 5, 7, 9];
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
