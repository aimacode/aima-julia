using Test;

using Random;

using LinearAlgebra;

using aima;

# Tests of the exercises of chapter 18 (Learning from Examples), 3rd edition.

# the depth and the number of leaves of a decision tree
tree_depth(t::aima.DecisionLeafNode) = 0;
tree_depth(t::aima.DecisionForkNode) = 1 + maximum(tree_depth(b) for b in values(t.branches));
tree_leaves(t::aima.DecisionLeafNode) = 1;
tree_leaves(t::aima.DecisionForkNode) = sum(tree_leaves(b) for b in values(t.branches));

# the entropy of a sequence of outputs and the information gain of an attribute, as the test computes them
entropy(ys) = -sum((c / length(ys)) * log2(c / length(ys)) for c in (count(==(v), ys) for v in unique(ys)));
gain(X, ys, a) = entropy(ys) - sum((count(==(v), X[:, a]) / length(ys)) * entropy(ys[X[:, a] .== v]) for v in unique(X[:, a]));

# the hard-threshold perceptron learning rule w <- w + alpha (y - h_w(x)) x, with the dummy input x_0 = 1;
# return the weights and whether the last epoch classified all the examples correctly
function threshold_perceptron(X::AbstractMatrix, y::AbstractVector; w0::Real=0.0, alpha::Real=0.1, epochs::Int64=1000)
    local Xb = hcat(ones(size(X, 1)), Float64.(X));
    local w = fill(Float64(w0), size(Xb, 2));
    local h(x) = (dot(w, x) >= 0) ? 1 : 0;
    local all_correct = false;
    for _ in 1:epochs
        all_correct = true;
        for r in 1:size(Xb, 1)
            local e = y[r] - h(Xb[r, :]);
            if (e != 0)
                all_correct = false;
                w = w .+ alpha * e .* Xb[r, :];
            end
        end
        all_correct && break;
    end
    return w, all_correct;
end

# 18-Learning-From-Examples/ex_8
@testset "ch18_ex8" begin
    local X = [1 0 0; 1 0 1; 0 1 0; 1 1 1; 1 1 0];
    local y = [0, 0, 0, 1, 1];
    local ds = DataSet(examples=hcat(X, y), attributes_names=["A1", "A2", "A3", "y"], target=4);
    local gains = [gain(X, y, a) for a in 1:3];
    # the library computes the same gains
    @test all(isapprox(aima.information_gain(ds, a, ds.examples), gains[a], atol=1e-12) for a in 1:3);
    local tree = decision_tree_learning(ds, ds.examples, ds.inputs);
    @test tree isa aima.DecisionForkNode && tree.attribute == argmax(gains);
    @test all(classify(tree, ds.examples[r, :]) == y[r] for r in 1:5);
end

# 18-Learning-From-Examples/ex_10
@testset "ch18_ex10" begin
    local X = reduce(vcat, [[a b c] for a in 0:1 for b in 0:1 for c in 0:1]);
    local y = [xor(X[r, 1], X[r, 2], X[r, 3]) for r in 1:8];
    local ds = DataSet(examples=hcat(X, y), target=4);
    # every attribute has gain 0 at the root, whichever is chosen the tree is complete
    @test all(abs(gain(X, y, a)) < 1e-12 for a in 1:3);
    local tree = decision_tree_learning(ds, ds.examples, ds.inputs);
    @test all(classify(tree, ds.examples[r, :]) == y[r] for r in 1:8);
    @test tree_depth(tree) == 3 && tree_leaves(tree) == 8;
end

# the majority classifier, as a learner of the given size for cross_validation()
struct MajorityClassifier <: aima.AbstractLearner
    answer::Any
end

MajorityClassifier(ds::DataSet, size::Int64) = MajorityClassifier(PluralityLearner(ds).most_popular);

aima.predict(m::MajorityClassifier, example::AbstractVector) = m.answer;

# 18-Learning-From-Examples/ex_14
@testset "ch18_ex14" begin
    local ds = DataSet(examples=hcat(zeros(Int64, 200), vcat(ones(Int64, 100), zeros(Int64, 100))), target=2);
    # with k = 200 each fold leaves out one example, whose class is the minority of the other 199
    local errT, errV = cross_validation(MajorityClassifier, 1, 200, ds, rng=MersenneTwister(1));
    @test errV == 1.0;
    @test isapprox(errT, 99 / 199);
end

# 18-Learning-From-Examples/ex_16
@testset "ch18_ex16" begin
    local examples = [1 0 0 0 1; 1 0 1 1 1; 0 1 0 0 1; 0 1 1 0 0; 1 1 0 1 1; 0 1 0 1 0; 0 0 1 1 1; 0 0 1 0 0];
    local ds = DataSet(examples=examples, target=5);
    local learner = DecisionListLearner(ds);
    @test all(predict(learner, examples[r, :]) == examples[r, 5] for r in 1:8);
    # each test of the list uses at most 3 literals and matches at least one example
    @test length(learner.decision_list) <= 9;
end

# 18-Learning-From-Examples/ex_21
@testset "ch18_ex21" begin
    local rng = MersenneTwister(21);
    local points = [2 .* rand(rng, 2) .- 1 for _ in 1:400];
    # an off-centre circle, without the points too close to it
    local inside(p) = (p[1] - 0.3)^2 + (p[2] - 0.2)^2 < 0.5^2;
    points = [p for p in points if abs(hypot(p[1] - 0.3, p[2] - 0.2) - 0.5) > 0.1];
    local features(p) = [1.0, p[1], p[2], p[1]^2, p[2]^2];
    local examples = reduce(vcat, [transpose(vcat(features(p), inside(p) ? 2 : 1)) for p in points]);
    local ds = DataSet(examples=examples, target=6);
    local pl = train!(DeepPerceptronLearner(ds, l_rate=0.1, epochs=300, rng=MersenneTwister(1)));
    @test error_ratio(pl, ds) == 0;
    # in the original space the classes are not linearly separable
    local _, separable = threshold_perceptron(reduce(vcat, [transpose(p) for p in points]), [Int64(inside(p)) for p in points], epochs=200);
    @test !separable;
end

# 18-Learning-From-Examples/ex_22
@testset "ch18_ex22" begin
    local X = [-1.0 -1.0; -1.0 1.0; 1.0 -1.0; 1.0 1.0];
    local y = [(X[r, 1] == X[r, 2]) ? -1.0 : 1.0 for r in 1:4];
    local Z = hcat(X[:, 1], X[:, 1] .* X[:, 2]);
    local svc = fit!(SVC(C=1000.0), Z, y);
    @test predict(svc, Z) == y;
    # the margin 1 / |w| is the distance of every point, all support vectors, from the separator x1 x2 = 0
    local margin = 1 / norm(svc.w);
    @test isapprox(margin, 1.0, atol=1e-4);
    @test all(isapprox(abs(dot(svc.w, Z[r, :]) + svc.b) / norm(svc.w), margin, atol=1e-4) for r in 1:4);
    @test isapprox(svc.w[1], 0.0, atol=1e-4);
end

# a dense layer with the given weights
function dense_layer(W::AbstractMatrix; activation::Activation=Sigmoid())
    local layer = DenseLayer(size(W, 2), size(W, 1), activation=activation, rng=MersenneTwister(0));
    layer.weights = Float64.(W);
    return layer;
end

forward_pass(layers, x) = foldl((v, layer) -> forward!(layer, v), layers, init=x);

# 18-Learning-From-Examples/ex_24
@testset "ch18_ex24" begin
    local inputs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    local xor_outputs = [0, 1, 1, 0];
    # hidden units: OR, AND and a constant 1 (the bias of the output unit), each with a steep sigmoid
    local hidden = dense_layer([20.0 20.0 -10.0; 20.0 20.0 -30.0; 0.0 0.0 30.0]);
    local output = dense_layer([20.0 -20.0 -10.0]);
    @test [round(Int64, forward_pass([hidden, output], vcat(x, 1.0))[1]) for x in inputs] == xor_outputs;
    # back-propagation with 8 hidden units learns the same function (from 20 seeds out of 20)
    local ds = DataSet(examples=[0 0 1 1; 0 1 1 2; 1 0 1 2; 1 1 1 1], target=4);
    local nn = train!(DeepNeuralNetworkLearner(ds, [8], l_rate=0.5, epochs=3000, batch_size=1, rng=MersenneTwister(24)));
    @test [predict(nn, vcat(x, 1.0)) - 1 for x in inputs] == xor_outputs;
end

# the 16 examples of the parity of 4 inputs
parity_examples() = reduce(vcat, [[a b c d xor(a, b, c, d)] for a in 0:1 for b in 0:1 for c in 0:1 for d in 0:1]);

# 18-Learning-From-Examples/ex_25
@testset "ch18_ex25" begin
    local examples = parity_examples();
    local w, all_correct = threshold_perceptron(examples[:, 1:4], examples[:, 5], w0=0.1, epochs=1000);
    @test !all_correct;
    # the library perceptron, a linear separator too, also misclassifies some example
    local ds = DataSet(examples=hcat(ones(Int64, 16), examples[:, 1:4], examples[:, 5] .+ 1), target=6);
    local pl = PerceptronLearner(ds, learning_rate=0.1, epochs=200, rng=MersenneTwister(25));
    @test error_ratio(pl, ds) > 0;
end

# 18-Learning-From-Examples/ex_27
@testset "ch18_ex27" begin
    local I = [1 1 1 1 1 1 1 0 0 0 0 0 0 0;
                0 0 0 1 1 0 0 1 1 0 1 0 1 1;
                1 1 1 0 1 0 0 1 1 0 0 0 1 1;
                0 1 0 0 1 0 0 1 0 1 1 1 0 1;
                0 0 1 1 0 1 1 0 1 1 0 0 1 0;
                0 0 0 1 0 1 0 1 1 0 1 1 1 0];
    local T = [1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0];
    local X = Matrix(transpose(I));
    local dt = DecisionTreeLearner(DataSet(examples=hcat(X, T), target=7));
    @test all(predict(dt, X[r, :]) == T[r] for r in 1:14);
    # the perceptron rule converges, so a linear separator exists and the weights found are one
    local w, separable = threshold_perceptron(X, T, epochs=1000);
    @test separable;
    @test all((dot(w, vcat(1, X[r, :])) >= 0) == (T[r] == 1) for r in 1:14);
    # and the library perceptron, with the dummy input, classifies all the examples correctly
    local ds = DataSet(examples=hcat(ones(Int64, 14), X, T .+ 1), target=8);
    local pl = train!(DeepPerceptronLearner(ds, l_rate=0.1, epochs=500, rng=MersenneTwister(27)));
    @test error_ratio(pl, ds) == 0;
end

# 18-Learning-From-Examples/ex_29
@testset "ch18_ex29" begin
    local rng = MersenneTwister(29);
    local layers = [DenseLayer(3, 4, activation=Linear(), rng=rng), DenseLayer(4, 2, activation=Linear(), rng=rng)];
    local W = layers[2].weights * layers[1].weights;
    for _ in 1:10
        local x = randn(rng, 3);
        @test forward_pass(layers, x) ≈ W * x;
    end
end

# 18-Learning-From-Examples/ex_30
@testset "ch18_ex30" begin
    local rng = MersenneTwister(30);
    local layers = AbstractLayer[DenseLayer(3, 4, rng=rng), DenseLayer(4, 2, rng=rng)];
    local sigmoid(v) = 1 / (1 + exp(-v));
    for _ in 1:10
        local x = randn(rng, 3);
        @test forward_pass(layers, x) ≈ sigmoid.(layers[2].weights * sigmoid.(layers[1].weights * x));
    end
end

# 18-Learning-From-Examples/ex_31
@testset "ch18_ex31" begin
    local ds = DataSet(examples=hcat(ones(100), vcat(ones(80), zeros(20))), target=2);
    local net = AbstractLayer[InputLayer(1), DenseLayer(1, 1, rng=MersenneTwister(31))];
    # full-batch gradient descent on the squared error reaches the minimum, where the output is 80/100
    stochastic_gradient_descent(ds, net, mean_squared_error_loss, epochs=2000, l_rate=0.01, batch_size=100, rng=MersenneTwister(31));
    @test isapprox(forward!(net[2], [1.0])[1], 0.8, atol=1e-3);
end

# the restaurant data with the attributes as numbers in [0, 1] and the classes 1 (No) and 2 (Yes)
function numeric_restaurant()
    local r = RestaurantDataSet();
    local columns = [[(findfirst(==(r.examples[i, a]), sort(unique(r.examples[:, a]))) - 1) / max(1, length(unique(r.examples[:, a])) - 1)
                    for i in 1:12] for a in r.inputs];
    local classes = [(r.examples[i, r.target] == "Yes") ? 2 : 1 for i in 1:12];
    return DataSet(examples=hcat(reduce(hcat, columns), classes), target=11);
end

# a network with one hidden layer of the given size, as a learner for cross_validation()
struct HiddenUnitsLearner <: aima.AbstractLearner
    size::Int64
    learner::DeepNeuralNetworkLearner
end

HiddenUnitsLearner(ds::DataSet, size::Int64) =
    HiddenUnitsLearner(size, train!(DeepNeuralNetworkLearner(ds, [size], l_rate=0.1, epochs=200, rng=MersenneTwister(size))));

aima.predict(h::HiddenUnitsLearner, example::AbstractVector) = predict(h.learner, example);

# 18-Learning-From-Examples/ex_32
@testset "ch18_ex32" begin
    local ds = numeric_restaurant();
    local learner = cross_validation_wrapper(HiddenUnitsLearner, ds, k=4, rng=MersenneTwister(32));
    # the same folds, size after size, until the training error stops changing
    local rng = MersenneTwister(32);
    local errT, errV = Float64[], Float64[];
    for size in 1:20
        local t, v = cross_validation(HiddenUnitsLearner, size, 4, ds, 1, rng=rng);
        push!(errT, t);
        push!(errV, v);
        (size > 1 && abs(errT[end - 1] - t) <= 1e-6 * max(abs(errT[end - 1]), abs(t))) && break;
    end
    @test learner.size == argmin(errV);
    @test all(errV[learner.size] <= e for e in errV);
end

# 18-Learning-From-Examples/ex_33
@testset "ch18_ex33" begin
    local points = [0.0 0.0; 1.0 0.0; 0.0 1.0];
    for labels in Iterators.product(0:1, 0:1, 0:1)
        local _, separable = threshold_perceptron(points, collect(labels), epochs=1000);
        @test separable;
    end
    local _, separable = threshold_perceptron([0.0 0.0; 0.0 1.0; 1.0 0.0; 1.0 1.0], [0, 1, 1, 0], epochs=1000);
    @test !separable;
end

# the leaves of a tree reached by some of the examples in the rows of E
reached_leaves(t::aima.DecisionLeafNode, E) = 1;
reached_leaves(t::aima.DecisionForkNode, E) = sum((reached_leaves(b, E[E[:, t.attribute] .== v, :]) for (v, b) in t.branches
                                                   if any(E[:, t.attribute] .== v)), init=0);

# the fewest leaves of a decision tree consistent with the examples in the rows of E, the target last
function minimal_leaves(E::AbstractMatrix, attrs::AbstractVector)
    (length(unique(E[:, end])) <= 1) && return 1;
    local options = [sum(minimal_leaves(E[E[:, a] .== v, :], filter(!=(a), attrs)) for v in unique(E[:, a]))
                     for a in attrs if length(unique(E[:, a])) > 1];
    return isempty(options) ? 1 : minimum(options);
end

# 18-Learning-From-Examples/ex_9
@testset "ch18_ex9" begin
    # y = A1 xor A3, but A2 = 1 only on a negative example, so A2 has the largest gain at the root
    local E = [1 0 0 1; 0 0 0 0; 1 0 1 0; 0 0 1 1; 1 1 1 0];
    local ds = DataSet(examples=E, attributes_names=["A1", "A2", "A3", "y"], target=4);
    @test argmax([gain(E, E[:, 4], a) for a in 1:3]) == 2;
    # whatever the ties below the root, the greedy tree is consistent and has 5 leaves, the smallest one 4
    @test minimal_leaves(E, [1, 2, 3]) == 4;
    for seed in 1:10
        local tree = DecisionTreeLearner(ds, rng=MersenneTwister(seed)).decision_tree;
        @test all(classify(tree, E[r, :]) == E[r, 4] for r in 1:size(E, 1));
        @test tree.attribute == 2 && reached_leaves(tree, E) == 5;
    end
end

# decision-tree learning with chi-squared pruning on the examples in the rows of E (the target
# last): top down, a split whose deviation is not significant is refused; bottom up, the full tree
# is grown and then a split whose children are all leaves is cut if it is not significant
function chi2_tree(E::AbstractMatrix, attrs::AbstractVector, top_down::Bool; critical::Float64=3.841)
    local classes = sort(unique(E[:, end]));
    local deviation = function(R, a)
        local d = 0.0;
        for v in unique(R[:, a])
            local part = R[R[:, a] .== v, :];
            for c in classes
                local expected = count(==(c), R[:, end]) * size(part, 1) / size(R, 1);
                if (expected > 0)
                    d = d + (count(==(c), part[:, end]) - expected)^2 / expected;
                end
            end
        end
        return d;
    end
    local majority = R -> aima.DecisionLeafNode(argmax(c -> count(==(c), R[:, end]), classes));
    local grow;
    grow = function(R, attrs)
        (length(unique(R[:, end])) == 1 || isempty(attrs)) && return majority(R);
        local a = attrs[argmax([gain(R, R[:, end], x) for x in attrs])];
        (top_down && deviation(R, a) < critical) && return majority(R);
        local fork = aima.DecisionForkNode(a, default_child=majority(R));
        for v in unique(R[:, a])
            aima.add(fork, v, grow(R[R[:, a] .== v, :], filter(!=(a), attrs)));
        end
        if (!top_down && all(b isa aima.DecisionLeafNode for b in values(fork.branches)) && deviation(R, a) < critical)
            return majority(R);
        end
        return fork;
    end
    return grow(E, attrs);
end

# 18-Learning-From-Examples/ex_11
@testset "ch18_ex11" begin
    # XOR, 10 copies of each example: no attribute has gain at the root
    local E = repeat([0 0 0; 0 1 1; 1 0 1; 1 1 0], 10);
    @test isapprox(gain(E, E[:, 3], 1), 0.0, atol=1e-12) && isapprox(gain(E, E[:, 3], 2), 0.0, atol=1e-12);
    # top-down pruning stops at the root, bottom-up pruning keeps the whole tree
    @test chi2_tree(E, [1, 2], true) isa aima.DecisionLeafNode;
    local bottom_up = chi2_tree(E, [1, 2], false);
    @test tree_depth(bottom_up) == 2 && all(classify(bottom_up, E[r, :]) == E[r, 3] for r in 1:size(E, 1));
end

# the class weights of an example whose missing values are nothing: at a test on a missing
# attribute every branch is followed, weighted by the frequency of its value among the training
# examples (the rows of E) that reach the node
function classify_with_missing(t::aima.DecisionLeafNode, x, E)
    return Dict(t.result=>1.0);
end

function classify_with_missing(t::aima.DecisionForkNode, x, E)
    local a = t.attribute;
    if (x[a] !== nothing)
        return classify_with_missing(t.branches[x[a]], x, E[E[:, a] .== x[a], :]);
    end
    local weights = Dict();
    local reaching = Dict(v=>E[E[:, a] .== v, :] for v in keys(t.branches));
    local n = sum(size(R, 1) for R in values(reaching));
    for (v, b) in t.branches
        # with no example reaching the node, the branches weigh the same
        local w = (n == 0) ? 1 / length(t.branches) : size(reaching[v], 1) / n;
        if (w > 0)
            for (c, p) in classify_with_missing(b, x, reaching[v])
                weights[c] = get(weights, c, 0.0) + w * p;
            end
        end
    end
    return weights;
end

# 18-Learning-From-Examples/ex_12
@testset "ch18_ex12" begin
    local restaurant = RestaurantDataSet();
    local tree = DecisionTreeLearner(restaurant, rng=MersenneTwister(12)).decision_tree;
    local E = restaurant.examples;
    # a complete example goes down a single path
    for r in 1:size(E, 1)
        @test classify_with_missing(tree, E[r, :], E) == Dict(classify(tree, E[r, :])=>1.0);
    end
    # with 3 attributes missing the weights of the classes are a distribution
    local rng = MersenneTwister(12);
    for r in 1:size(E, 1)
        local damaged = Vector{Any}(E[r, :]);
        for i in restaurant.inputs[sortperm(rand(rng, length(restaurant.inputs)))[1:3]]
            damaged[i] = nothing;
        end
        local weights = classify_with_missing(tree, damaged, E);
        @test sum(values(weights)) ≈ 1.0 && all(p >= 0 for p in values(weights));
    end
end

# the attribute ID3 tests at the root, with the information gain or the gain ratio
gain_ratio(E, a) = (h = entropy(E[:, a]); (h > 0) ? gain(E, E[:, end], a) / h : 0.0);

function id3(E::AbstractMatrix, attrs::AbstractVector, criterion::Function)
    (length(unique(E[:, end])) == 1 || isempty(attrs)) && return aima.DecisionLeafNode(E[1, end]);
    local a = attrs[argmax([criterion(E, x) for x in attrs])];
    local fork = aima.DecisionForkNode(a);
    for v in unique(E[:, a])
        aima.add(fork, v, id3(E[E[:, a] .== v, :], filter(!=(a), attrs), criterion));
    end
    return fork;
end

# 18-Learning-From-Examples/ex_13
@testset "ch18_ex13" begin
    local restaurant = RestaurantDataSet();
    # the restaurant examples with a unique identifier as attribute 1
    local E = hcat(collect(1:size(restaurant.examples, 1)), restaurant.examples[:, vcat(restaurant.inputs, restaurant.target)]);
    local attrs = collect(1:(size(E, 2) - 1));
    @test id3(E, attrs, ((E, a) -> gain(E, E[:, end], a))).attribute == 1;
    @test id3(E, attrs, gain_ratio).attribute != 1;
end

# 18-Learning-From-Examples/ex_23
@testset "ch18_ex23" begin
    # the error of the majority of K independent hypotheses, each wrong with probability epsilon
    local rng = MersenneTwister(23);
    for K in (5, 10, 20), epsilon in (0.1, 0.2, 0.4)
        local exact = sum(binomial(K, k) * epsilon^k * (1 - epsilon)^(K - k) for k in 0:K if 2 * k > K);
        if (iseven(K))
            # a tie is broken by a fair coin
            exact = exact + 0.5 * binomial(K, K ÷ 2) * epsilon^(K ÷ 2) * (1 - epsilon)^(K ÷ 2);
        end
        local wrong = vec(sum(rand(rng, 40000, K) .< epsilon, dims=2));
        local coins = rand(rng, 40000);
        local simulated = sum((2 .* wrong .> K) .| ((2 .* wrong .== K) .& (coins .< 0.5))) / 40000;
        @test abs(simulated - exact) < 0.01;
        @test exact < epsilon;
    end
end
