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

# the hard-threshold perceptron learning rule w <- w + alpha (y - h_w(x)) x, with the dummy input x_0 = 1
# and h_w(x) = 1 when w.x >= 0 (when w.x > 0 if strict; a rational alpha makes the arithmetic exact);
# return the weights, whether the last epoch classified all the examples correctly, and the
# fraction of the examples classified correctly after each epoch
function threshold_perceptron(X::AbstractMatrix, y::AbstractVector; w0::Real=0.0, alpha::Real=0.1, epochs::Int64=1000,
                                strict::Bool=false)
    local T = (alpha isa Rational) ? Rational{Int64} : Float64;
    local Xb = hcat(ones(T, size(X, 1)), T.(X));
    local w = fill(T(w0), size(Xb, 2));
    local h(x) = (strict ? dot(w, x) > 0 : dot(w, x) >= 0) ? 1 : 0;
    local all_correct = false;
    local history = Float64[];
    for _ in 1:epochs
        all_correct = true;
        for r in 1:size(Xb, 1)
            local e = y[r] - h(Xb[r, :]);
            if (e != 0)
                all_correct = false;
                w = w .+ alpha * e .* Xb[r, :];
            end
        end
        push!(history, count(h(Xb[r, :]) == y[r] for r in 1:size(Xb, 1)) / size(Xb, 1));
        # weights right on every example would change no more in the next epoch
        (history[end] == 1) && (all_correct = true);
        all_correct && break;
    end
    return w, all_correct, history;
end

# whether a Boolean labelling of the points in the rows of X is linearly separable: on so few points
# with small integer coordinates the perceptron converges within the epochs when it is
separable(X::AbstractMatrix, y::AbstractVector) = threshold_perceptron(X, y, alpha=1, epochs=1000)[2];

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
    # as in the community answer: the gains at the root and at the node A2 = 1, and y = A1 and A2
    @test [round(g, digits=3) for g in gains] == [0.171, 0.420, 0.020];
    local below = X[:, 2] .== 1;
    @test [round(gain(X[below, :], y[below], a), digits=3) for a in (1, 3)] == [0.918, 0.252];
    @test tree.attribute == 2 && classify(tree.branches[0], [0, 0, 0]) == 0;
    @test tree.branches[1].attribute == 1 && tree.branches[1].branches[1].result == 1 && tree.branches[1].branches[0].result == 0;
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
    # as in the community answer: 7 tests in the tree, 5 once the equal subtrees are merged into a
    # graph; the attributes tie at every node, and the 5 need the two tests below the root to be on
    # the same attribute (7 tests stay distinct otherwise)
    local key(t::aima.DecisionLeafNode) = string(t.result);
    local key(t::aima.DecisionForkNode) = string(t.attribute, "{", join([string(v, ":", key(t.branches[v])) for v in sort(collect(keys(t.branches)))], ","), "}");
    local forks(t::aima.DecisionLeafNode) = [];
    local forks(t::aima.DecisionForkNode) = vcat([t], [f for b in values(t.branches) for f in forks(b)]);
    local merged = Int64[];
    for seed in 1:10
        local t = DecisionTreeLearner(ds, rng=MersenneTwister(seed)).decision_tree;
        local same = t.branches[0].attribute == t.branches[1].attribute;
        @test length(forks(t)) == 7 && length(Set(key(f) for f in forks(t))) == (same ? 5 : 7);
        push!(merged, length(Set(key(f) for f in forks(t))));
    end
    @test 5 in merged;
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
    # as in the community answer: on each training set of 199 examples the majority is right 100 times
    @test isapprox(errT, 99 / 199);
end

# the decision list of the rows of E (the target last) with the tie-breaking rules of exercise 18.16
function exercise_decision_list(E::AbstractMatrix)
    local n = size(E, 2) - 1;
    local rules = [];
    local rest = E;
    while (size(rest, 1) > 0)
        local best = nothing;
        for k in 1:n
            local candidates = [];
            for attrs in Iterators.filter(c -> length(c) == k && issorted(c) && allunique(c), Iterators.product(fill(1:n, k)...))
                for vals in Iterators.product(fill(0:1, k)...)
                    local matched = [all(rest[r, a] == v for (a, v) in zip(attrs, vals)) for r in 1:size(rest, 1)];
                    if (any(matched) && length(unique(rest[matched, end])) == 1)
                        push!(candidates, (-count(matched), collect(attrs), collect(vals), matched));
                    end
                end
            end
            if (!isempty(candidates))
                best = first(sort(candidates, by=c -> (c[1], c[2], c[3])));
                break;
            end
        end
        local matched = best[4];
        push!(rules, (collect(zip(best[2], best[3])), rest[findfirst(matched), end]));
        rest = rest[.!matched, :];
    end
    return rules;
end

# 18-Learning-From-Examples/ex_16
@testset "ch18_ex16" begin
    local examples = [1 0 0 0 1; 1 0 1 1 1; 0 1 0 0 1; 0 1 1 0 0; 1 1 0 1 1; 0 1 0 1 0; 0 0 1 1 1; 0 0 1 0 0];
    local ds = DataSet(examples=examples, target=5);
    local learner = DecisionListLearner(ds);
    @test all(predict(learner, examples[r, :]) == examples[r, 5] for r in 1:8);
    # each test of the list uses at most 3 literals and matches at least one example
    @test length(learner.decision_list) <= 9;
    # as in the community answer: the list built with the tie-breaking rules of the exercise (the
    # smallest consistent test, then the one covering the most examples, then the lower attributes
    # and values), as (attribute, value) pairs and the output
    @test exercise_decision_list(examples) == [([(1, 1)], 1), ([(3, 1), (4, 0)], 0), ([(2, 0)], 1), ([(4, 0)], 1), ([(1, 0)], 0)];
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
    local _, separable_original = threshold_perceptron(reduce(vcat, [transpose(p) for p in points]), [Int64(inside(p)) for p in points], epochs=200);
    @test !separable_original;
    # as in the community answer: the circle of centre (a, b) and radius r is the linear separator
    # w = (a^2 + b^2 - r^2, -2a, -2b, 1, 1) of the features (1, x1, x2, x1^2, x2^2)
    local w = [0.3^2 + 0.2^2 - 0.5^2, -0.6, -0.4, 1.0, 1.0];
    @test all((dot(w, features(p)) < 0) == inside(p) for p in points);
    # with the feature x1 x2 the perceptron separates an ellipse too, and the expanded ellipse
    # 0.5 (x1 - 0.5)^2 + 2 (x2 - 0.2)^2 + 0.8 x1 x2 < 2 is a separator, with the x1 x2 weight 0.8
    local ellipse(p) = 0.5 * (p[1] - 0.5)^2 + 2 * (p[2] - 0.2)^2 + 0.8 * p[1] * p[2] - 2;
    local cloud = [6 .* rand(rng, 2) .- 3 for _ in 1:200];
    cloud = [p for p in cloud if abs(ellipse(p)) > 0.3];
    local Z = reduce(vcat, [transpose([p[1], p[2], p[1]^2, p[2]^2, p[1] * p[2]]) for p in cloud]);
    @test threshold_perceptron(Z, [Int64(ellipse(p) < 0) for p in cloud], alpha=1.0, epochs=5000)[2];
    @test all((dot([-1.795, -0.5, -0.8, 0.5, 2, 0.8], vcat(1, Z[r, :])) < 0) == (ellipse(cloud[r]) < 0) for r in 1:length(cloud));    # as in the community answer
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
    # as in the community answer: the separator is x1 x2 = 0, and all four points lie on the margin;
    # the dual optimum is not unique, and the library puts the multipliers on two of them only
    @test isapprox(svc.w, [0.0, -1.0], atol=1e-3) && abs(svc.b) < 1e-3;
    @test all(isapprox(y[r] * (dot(svc.w, Z[r, :]) + svc.b), 1.0, atol=1e-3) for r in 1:4);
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
    # as in the community answer: the hidden units compute OR and AND
    @test all(round.(Int64, forward!(hidden, vcat(x, 1.0))[1:2]) == [Int64(x[1] + x[2] > 0), Int64(x[1] + x[2] > 1)] for x in inputs);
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
    # as in the community answer: with alpha = 1, from the second epoch on 12 of the 16 examples change the
    # weights, which come back to the same vector at the end of every epoch, right on half of the examples
    local w1, _, history = threshold_perceptron(examples[:, 1:4], examples[:, 5], w0=0.1, alpha=1.0, epochs=500);
    @test length(history) == 500 && isapprox(w1, [0.1, -0.9, 0.1, 0.1, 0.1]) && Set(history) == Set([0.5]);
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
    local w, converged = threshold_perceptron(X, T, epochs=1000);
    @test converged;
    @test all((dot(w, vcat(1, X[r, :])) >= 0) == (T[r] == 1) for r in 1:14);
    # and the library perceptron, with the dummy input, classifies all the examples correctly
    local ds = DataSet(examples=hcat(ones(Int64, 14), X, T .+ 1), target=8);
    local pl = train!(DeepPerceptronLearner(ds, l_rate=0.1, epochs=500, rng=MersenneTwister(27)));
    @test error_ratio(pl, ds) == 0;
    # as in the community answer: output 1 when w.x > 0, zero initial weights; the epoch after the last
    # one listed is error-free; from zero weights the rate only scales them, so 1/10 gives the same
    # epochs and one tenth of the weights (with 0.1 in floating point w.x is near 1e-17 instead of 0)
    local w1, _, history = threshold_perceptron(X, T, alpha=1, strict=true);
    @test w1 == [0, 2, 0, 1, -1, -2, 1] && length(history) == 3;
    local w10, _, history10 = threshold_perceptron(X, T, alpha=1 // 10, strict=true);
    @test w10 == [0, 1 // 5, 0, 1 // 10, -1 // 10, -1 // 5, 1 // 10] && length(history10) == 3;
    # the tree of the answer (under I1 = 0, I3 and I5 tie) and the information gains at the root
    local tree = dt.decision_tree;
    @test tree.attribute == 1 && tree.branches[0].attribute in (3, 5);
    local right = tree.branches[1];
    @test right.attribute == 3 && right.branches[1].result == 1;
    @test right.branches[0].attribute == 6 && right.branches[0].branches[0].result == 0 && right.branches[0].branches[1].result == 1;
    @test [round(gain(X, T, a), digits=3) for a in 1:6] == [0.408, 0.015, 0.061, 0.015, 0.015, 0.015];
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
    # as in the community answer: n = 10 inputs and outputs, h = 2 hidden units
    local narrow = [DenseLayer(10, 2, activation=Linear(), rng=rng), DenseLayer(2, 10, activation=Linear(), rng=rng)];
    @test sum(length(l.weights) for l in narrow) == 40;
    local product = narrow[2].weights * narrow[1].weights;
    @test length(product) == 100 && rank(product) == 2;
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
    # as in the community answer
    local net = [dense_layer([1.0 1.0; 1.0 -1.0]), dense_layer([1.0 -1.0])];
    @test isapprox(forward_pass(net, [1.0, 1.0])[1], 0.5941, atol=1e-4);
    @test forward_pass(net, [1.0, 0.0]) == [0.5];
end

# 18-Learning-From-Examples/ex_31
@testset "ch18_ex31" begin
    local ds = DataSet(examples=hcat(ones(100), vcat(ones(80), zeros(20))), target=2);
    local net = AbstractLayer[InputLayer(1), DenseLayer(1, 1, rng=MersenneTwister(31))];
    # full-batch gradient descent on the squared error reaches the minimum, where the output is 80/100
    stochastic_gradient_descent(ds, net, mean_squared_error_loss, epochs=2000, l_rate=0.01, batch_size=100, rng=MersenneTwister(31));
    @test isapprox(forward!(net[2], [1.0])[1], 0.8, atol=1e-3);
    # as in the community answer: E(o) = 80 (1 - o)^2 + 20 o^2 has its minimum at o = 0.8
    local grid = range(0, 1, length=1001);
    @test grid[argmin(80 .* (1 .- grid) .^ 2 .+ 20 .* grid .^ 2)] ≈ 0.8;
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
    # the errors that MersenneTwister gives with these seeds, which change with the Julia version; the
    # book fixes no outcome
    local pinned = Dict(v"1.10" => ([7, 10, 9] ./ 12, 1),
                        v"1.11" => ([7, 6, 9, 6, 9, 7, 6, 8] ./ 12, 7),
                        v"1.13" => ([9, 10, 10, 7, 7, 8, 8, 7, 7, 5, 7, 7] ./ 12, 10));
    local version = VersionNumber(VERSION.major, VERSION.minor);
    if haskey(pinned, version)
        local errors, size = pinned[version];
        @test length(errV) == length(errors) && all(isapprox.(errV, errors, atol=1e-12));
        @test learner.size == size;
    end
end

# 18-Learning-From-Examples/ex_33
@testset "ch18_ex33" begin
    local points = [0.0 0.0; 1.0 0.0; 0.0 1.0];
    for labels in Iterators.product(0:1, 0:1, 0:1)
        local _, separable = threshold_perceptron(points, collect(labels), epochs=1000);
        @test separable;
    end
    local _, separable_xor = threshold_perceptron([0.0 0.0; 0.0 1.0; 1.0 0.0; 1.0 1.0], [0, 1, 1, 0], epochs=1000);
    @test !separable_xor;
    # as in the community answer: 4 non-coplanar points in space are always separable, while the
    # bipyramid with the apexes positive and the middle triangle negative is not
    local tetrahedron = [0 0 0; 1 0 0; 0 1 0; 0 0 1];
    @test all(separable(tetrahedron, collect(labels)) for labels in Iterators.product(0:1, 0:1, 0:1, 0:1));
    @test !separable([0 0 1; 0 0 -1; 1 0 0; -1 1 0; -1 -1 0], [1, 1, 0, 0, 0]);
    # and a point inside the triangle of the other three, labelled differently from them
    @test !separable([0 0; 3 0; 0 3; 1 1], [0, 0, 0, 1]);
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
    # as in the community answer: y = A1 xor A2, with A3 agreeing with y on 6 of the 8 examples
    local F = [0 1 1 1; 0 1 1 1; 1 0 1 1; 1 0 0 1; 0 0 0 0; 0 0 0 0; 1 1 0 0; 1 1 1 0];
    @test [round(gain(F, F[:, 4], a), digits=4) for a in 1:3] == [0, 0, 0.1887];
    local tree = DecisionTreeLearner(DataSet(examples=F, attributes_names=["A1", "A2", "A3", "y"], target=4), rng=MersenneTwister(9)).decision_tree;
    @test tree.attribute == 3 && all(tree.branches[v].attribute == 1 for v in (0, 1));
    @test all(classify(tree, F[r, :]) == F[r, 4] for r in 1:8);
    @test reached_leaves(tree, F) == 6 && tree_depth(tree) == 3;
    @test minimal_leaves(F, [1, 2, 3]) == 4;    # test A1, then A2
end

# the total deviation Delta of the split on attribute a of the rows of R (the target last) from the
# class proportions of R, and decision-tree learning with chi-squared pruning on the examples in the rows of E (the target
# last): top down, a split whose deviation is not significant is refused; bottom up, the full tree
# is grown and then a split whose children are all leaves is cut if it is not significant
function chi2_deviation(R::AbstractMatrix, a::Int64)
    local d = 0.0;
    for v in unique(R[:, a])
        local part = R[R[:, a] .== v, :];
        for c in unique(R[:, end])
            local expected = count(==(c), R[:, end]) * size(part, 1) / size(R, 1);
            if (expected > 0)
                d = d + (count(==(c), part[:, end]) - expected)^2 / expected;
            end
        end
    end
    return d;
end

function chi2_tree(E::AbstractMatrix, attrs::AbstractVector, top_down::Bool; critical::Float64=3.841)
    local classes = sort(unique(E[:, end]));
    local deviation = chi2_deviation;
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
    # as in the community answer: Delta = 0 at the root, Delta = 20 at each node below it
    @test chi2_deviation(E, 1) == chi2_deviation(E, 2) == 0;
    @test all(chi2_deviation(E[E[:, 1] .== a, :], 2) == 20 for a in (0, 1));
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

# the information gain of attribute a on the rows of E (the target last), where an example missing
# the value of a counts in every branch, weighted by the frequency of the value among the others
function weighted_gain(E::AbstractMatrix, a::Int64)
    local known = [x for x in E[:, a] if x !== nothing];
    local classes = unique(E[:, end]);
    local parts = Dict(v=>Dict(c=>0.0 for c in classes) for v in unique(known));
    for r in 1:size(E, 1), v in keys(parts)
        parts[v][E[r, end]] += (E[r, a] === nothing) ? count(==(v), known) / length(known) : Float64(E[r, a] == v);
    end
    local h(counts) = (t = sum(counts); -sum((c > 0) ? (c / t) * log2(c / t) : 0.0 for c in counts));
    return entropy(E[:, end]) - sum(sum(values(p)) / size(E, 1) * h(collect(values(p))) for p in values(parts));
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
    # as in the community answer: with the tree of figure 18.6, X1 with Patrons missing is Yes with
    # weight 10/12 (the Some branch, and the Full branch through Hungry and French)
    local node(name, branches) = aima.DecisionForkNode(aima.attribute_index(restaurant, name), attribute_name=name,
                                                        branches=Dict{Any, Any}(v=>((b isa String) ? aima.DecisionLeafNode(b) : b) for (v, b) in branches));
    local figure_18_6 = node("Patrons", ["None"=>"No", "Some"=>"Yes",
                                        "Full"=>node("Hungry", ["No"=>"No",
                                                                "Yes"=>node("Type", ["French"=>"Yes", "Italian"=>"No", "Burger"=>"Yes",
                                                                                     "Thai"=>node("Fri/Sat", ["No"=>"No", "Yes"=>"Yes"])])])]);
    @test all(classify(figure_18_6, E[r, :]) == E[r, end] for r in 1:size(E, 1));
    local x1 = Vector{Any}(E[1, :]);
    x1[5] = nothing;
    local weights = classify_with_missing(figure_18_6, x1, E);
    @test isapprox(weights["Yes"], 5 / 6) && isapprox(weights["No"], 1 / 6);
    # five attributes tie at the Full node; with Type there, French leads X1 to No, as X5
    local full = E[E[:, 5] .== "Full", :];
    @test [a for a in restaurant.inputs if isapprox(gain(full, full[:, end], a), gain(full, full[:, end], 4))] == [4, 6, 8, 9, 10];
    # as in the community answer: the gain of Patrons with the value of X1 missing
    local damaged = Matrix{Any}(E);
    damaged[1, 5] = nothing;
    @test isapprox(gain(E, E[:, end], 5), 0.5409, atol=1e-4);
    @test isapprox(weighted_gain(damaged, 5), 0.3989, atol=1e-4);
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
    # as in the community answer: the identifier has gain 1 but ratio 1 / log2(12); Patrons wins on the
    # ratio, and the identifier comes back below it, in the Full branch
    @test isapprox(gain_ratio(E, 1), 1 / log2(12));
    @test isapprox(gain_ratio(E, 6), 0.3707, atol=1e-4);
    local tree = id3(E, attrs, gain_ratio);
    @test tree.attribute == 6 && tree.branches["Full"].attribute == 1;
end

# 18-Learning-From-Examples/ex_23
@testset "ch18_ex23" begin
    # the error of the majority of K independent hypotheses, each wrong with probability epsilon
    local rng = MersenneTwister(23);
    local table = Dict();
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
        table[(K, epsilon)] = round(exact, digits=6);
    end
    # as in the community answer (for even K a tie is broken by a fair coin)
    @test table == Dict((5, 0.1)=>0.00856, (5, 0.2)=>0.05792, (5, 0.4)=>0.31744,
                        (10, 0.1)=>0.000891, (10, 0.2)=>0.019581, (10, 0.4)=>0.266568,
                        (20, 0.1)=>4e-06, (20, 0.2)=>0.001579, (20, 0.4)=>0.186092);
end

# 18-Learning-From-Examples/ex_5
@testset "ch18_ex5" begin
    local E = repeat(reduce(vcat, [[a b c Int64((a == 1 && b == 1) || (a == 0 && c == 1))] for a in 0:1 for b in 0:1 for c in 0:1]), 4);
    local tree = DecisionTreeLearner(DataSet(examples=E, attributes_names=["A", "B", "C", "F"], target=4), rng=MersenneTwister(5)).decision_tree;
    @test tree.attribute in (2, 3);    # as in the community answer: A has gain 0
    @test tree_leaves(tree) == 6;      # as in the community answer, against 4 for the tree rooted at A
    @test all(classify(tree, E[r, :]) == E[r, 4] for r in 1:size(E, 1));
end

# 18-Learning-From-Examples/ex_6
@testset "ch18_ex6" begin
    for (p, n) in [(3, 1), (1, 4), (2, 2), (7, 3)]
        local grid = range(0, 1, length=10001);
        local abs_err = p .* (1 .- grid) .+ n .* grid;
        local sq_err = p .* (1 .- grid) .^ 2 .+ n .* grid .^ 2;
        @test minimum(abs_err) ≈ min(p, n);                                   # as in the community answer
        @test abs(grid[argmin(sq_err)] - p / (p + n)) < 1e-4;                 # as in the community answer
        @test isapprox(minimum(sq_err), p * n / (p + n), rtol=1e-6);          # as in the community answer
    end
end

# 18-Learning-From-Examples/ex_15
@testset "ch18_ex15" begin
    # the smallest m with probability at least 1/2 of a contradiction among m random examples, from the
    # distribution of the number of distinct inputs seen without contradiction
    function examples_to_contradiction(n)
        local size, dist, m = 2^n, Dict(0=>1.0), 0;
        while (1 - sum(values(dist)) < 0.5)
            local new = Dict{Int64, Float64}();
            for (k, p) in dist
                new[k + 1] = get(new, k + 1, 0.0) + p * (size - k) / size;
                new[k] = get(new, k, 0.0) + p * k / size / 2;
            end
            dist, m = new, m + 1;
        end
        return m;
    end
    local table = Dict(4=>(8, 6.7), 6=>(14, 13.3), 8=>(28, 26.6), 10=>(54, 53.3), 12=>(108, 106.6), 16=>(427, 426.3), 20=>(1706, 1705.1));
    for (n, (exact, approx)) in table
        @test examples_to_contradiction(n) == exact;                          # as in the community answer
        @test round(sqrt(2^(n + 2) * log(2)), digits=1) == approx;            # as in the community answer
    end
end

# 18-Learning-From-Examples/ex_17
@testset "ch18_ex17" begin
    local E = [0 0 0; 0 1 1; 1 0 1; 1 1 1];
    local tree = DecisionTreeLearner(DataSet(examples=E, attributes_names=["A", "B", "F"], target=3), rng=MersenneTwister(17)).decision_tree;
    @test tree_leaves(tree) == 3;    # as in the community answer
    local decision_list = [(x -> x[1] == 0 && x[2] == 0, 0), (x -> true, 1)];
    local first_match(x) = first(out for (test, out) in decision_list if test(x));
    @test length(decision_list) == 2 && all(first_match(E[r, :]) == E[r, 3] for r in 1:4);    # as in the community answer
end

# 18-Learning-From-Examples/ex_19
@testset "ch18_ex19" begin
    local ys = [7, 6, 8, 4, 7, 11, 100];
    local grid = range(0, 120, length=120001);
    local l1 = [sum(abs.(ys .- g)) for g in grid];
    @test sort(ys)[4] == 7 && grid[argmin(l1)] == 7 && minimum(l1) == 102;    # as in the community answer
    @test sum(ys) == 143 && round(sum(ys) / 7, digits=2) == 20.43;           # as in the community answer
end

# 18-Learning-From-Examples/ex_20
@testset "ch18_ex20" begin
    local ys = [4, 2, 8, 4, 9, 11, 100];
    local grid = range(0, 120, length=120001);
    local l1 = [sum(abs.(ys .- g)) for g in grid];
    @test sort(ys)[4] == 8 && grid[argmin(l1)] == 8 && minimum(l1) == 110;    # as in the community answer
    @test sum(ys) == 138 && round(sum(ys) / 7, digits=2) == 19.71;           # as in the community answer
end

# 18-Learning-From-Examples/ex_26
@testset "ch18_ex26" begin
    # the number of Boolean functions of n inputs that a threshold unit represents
    function threshold_functions(n)
        local X = reduce(vcat, [transpose(collect(x)) for x in Iterators.product(fill(0:1, n)...)]);
        return count(separable(X, collect(f)) for f in Iterators.product(fill(0:1, 2^n)...));
    end
    @test [threshold_functions(n) for n in (1, 2, 3)] == [4, 14, 104];    # as in the community answer
end

# 18-Learning-From-Examples/ex_28
@testset "ch18_ex28" begin
    local rng = MersenneTwister(28);
    local sigmoid(v) = 1 / (1 + exp(-v));
    for _ in 1:20
        local w, x = randn(rng, 4), vcat(1.0, randn(rng, 3));
        local p(w) = sigmoid(dot(w, x));
        local h = 1e-6;
        for i in 1:4
            local e = [(j == i) ? h : 0.0 for j in 1:4];
            local d_log_p = (log(p(w .+ e)) - log(p(w .- e))) / (2 * h);
            local d_log_1mp = (log(1 - p(w .+ e)) - log(1 - p(w .- e))) / (2 * h);
            @test isapprox(d_log_p, (1 - p(w)) * x[i], rtol=1e-5, atol=1e-8);     # as in the community answer
            @test isapprox(d_log_1mp, -p(w) * x[i], rtol=1e-5, atol=1e-8);        # as in the community answer
        end
    end
end
