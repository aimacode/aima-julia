using Test;

using Random;

using LinearAlgebra;

using aima;

# Tests of the exercises of chapter 20 (Learning Probabilistic Models), 3rd edition.

# the five hypotheses on the bags of candy: their fraction of lime candies and their prior
lime_fractions = [0.0, 0.25, 0.5, 0.75, 1.0];
hypothesis_prior = [0.1, 0.2, 0.4, 0.2, 0.1];

# the posterior P(h_i | d_1, ..., d_N) after the given candies (true for lime), updated one candy at a time
function candy_posterior(candies::AbstractVector)
    local posterior = ProbabilityDistribution(variable_name="H", frequencies=Dict(i => hypothesis_prior[i] for i in 1:5));
    for lime in candies
        posterior = ProbabilityDistribution(variable_name="H",
                                            frequencies=Dict(i => posterior[i] * (lime ? lime_fractions[i] : 1 - lime_fractions[i]) for i in 1:5));
    end
    return posterior;
end

# 20-Learning-Probabilistic-Models/ex_1
@testset "ch20_ex1" begin
    local rng = MersenneTwister(20);
    for i in 1:5
        local candies = [rand(rng) < lime_fractions[i] for _ in 1:100];
        local posterior = candy_posterior(candies);
        @test isapprox(sum(posterior[j] for j in 1:5), 1.0);
        @test posterior[i] > 0.9;
        # the probability that the next candy is lime approaches the fraction of h_i
        local p_lime = sum(posterior[j] * lime_fractions[j] for j in 1:5);
        @test abs(p_lime - lime_fractions[i]) < 0.05;
    end
end

# 20-Learning-Probabilistic-Models/ex_2
@testset "ch20_ex2" begin
    local rng = MersenneTwister(20);
    for i in 1:5
        local candies = [rand(rng) < lime_fractions[i] for _ in 1:100];
        local posterior = candy_posterior(candies);
        local bayes = sum(posterior[j] * lime_fractions[j] for j in 1:5);
        local map_prediction = lime_fractions[argmax([posterior[j] for j in 1:5])];
        local likelihood(j) = prod((lime ? lime_fractions[j] : 1 - lime_fractions[j]) for lime in candies);
        local ml_prediction = lime_fractions[argmax([likelihood(j) for j in 1:5])];
        @test map_prediction == ml_prediction == lime_fractions[i];
        @test abs(bayes - map_prediction) < 0.05;
    end
end

# the naive Bayes learner on discrete attributes, as a learner of a single argument for AdaBoost
struct DiscreteNaiveBayes <: aima.AbstractLearner
    learner::NaiveBayesLearner
end

DiscreteNaiveBayes(ds::DataSet) = DiscreteNaiveBayes(NaiveBayesLearner(ds, continuous=false));

aima.predict(l::DiscreteNaiveBayes, example::AbstractVector) = predict(l.learner, example);

# 20-Learning-Probabilistic-Models/ex_5
@testset "ch20_ex5" begin
    local restaurant = RestaurantDataSet();
    local single = DiscreteNaiveBayes(restaurant);
    local boosted = AdaBoostLearner(restaurant, DiscreteNaiveBayes, 5, rng=MersenneTwister(5));
    @test length(boosted.h) == 5 && all(isfinite, boosted.z);
    local single_error, boosted_error = error_ratio(single, restaurant), error_ratio(boosted, restaurant);
    println("naive Bayes training error: ", single_error, ", boosted naive Bayes training error: ", boosted_error);
    @test 0 <= boosted_error <= single_error;
end

# 20-Learning-Probabilistic-Models/ex_6
@testset "ch20_ex6" begin
    local rng = MersenneTwister(6);
    local x = rand(rng, 50);
    local y = 2 .* x .+ 1 .+ 0.1 .* randn(rng, 50);
    local ds = DataSet(examples=hcat(x, y), target=2);
    local learner = LinearRegressionLearner(ds, learning_rate=0.5, epochs=20000, rng=MersenneTwister(6));
    # the normal equations of the least squares
    local X = hcat(ones(50), x);
    local w = (transpose(X) * X) \ (transpose(X) * y);
    @test isapprox(learner.weights, w, atol=1e-6);
    @test isapprox(predict(learner, [0.5, 0.0]), dot(w, [1.0, 0.5]), atol=1e-6);
end

# 20-Learning-Probabilistic-Models/ex_10
@testset "ch20_ex10" begin
    local examples = [0 0 0; 0 1 1; 1 0 1; 1 1 0];
    local ds = DataSet(examples=examples, target=3);
    local model = NaiveBayesLearner(ds, continuous=false).model;
    # the estimates are the counts, with one more for each value (each value is counted once at the start)
    local p_class(c) = (count(==(c), examples[:, 3]) + 1) / (4 + 2);
    local p_attribute(c, a, v) = (count(r -> examples[r, 3] == c && examples[r, a] == v, 1:4) + 1) / (count(==(c), examples[:, 3]) + 2);
    for c in 0:1, a in 1:2, v in 0:1
        @test model.attributes_distributions[(c, a)][v] ≈ p_attribute(c, a, v);
    end
    @test all(model.target_distribution[c] ≈ p_class(c) for c in 0:1);
    for r in 1:4
        local score(c) = model.target_distribution[c] * prod(model.attributes_distributions[(c, a)][examples[r, a]] for a in 1:2);
        @test score(1) / (score(0) + score(1)) ≈ 0.5;
    end
end

# the log likelihood of the binary data for the mixture of naive Bayes models
candy_log_likelihood(X, weights, theta) =
    sum(log(sum(weights[i] * prod(theta[i, f]^X[r, f] * (1 - theta[i, f])^(1 - X[r, f]) for f in 1:size(X, 2)) for i in 1:length(weights)))
        for r in 1:size(X, 1));

# 20-Learning-Probabilistic-Models/ex_11
@testset "ch20_ex11" begin
    # 1000 candies from two bags in equal parts, whose flavor, wrapper and hole are 1 with probability 0.8 and 0.3
    local rng = MersenneTwister(11);
    local X = reduce(vcat, [transpose(Int64.(rand(rng, 3) .< ((rand(rng) < 0.5) ? 0.8 : 0.3))) for _ in 1:1000]);
    local likelihoods = [begin
                            local model = naive_bayes_em(X, 2, max_iterations=m, epsilon=0.0, rng=MersenneTwister(1));
                            candy_log_likelihood(X, model["weights"], model["probabilities"]);
                        end for m in 1:15];
    @test all(likelihoods[m + 1] >= likelihoods[m] - 1e-9 for m in 1:14);
    # from all the parameters equal, the two components stay equal: a fixed point of EM
    local model = naive_bayes_em(X, 2, initial_probabilities=fill(0.6, 2, 3));
    @test model["probabilities"][1, :] ≈ model["probabilities"][2, :];
    @test model["probabilities"][1, :] ≈ vec(sum(X, dims=1)) ./ 1000;
    @test model["weights"] ≈ [0.5, 0.5];
end
