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
    # as in the community answer: the all-cherry data of h1 give deterministic curves
    local table = Dict(1=>([0.2, 0.3, 0.4, 0.1, 0.0], 0.35),
                        2=>([0.3077, 0.3462, 0.3077, 0.0385, 0.0], 0.2692),
                        3=>([0.4211, 0.3553, 0.2105, 0.0132, 0.0], 0.2039),
                        5=>([0.6244, 0.2963, 0.0780, 0.0012, 0.0], 0.1140),
                        10=>([0.8956, 0.1009, 0.0035, 0.0, 0.0], 0.0270),
                        20=>([0.9937, 0.0063, 0.0, 0.0, 0.0], 0.0016));
    for (n, (expected, lime)) in table
        local posterior = candy_posterior(fill(false, n));
        @test all(abs(posterior[k] - expected[k]) < 1e-4 for k in 1:5);
        @test abs(sum(posterior[k] * lime_fractions[k] for k in 1:5) - lime) < 1e-4;
        @test posterior[1] ≈ 0.1 / (0.1 + 0.2 * 0.75^n + 0.4 * 0.5^n + 0.2 * 0.25^n);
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
    # as in the community answer: on the all-cherry data h_ML = h1 from the first candy, while h_MAP
    # is h3, h2 and then h1, predicting lime with probability 0.5, 0.25, 0, 0
    local h_map = [argmax([candy_posterior(fill(false, n))[k] for k in 1:5]) for n in 1:4];
    local h_ml = [argmax([(1 - lime_fractions[k])^n for k in 1:5]) for n in 1:4];
    @test h_map == [3, 2, 1, 1] && lime_fractions[h_map] == [0.5, 0.25, 0.0, 0.0];
    @test h_ml == [1, 1, 1, 1];
end

# 20-Learning-Probabilistic-Models/ex_3
@testset "ch20_ex3" begin
    # the expected utility to Ann of the optimal stopping policy for a bag of n candies: she sells the
    # rest unopened (cherry worth 1, lime 4 to Bob) or unwraps one (cherry worth 2, lime 1 to her)
    function value(n)
        local memo = Dict{Tuple{Int64, Int64}, Float64}();
        local v;
        v = function(cherries, limes)
            local left = n - cherries - limes;
            (left == 0) && return 0.0;
            haskey(memo, (cherries, limes)) && return memo[(cherries, limes)];
            local post = [hypothesis_prior[k] * lime_fractions[k]^limes * (1 - lime_fractions[k])^cherries for k in 1:5];
            local p_lime = sum(post .* lime_fractions) / sum(post);
            local sell = left * (1 + 3 * p_lime);
            local unwrap = 0.0;
            (p_lime > 0) && (unwrap += p_lime * (1 + v(cherries, limes + 1)));
            (p_lime < 1) && (unwrap += (1 - p_lime) * (2 + v(cherries + 1, limes)));
            return memo[(cherries, limes)] = max(sell, unwrap);
        end
        return v(0, 0);
    end
    for n in (10, 16)
        @test value(n) ≈ 2.5 * n;                          # as in the community answer: sell unopened
    end
    for n in (17, 20, 40)
        @test abs(value(n) - (2.6 * n - 1.63)) < 0.01;     # as in the community answer: unwrap until the first lime
    end
    @test round(value(20), digits=2) == 50.37;            # as in the community answer
end

# the naive Bayes learner on discrete attributes with the maximum-likelihood estimates, as a learner of a
# single argument for AdaBoost
struct DiscreteNaiveBayes <: aima.AbstractLearner
    learner::NaiveBayesLearner
end

DiscreteNaiveBayes(ds::DataSet) = DiscreteNaiveBayes(NaiveBayesLearner(ds, continuous=false, smoothing=0));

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
    # as in the community answer: plain naive Bayes gets 10 of 12 (it misses x4 and x12) and, with the
    # maximum-likelihood estimates, 7 of 12 in leave-one-out, where 4 examples have a value never seen
    # with either class among the other 11, so that both classes have probability 0 and the tie goes to
    # Yes, the first class; with K = 5 boosting fits all 12 training examples
    @test [r for r in 1:12 if predict(single, restaurant.examples[r, :]) != restaurant.examples[r, end]] == [4, 12];
    @test isapprox(single_error, 2 / 12) && boosted_error == 0;
    local E = restaurant.examples;
    @test [r for r in 1:12 if all(any(all(E[o, a] != E[r, a] for o in 1:12 if (o != r && E[o, end] == c)) for a in restaurant.inputs)
                                  for c in ("Yes", "No"))] == [1, 3, 5, 6];
    local held_out = 0;
    for r in 1:12
        local others = DataSet(examples=E[setdiff(1:12, r), :], attributes_names=restaurant.attributes_names,
                                target=restaurant.target, values=restaurant.values);
        local learner = NaiveBayesLearner(others, continuous=false, smoothing=0);
        local model = learner.model;
        local scores = [model.target_distribution[c] * prod(model.attributes_distributions[(c, a)][E[r, a]] for a in restaurant.inputs)
                        for c in model.target_values];
        (r in (1, 3, 5, 6)) && @test all(scores .== 0) && predict(learner, E[r, :]) == "Yes";
        held_out += predict(learner, E[r, :]) == E[r, end];
    end
    @test held_out == 7 && restaurant.values[restaurant.target][1] == "Yes";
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
    # as in the community answer: the closed forms of theta_1 and theta_2
    local n = length(x);
    local theta1 = (n * sum(x .* y) - sum(x) * sum(y)) / (n * sum(x .^ 2) - sum(x)^2);
    @test theta1 ≈ w[2] && (sum(y) - theta1 * sum(x)) / n ≈ w[1];
end

# 20-Learning-Probabilistic-Models/ex_8
@testset "ch20_ex8" begin
    # part (c): the interior mode (a - 1) / (a + b - 2) of the beta density
    for (a, b) in [(2, 3), (4.5, 2), (7, 7)]
        local grid = range(1e-6, 1 - 1e-6, length=100001);
        local density = grid .^ (a - 1) .* (1 .- grid) .^ (b - 1);
        @test abs(grid[argmax(density)] - (a - 1) / (a + b - 2)) < 1e-4;    # as in the community answer
    end
    # part (d): Gamma(2 eps) / Gamma(eps)^2 = 1 / B(eps, eps), with B(eps, eps) the integral of
    # t^(eps - 1) (1 - t)^(eps - 1) over [0, 1], twice that over [0, 1/2], where the singular part
    # t^(eps - 1) integrates to 2^(-eps) / eps and the rest is bounded (midpoint rule)
    local eps = 1e-3;
    local m = 200000;
    local rest = sum(t^(eps - 1) * ((1 - t)^(eps - 1) - 1) for t in ((0.5 / m) .* ((1:m) .- 0.5))) * 0.5 / m;
    local B = 2 * (0.5^eps / eps + rest);
    @test isapprox(1 / B, eps / 2, rtol=0.01);    # as in the community answer
    @test (1 + eps) / (1 + 2 * eps) > 0.99;       # the posterior mean after one head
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
    # as in the community answer: pi = alpha_i = beta_i = 1/2 (maximum likelihood counts), the posterior
    # is 1/2 on every example and the learner breaks the tie with the first class seen, 0
    for a in 1:2
        @test sum(examples[examples[:, 3] .== 1, a]) / 2 == 0.5 && sum(examples[examples[:, 3] .== 0, a]) / 2 == 0.5;
    end
    local learner = NaiveBayesLearner(ds, continuous=false, smoothing=0);
    @test [predict(learner, examples[r, :]) for r in 1:4] == [0, 0, 0, 0];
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
    # as in the community answer, on the 1000 candies of the chapter (flavor cherry, wrapper red, holes)
    local counts = Dict((1, 1, 1)=>273, (1, 1, 0)=>93, (1, 0, 1)=>104, (1, 0, 0)=>90,
                        (0, 1, 1)=>79, (0, 1, 0)=>100, (0, 0, 1)=>94, (0, 0, 0)=>167);
    local C = reduce(vcat, [transpose(collect(k)) for k in sort(collect(keys(counts)), rev=true) for _ in 1:counts[k]]);
    # c. the bags stay identical, the prior stays where it started, log likelihood -2063.16
    model = naive_bayes_em(C, 2, max_iterations=20, initial_weights=[0.6, 0.4], initial_probabilities=fill(0.3, 2, 3));
    @test model["weights"] ≈ [0.6, 0.4] && model["probabilities"] ≈ [0.56 0.545 0.55; 0.56 0.545 0.55];
    @test abs(candy_log_likelihood(C, model["weights"], model["probabilities"]) - -2063.16) < 0.01;
    # b. the first iteration from the starting point of equation (20.10), as in the chapter
    local start = [0.6 0.6 0.6; 0.4 0.4 0.4];
    model = naive_bayes_em(C, 2, epsilon=0.0, max_iterations=1, initial_weights=[0.6, 0.4], initial_probabilities=start);
    @test abs(model["weights"][1] - 0.6124) < 1e-4;
    @test isapprox(model["probabilities"], [0.6684 0.6483 0.6558; 0.3887 0.3817 0.3827], atol=1e-4);
    @test sort(unique(round.(model["responsibilities"][:, 1], digits=4))) == [0.3077, 0.5, 0.6923, 0.8351];
    model = naive_bayes_em(C, 2, epsilon=0.0, max_iterations=1000, initial_weights=[0.6, 0.4], initial_probabilities=start);
    @test abs(candy_log_likelihood(C, model["weights"], model["probabilities"]) - -1979.36) < 0.01;
    # a. with flavor and wrapper only, different starts reach different parameters with the log
    # likelihood of the empirical distribution, -1344.5451
    local C2 = C[:, 1:2];
    local empirical = sum(c * log(c / 1000) for c in (count(r -> C2[r, :] == [u, v], 1:1000) for u in 0:1 for v in 0:1));
    @test abs(empirical - -1344.5451) < 1e-4;
    local results = [naive_bayes_em(C2, 2, epsilon=1e-12, max_iterations=5000, rng=MersenneTwister(seed)) for seed in (1, 3)];
    @test all(abs(candy_log_likelihood(C2, r["weights"], r["probabilities"]) - empirical) < 1e-6 for r in results);
    @test maximum(abs.(results[1]["probabilities"] .- results[2]["probabilities"])) > 0.01;
end
