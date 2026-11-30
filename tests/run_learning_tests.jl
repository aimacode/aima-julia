include("../aima.jl");

using Test;

using Main.aima;

using Main.aima.utils;

using LinearAlgebra;

#The following learning tests are from the aima-python doctests

@test (repr(euclidean_distance([1, 2], [3, 4])) == "2.8284271247461903");

@test (repr(euclidean_distance([1, 2, 3], [4, 5, 6])) == "5.196152422706632");

@test (repr(euclidean_distance([0, 0, 0], [0, 0, 0])) == "0.0");

@test (root_mean_square_error([2, 2], [2, 2]) == 0);

@test (root_mean_square_error([0, 0], [0, 1]) == sqrt(0.5));

@test (root_mean_square_error([1, 0], [0, 1]) == 1);

@test (root_mean_square_error([0, 0], [0, -1]) == sqrt(0.5));

@test (root_mean_square_error([0, 0.5], [0, -0.5]) == sqrt(0.5));

@test (manhattan_distance([2, 2], [2, 2]) == 0);

@test (manhattan_distance([0, 0], [0, 1]) == 1);

@test (manhattan_distance([1, 0], [0, 1]) == 2);

@test (manhattan_distance([0, 0], [0, -1]) == 1);

@test (manhattan_distance([0, 0.5], [0, -0.5]) == 1);

@test (mean_boolean_error([1, 1], [0, 0]) == 1)

@test (mean_boolean_error([0, 1], [1, 0]) == 1)

@test (mean_boolean_error([1, 1], [0, 1]) == 0.5)

@test (mean_boolean_error([0, 0], [0, 0]) == 0)

@test (mean_boolean_error([1, 1], [1, 1]) == 0)

@test (mean_error([2, 2], [2, 2]) == 0);

@test (mean_error([0, 0], [0, 1]) == 0.5);

@test (mean_error([1, 0], [0, 1]) ==  1);

@test (mean_error([0, 0], [0, -1]) ==  0.5);

@test (mean_error([0, 0.5], [0, -0.5]) == 0.5);

@test (gaussian(1,0.5,0.7) ≈ 0.6664492057835993);

@test (gaussian(5,2,4.5) ≈ 0.19333405840142462);

@test (gaussian(3,1,3) ≈ 0.3989422804014327);

iris_dataset = DataSet(name="iris", examples="./aima-data/iris.csv", exclude=[4]);

@test (iris_dataset.inputs == [1, 2, 3]);

iris_dataset = DataSet(name="iris", examples="./aima-data/iris.csv");
means_dict, deviations_dict = find_means_and_deviations(iris_dataset);

@test (means_dict["setosa"][1] == 5.006);

@test (means_dict["versicolor"][1] ≈ 5.936);

@test (means_dict["virginica"][1] ≈ 6.588);

@test (deviations_dict["setosa"][1] ≈ 0.3524896872134513);

@test (deviations_dict["versicolor"][1] ≈ 0.5161711470638634);

@test (deviations_dict["virginica"][1] ≈ 0.6358795932744321);

cpd = CountingProbabilityDistribution();

for i in 1:10000
    add(cpd, rand(RandomDeviceInstance, ["1", "2", "3", "4", "5", "6"]));
end

probabilities = collect(cpd[n] for n in ("1", "2", "3", "4", "5", "6"));

@test ((1.0/7.0) <= reduce(min, probabilities) <= reduce(max, probabilities) <= (1.0/5.0));

zoo_dataset = DataSet(name="zoo", examples="./aima-data/zoo.csv");

pl = PluralityLearner(zoo_dataset);

@test (predict(pl, [1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 4, 1, 0, 1]) == "mammal");

iris_dataset = DataSet(name="iris", examples="./aima-data/iris.csv");

# Naive Discrete Model
nbdm = NaiveBayesLearner(iris_dataset, continuous=false);

@test (predict(nbdm, [5, 3, 1, 0.1]) == "setosa");

@test (predict(nbdm, [6, 3, 4, 1.1]) == "versicolor");

@test (predict(nbdm, [7.7, 3, 6, 2]) == "virginica");

# Naive Continuous Model
nbcm = NaiveBayesLearner(iris_dataset, continuous=true);

@test (predict(nbcm, [5, 3, 1, 0.1]) == "setosa");

@test (predict(nbcm, [6, 5, 3, 1.5]) == "versicolor");

@test (predict(nbcm, [7, 3, 6.5, 2]) == "virginica");

# Naive Conditional Probability Model
d1 = CountingProbabilityDistribution(vcat(fill('a', 50), fill('b', 30), fill('c', 15)));
d2 = CountingProbabilityDistribution(vcat(fill('a', 30), fill('b', 45), fill('c', 20)));
d3 = CountingProbabilityDistribution(vcat(fill('a', 20), fill('b', 20), fill('c', 35)));
nbsm = NaiveBayesLearner(Dict([(("First", 0.5), d1), (("Second", 0.3), d2), (("Third", 0.2), d3)]), simple=true);

@test (predict(nbsm, "aab") == "First");

@test (predict(nbsm, ['b', 'b']) == "Second");

@test (predict(nbsm, "ccbcc") == "Third");

iris_dataset = DataSet(name="iris", examples="./aima-data/iris.csv");

k_nearest_neighbors = NearestNeighborLearner(iris_dataset, 3);

@test (predict(k_nearest_neighbors, [5, 3, 1, 0.1]) == "setosa");

@test (predict(k_nearest_neighbors, [6, 5, 3, 1.5]) == "versicolor");

@test (predict(k_nearest_neighbors, [7.5, 4, 6, 2]) == "virginica");

iris_dataset = DataSet(name="iris", examples="./aima-data/iris.csv");

# Truncated SVD
test_epsilon = 1e-9

# Test for consistent properties of the SVD, recall that we randomize initial values during computation
for test_iteration in 1:1000
    U, S, V = svd([1 5 9 13; 2 6 10 14; 3 7 11 15; 4 8 12 16]);
    ev_m, ev_n, singular_values = truncated_svd([1 5 9 13; 2 6 10 14; 3 7 11 15; 4 8 12 16]);

    @test (all(i->(abs(i) < test_epsilon), singular_values - S[1:2]));

    # A * v = eigenvalue * v
    @test (all(i->(abs(i) < test_epsilon),
                (ev_n[1]*singular_values[1])
                - [1 5 9 13; 2 6 10 14; 3 7 11 15; 4 8 12 16]*ev_m[1]));
    @test (all(i->(abs(i) < test_epsilon),
                (ev_n[2]*singular_values[2])
                - [1 5 9 13; 2 6 10 14; 3 7 11 15; 4 8 12 16]*ev_m[2]));

    # check if returned eigenvectors applies to the transpose of our original matrix
    @test (all(i->(abs(i) < test_epsilon),
                (ev_m[1]*singular_values[1])
                - [1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16]*ev_n[1]));
    @test (all(i->(abs(i) < test_epsilon),
                (ev_m[2]*singular_values[2])
                - [1 2 3 4; 5 6 7 8; 9 10 11 12; 13 14 15 16]*ev_n[2]));

    #A=U*S*V^T
    @test (all(i->(abs(i) < test_epsilon),
                ([1.0 5.0 9.0 13.0; 2.0 6.0 10.0 14.0; 3.0 7.0 11.0 15.0; 4.0 8.0 12.0 16.0]
                - (hcat(ev_n[1], ev_n[2]) * Diagonal(singular_values) * transpose(hcat(ev_m[1], ev_m[2]))))));
end

# aima-python doctests for truncated_svd()
@test (all(i->(abs(i) < test_epsilon),
            (truncated_svd([17 0; 0 11])[3] - [17.0, 11.0])));

@test (all(i->(abs(i) < test_epsilon),
            (truncated_svd([17 0; 0 -34])[3] - [34.0, 17.0])));

@test (all(i->(abs(i) < test_epsilon),
            (truncated_svd([1 0 0 0 2; 0 0 3 0 0; 0 0 0 0 0; 0 2 0 0 0])[3] - [3.0, sqrt(5)])));

@test (all(i->(abs(i) < test_epsilon),
            (truncated_svd([3 2 2; 2 3 -2])[3] - [5.0, 3.0])));

# Decision Tree
dtl = DecisionTreeLearner(iris_dataset);

@test (predict(dtl, [5, 3, 1, 0.1]) == "setosa");

@test (predict(dtl, [6, 5, 3, 1.5]) == "versicolor");

@test (predict(dtl, [7.5, 4, 6, 2]) == "virginica");

function test_rf_predictions(ex1_results::AbstractVector, ex2_results::AbstractVector, ex3_results::AbstractVector)
    local rf::RandomForest = RandomForest(iris_dataset);
    push!(ex1_results, (predict(rf, [5, 3, 1, 0.1]) == "setosa"));
    push!(ex2_results, (predict(rf, [6, 5, 3, 1]) == "versicolor"));
    push!(ex3_results, (predict(rf, [7.5, 4, 6, 2]) == "virginica"));
    nothing;
end

setosa_results = Array{Bool, 1}();
versicolor_results = Array{Bool, 1}();
virginica_results = Array{Bool, 1}();
# Run test_rf_predictions() 1000 times.
println("@time for i in 1:1000\n\ttest_rf_predictions(setosa_results, versicolor_results, virginica_results);\nend");
@time for i in 1:1000
    test_rf_predictions(setosa_results, versicolor_results, virginica_results);
end

setosa_results_count = count((function(b::Bool)
                                    return b;
                                end), setosa_results);
versicolor_results_count = count((function(b::Bool)
                                    return b;
                                end), versicolor_results);
virginica_results_count = count((function(b::Bool)
                                    return b;
                                end), virginica_results);

# lowest setosa_results_count result previously obtained was 970
@test (setosa_results_count >= 960);

# lowest versicolor_results_count result previously obtained was 959
@test (versicolor_results_count >= 950);

# lowest virginica_results_count result previously obtained was 996
@test (virginica_results_count >= 990);

println();
println("setosa assert count (out of 1000): ", setosa_results_count);
println("setosa assertion failure rate: approximately ", Float64(1000 - setosa_results_count)/10.0, "%");
println("versicolor assert count (out of 1000): ", versicolor_results_count);
println("versicolor assertion failure rate: approximately ", Float64(1000 - versicolor_results_count)/10.0, "%");
println("virginica assert count (out of 1000): ", virginica_results_count);
println("virginica assertion failure rate: approximately ", Float64(1000 - virginica_results_count)/10.0, "%");
println();

weights = random_weights(-0.5, 0.5, 10);

@test (length(weights) == 10);

@test (all(((weight >= -0.5) && (weight <= 0.5)) for weight in weights));

iris_dataset = DataSet(name="iris", examples="./aima-data/iris.csv");

# The DataType of the example classification must match the eltype of the classes array.

classes = map(SubString{String}, ["setosa", "versicolor", "virginica"]);

classes_to_numbers(iris_dataset, classes);

nnl = NeuralNetworkLearner(iris_dataset, hidden_layers_sizes=[5], learning_rate=0.15, epochs=75);

neural_network_learner_score = aima.grade_learner(nnl,
                                                        [([5, 3, 1, 0.1], 1),
                                                        ([5, 3.5, 1, 0], 1),
                                                        ([6, 3, 4, 1.1], 2),
                                                        ([6, 2, 3.5, 1], 2),
                                                        ([7.5, 4, 6, 2], 3),
                                                        ([7, 3, 6, 2.5], 3)]);

println("neural network learner score (out of 1.0): ", neural_network_learner_score);

# Allow up to 2 failed tests.
@test (neural_network_learner_score >= (2/3));

neural_network_learner_error_ratio = aima.error_ratio(nnl, iris_dataset);

println("neural network learner error ratio: ", (neural_network_learner_error_ratio * 100), "%");
println();

# NeuralNetworkLearner previously had an error ratio of 0.33333333333333337.
@test (neural_network_learner_error_ratio < 0.40);

iris_dataset = DataSet(name="iris", examples="./aima-data/iris.csv");

classes_to_numbers(iris_dataset, nothing);

pl = PerceptronLearner(iris_dataset);

perceptron_learner_score = aima.grade_learner(pl,
                                                    [([5, 3, 1, 0.1], 1),
                                                    ([5, 3.5, 1, 0], 1),
                                                    ([6, 3, 4, 1.1], 2),
                                                    ([6, 2, 3.5, 1], 2),
                                                    ([7.5, 4, 6, 2], 3),
                                                    ([7, 3, 6, 2.5], 3)]);

println("perceptron learner score (out of 1.0): ", perceptron_learner_score);

# Allow up to 3 failed tests.
@test (perceptron_learner_score >= (1/2));

perceptron_learner_error_ratio = aima.error_ratio(pl, iris_dataset);

println("perceptron learner error ratio: ", (perceptron_learner_error_ratio * 100), "%");
println();

@test (perceptron_learner_error_ratio < 0.40);

@test (weighted_mode("abbaa", [1, 2, 3, 1, 2]) == "b");

@test (weighted_mode(["a", "b", "b", "a", "a"], [1, 2, 3, 1, 2]) == "b");

@test (weighted_replicate(["A", "B", "C"], [1, 2, 1], 4) == ["A", "B", "B", "C"]);


# The following tests are ported from the aima-python tests of learning.py

using Random;

@test parse_csv(read("./aima-data/iris.csv", String))[1] == [5.1, 3.5, 1.4, 0.2, "setosa"];
@test parse_csv("1, 2, 3 \n 0, 2, na") == [[1, 2, 3], [0, 2, "na"]];

@test accuracy_score([1, 2, 3, 4], [1, 2, 0, 4]) == 0.75;
@test r2_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0;

@test linear_kernel([1.0 2.0; 3.0 4.0]) == [5.0 11.0; 11.0 25.0];
@test polynomial_kernel([1.0 2.0], [3.0 4.0]) == fill(144.0, 1, 1);
@test rbf_kernel([0.0 0.0], [1.0 1.0], gamma=0.5) ≈ fill(exp(-1.0), 1, 1);

let iris = DataSet(name="iris", examples="./aima-data/iris.csv")
    local train, test = train_test_split(iris, 0.2);
    @test size(train, 1) == 120 && size(test, 1) == 30;
end

# [Section 19.7.5] the support vector classifier, one-vs-rest and one-vs-one, on iris
let iris = DataSet(name="iris", examples="./aima-data/iris.csv")
    classes_to_numbers(iris, map(SubString{String}, ["setosa", "versicolor", "virginica"]));
    local X = Float64.(iris.examples[:, iris.inputs]);
    local y = Int64.(iris.examples[:, iris.target]);
    local tests = [([5.0 3.1 0.9 0.1], 1), ([5.1 3.5 1.0 0.0], 1), ([4.9 3.3 1.1 0.1], 1),
                    ([6.0 3.0 4.0 1.1], 2), ([6.1 2.2 3.5 1.0], 2), ([5.9 2.5 3.3 1.1], 2),
                    ([7.5 4.1 6.2 2.3], 3), ([7.3 4.0 6.1 2.4], 3), ([7.0 3.3 6.1 2.5], 3)];
    local ovr = fit!(MultiClassLearner(SVC()), X, y);
    @test all(predict(ovr, x) == [c] for (x, c) in tests);
    local ovo = fit!(MultiClassLearner(SVC(kernel=rbf_kernel), decision_function="ovo"), X, y);
    @test all(predict(ovo, x) == [c] for (x, c) in tests);
    @test accuracy_score(predict(ovo, X), y) > 0.9;
    # setosa is linearly separable from the other two classes
    local svc = fit!(SVC(), X, [(c == 1) ? 1.0 : -1.0 for c in y]);
    @test all(predict(svc, X) .== [(c == 1) ? 1.0 : -1.0 for c in y]);
end

# the support vector regressor fits the line y = 2 x + 1 within its epsilon-insensitive tube
let X = reshape(collect(0.0:0.5:5.0), :, 1), y = 2 .* vec(X) .+ 1
    local svr = fit!(SVR(C=10.0, epsilon=0.1), X, y);
    @test all(abs.(predict(svr, X) .- y) .<= 0.1 + 1e-3);
    @test r2_score(predict(svr, X), y) > 0.99;
    svr = fit!(SVR(kernel=rbf_kernel, C=10.0, epsilon=0.1), X, y);
    @test r2_score(predict(svr, X), y) > 0.95;
end

let iris = DataSet(name="iris", examples="./aima-data/iris.csv")
    classes_to_numbers(iris, nothing);
    @test predict(LinearRegressionLearner(iris, rng=MersenneTwister(1)), iris.examples[1, 1:4]) isa Float64;
    local lll = LogisticLinearLearner(iris, rng=MersenneTwister(1));
    @test 0.0 < predict(lll, iris.examples[1, 1:4]) < 1.0;
end

# [Section 20.3.1] EM recovers two well-separated Gaussian blobs around (0, 0) and (10, 10)
let rng = MersenneTwister(42)
    local data = vcat(randn(rng, 100, 2), randn(rng, 100, 2) .+ 10);
    local model = gaussian_mixture_em(data, 2, rng=rng);
    local means = sort([model["means"][i, :] for i in 1:2]);
    @test isapprox(means[1], [0, 0], atol=0.5) && isapprox(means[2], [10, 10], atol=0.5);
    @test isapprox(sum(model["weights"]), 1.0) && all(isapprox.(model["weights"], 0.5, atol=0.1));
    local labels = [argmax(model["responsibilities"][j, :]) for j in 1:200];
    @test labels[1] != labels[end] && length(Set(labels[1:100])) == 1 && length(Set(labels[101:200])) == 1;
end

# [Section 20.3.2] EM recovers the two bags of candy, whose 3 features are true with probability 0.8 and 0.3
let rng = MersenneTwister(42)
    local candies = vcat(Int64.(rand(rng, 1000, 3) .< 0.8), Int64.(rand(rng, 1000, 3) .< 0.3));
    local model = naive_bayes_em(candies, 2, rng=rng);
    local components = sort([model["probabilities"][i, :] for i in 1:2], by=sum);
    @test all(isapprox.(components[1], 0.3, atol=0.1)) && all(isapprox.(components[2], 0.8, atol=0.1));
    @test isapprox(sum(model["weights"]), 1.0) && all(isapprox.(model["weights"], 0.5, atol=0.1));
end
