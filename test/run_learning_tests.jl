using Test;

using Random;

using aima;

using aima.utils;

using LinearAlgebra;

using DelimitedFiles;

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

@test (means_dict["setosa"][1] ≈ 5.006);

@test (means_dict["versicolor"][1] ≈ 5.936);

@test (means_dict["virginica"][1] ≈ 6.588);

@test (deviations_dict["setosa"][1] ≈ 0.3524896872134513);

@test (deviations_dict["versicolor"][1] ≈ 0.5161711470638634);

@test (deviations_dict["virginica"][1] ≈ 0.6358795932744321);

# the inputs are not 1:n: means and deviations are indexed by attribute
let ds = DataSet(examples=Any["A" 1 10; "A" 3 30; "B" 5 50; "B" 9 90], attributes=[1, 2, 3], target=1, inputs=[2, 3])
    means, deviations = find_means_and_deviations(ds);
    @test (means["A"][2] == 2) && (means["A"][3] == 20);
    @test (means["B"][2] == 7) && (means["B"][3] == 70);
    @test (deviations["B"][3] ≈ 10 * deviations["B"][2]);
end

# only the target is removed, not the values equal to a class name
let buckets = split_values_by_classes(DataSet(examples=[0 1 1; 1 0 0], attributes=[1, 2, 3], target=3))
    @test (buckets[1] == [[0, 1]]) && (buckets[0] == [[1, 0]]);
end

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

function test_rf_predictions(ex1_results::AbstractVector, ex2_results::AbstractVector, ex3_results::AbstractVector, rng::AbstractRNG)
    local rf::RandomForest = RandomForest(iris_dataset, rng=rng);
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
    test_rf_predictions(setosa_results, versicolor_results, virginica_results, MersenneTwister(i));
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

# with one seed per forest the counts are reproducible; on blocks of 1000 seeds they range over
# 956-974, 972-976 and 993-998, and the bounds below are about 5 standard deviations under the mean
@test (setosa_results_count >= 935);

@test (versicolor_results_count >= 945);

@test (virginica_results_count >= 980);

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

# [Figure 19.3] the restaurant data: 12 examples of 10 attributes and the target Wait
let restaurant = RestaurantDataSet()
    @test size(restaurant.examples) == (12, 11) && restaurant.target == 11 && length(restaurant.inputs) == 10;
    @test Set(restaurant.values[attribute_index(restaurant, "Patrons")]) == Set(["None", "Some", "Full"]);
    @test count(==("Yes"), restaurant.examples[:, restaurant.target]) == 6;
end

# [Figure 19.5] the decision tree learned from the restaurant data tests Patrons first (Fig. 19.6)
# and classifies all the examples correctly
let restaurant = RestaurantDataSet()
    local tree = decision_tree_learning(restaurant, restaurant.examples, restaurant.inputs);
    @test tree isa aima.DecisionForkNode && tree.attribute == attribute_index(restaurant, "Patrons");
    @test all(classify(tree, restaurant.examples[i, :]) == restaurant.examples[i, restaurant.target] for i in 1:12);
    # a tree of depth 1 is the single test on Patrons, with a plurality value for the full restaurants
    local stump = decision_tree_learning(restaurant, restaurant.examples, restaurant.inputs, max_depth=1);
    @test all(b isa aima.DecisionLeafNode for b in values(stump.branches));
end

# [Figure 19.11] a decision list consistent with the restaurant data
let restaurant = RestaurantDataSet()
    local decision_list = decision_list_learning(restaurant, Set(restaurant.examples[i, :] for i in 1:12));
    @test length(decision_list) > 1 && decision_list[end][2] == false;
    local learner = DecisionListLearner(restaurant);
    @test all(predict(learner, restaurant.examples[i, :]) == restaurant.examples[i, restaurant.target] for i in 1:12);
end

# the zoo data without the column of the names of the animals
zoo_without_names() = DataSet(name="zoo", examples=readdlm("./aima-data/zoo.csv", ',')[:, 2:end]);

# [Figure 19.8] model selection: the depth of the decision tree for the zoo data by cross-validation
let zoo = zoo_without_names()
    local errT_1, errV_1 = cross_validation(DecisionTreeLearner, 1, 5, zoo, 1);
    local errT_4, errV_4 = cross_validation(DecisionTreeLearner, 4, 5, zoo, 1);
    @test errT_4 < errT_1;
    local learner = cross_validation_wrapper(DecisionTreeLearner, zoo, k=5);
    @test learner isa DecisionTreeLearner && error_ratio(learner, zoo) < 0.1;
end

# [Section 19.8] ensemble learning: the majority vote of three learners on the restaurant data
let restaurant = RestaurantDataSet()
    local ensemble = EnsembleLearner(restaurant, [DecisionTreeLearner, DecisionListLearner, NearestNeighborLearner]);
    @test length(ensemble.predictors) == 3;
    @test all(predict(ensemble, restaurant.examples[i, 1:10]) == restaurant.examples[i, 11] for i in 1:12);
    @test error_ratio(ensemble, restaurant) == 0;
end

# the weighted majority of the votes of three predictors that always give the same answer
struct ConstantLearner <: aima.AbstractLearner
    answer::String
end

aima.predict(l::ConstantLearner, example::AbstractVector) = l.answer;

let predictors = [ConstantLearner("A"), ConstantLearner("B"), ConstantLearner("B")]
    @test weighted_majority(predictors, [0.6, 0.3, 0.2])([1, 2]) == "A";
    @test weighted_majority(predictors, [0.4, 0.3, 0.2])([1, 2]) == "B";
end

# [Figure 19.25] AdaBoost of 5 naive Bayes hypotheses on the iris data
let iris = DataSet(name="iris", examples="./aima-data/iris.csv")
    Random.seed!(1);
    local ab = AdaBoostLearner(iris, NaiveBayesLearner, 5);
    # with 3 classes a weak hypothesis may have a weighted error above 1/2, and
    # then a weight z <= 0, so only the sizes are checked here
    @test length(ab.h) == 5 && length(ab.z) == 5;
    @test predict(ab, [5.0, 3.1, 0.9, 0.1]) == "setosa";
    @test error_ratio(ab, iris) < 0.1;
end

# the learning curve of the decision tree on the zoo data rises with the training set
let zoo = zoo_without_names()
    local curve = learning_curve(DecisionTreeLearner, zoo, trials=5, sizes=[5, 80]);
    @test [n for (n, accuracy) in curve] == [5, 80] && all(0 <= accuracy <= 1 for (n, accuracy) in curve);
    @test curve[2][2] > curve[1][2];
    @test size(zoo.examples, 1) == 101;
end

# the Gaussian naive Bayes model of the iris data
let model = NaiveBayesContinuousModel(DataSet(name="iris", examples="./aima-data/iris.csv"))
    @test model.means["setosa"][1] ≈ 5.006 && model.deviations["setosa"][1] ≈ 0.3524896872134513;
    @test predict(model, [5, 3, 1, 0.1]) == "setosa";
    @test predict(model, [6, 3, 4, 1.1]) == "versicolor";
    @test predict(model, [7.7, 3, 6, 2]) == "virginica";
end

# back-propagation trains a network with one hidden layer of 5 units on the iris data
let iris = DataSet(name="iris", examples="./aima-data/iris.csv")
    classes_to_numbers(iris, map(SubString{String}, ["setosa", "versicolor", "virginica"]));
    local learner = NeuralNetworkLearner(iris, hidden_layers_sizes=[5], epochs=0);
    local untrained_error = error_ratio(learner, iris);
    learner.network = back_propagation_learning!(iris, neural_network(4, [5], 3), 0.15, 75);
    @test error_ratio(learner, iris) < 0.4 && error_ratio(learner, iris) < untrained_error;
end

# Edge cases

# [Figure 19.5] a single class is a leaf, no attributes or the depth 0 give the plurality value, no
# examples the plurality value of the parent examples
let ds = DataSet(examples=[1 0 1; 0 1 1; 1 1 0], attributes=[1, 2, 3], target=3)
    local leaf_value(t) = (t isa aima.DecisionLeafNode) ? t.result : nothing;
    @test leaf_value(decision_tree_learning(ds, ds.examples[1:2, :], ds.inputs)) == 1;
    @test leaf_value(decision_tree_learning(ds, ds.examples[3:3, :], ds.inputs)) == 0;
    @test leaf_value(decision_tree_learning(ds, ds.examples, Int64[])) == 1;
    @test leaf_value(decision_tree_learning(ds, ds.examples, ds.inputs, max_depth=0)) == 1;
    @test leaf_value(decision_tree_learning(ds, ds.examples[1:0, :], ds.inputs, parent_examples=ds.examples)) == 1;
end

# [Figure 19.8] model selection on examples of a single class stops at the first size, a leaf
let ds = DataSet(examples=[0 1 1; 1 0 1; 1 1 1; 0 0 1], attributes=[1, 2, 3], target=3)
    @test cross_validation(DecisionTreeLearner, 1, 4, ds, rng=MersenneTwister(1)) == (0.0, 0.0);
    local learner = cross_validation_wrapper(DecisionTreeLearner, ds, k=4, rng=MersenneTwister(1));
    @test learner.decision_tree isa aima.DecisionLeafNode && learner.decision_tree.result == 1;
end

# [Figure 19.11] no examples give the default test alone, inconsistent examples no decision list
let ds = DataSet(examples=[1 0 1; 1 0 0], attributes=[1, 2, 3], target=3)
    local empty_list = decision_list_learning(ds, Set());
    @test length(empty_list) == 1 && empty_list[1][1]([0, 0]) && empty_list[1][2] == false;
    local single = decision_list_learning(ds, Set([ds.examples[1, :]]));
    @test length(single) == 2 && single[1][2] == 1;
    @test decision_list_learning(ds, Set(ds.examples[i, :] for i in 1:2)) === nothing;
    @test DecisionListLearner(ds).decision_list === nothing;
end

# [Figure 19.25] AdaBoost of a single hypothesis without errors: its weight is log((1 - e) / e) with the
# error e clamped to 1 / (2 N), and the vote is its prediction
let restaurant = RestaurantDataSet()
    local ab = AdaBoostLearner(restaurant, DecisionTreeLearner, 1, rng=MersenneTwister(1));
    @test length(ab.h) == 1 && ab.z[1] ≈ log(23);
    @test all(predict(ab, restaurant.examples[i, :]) == predict(ab.h[1], restaurant.examples[i, :]) for i in 1:12);
    # the same seed gives the same ensemble
    local ab2 = AdaBoostLearner(restaurant, DecisionTreeLearner, 3, rng=MersenneTwister(2));
    @test AdaBoostLearner(restaurant, DecisionTreeLearner, 3, rng=MersenneTwister(2)).z == ab2.z;
end

# the regression and logistic learners after 0 epochs keep the weights of their initial draw, while
# one epoch moves them
let ds = DataSet(examples=[1.0 2.0; 2.0 4.0], attributes=[1, 2], target=2),
    draw(seed) = (rng = MersenneTwister(seed); [-0.5 + rand(rng) for _ in 1:2])
    local lrl = LinearRegressionLearner(ds, epochs=0, rng=MersenneTwister(1));
    @test lrl.weights == draw(1) && LinearRegressionLearner(ds, epochs=1, rng=MersenneTwister(1)).weights != draw(1);
    @test predict(lrl, [3.0]) ≈ lrl.weights[1] + 3 * lrl.weights[2];
    local lll = LogisticLinearLearner(ds, epochs=0, rng=MersenneTwister(1));
    @test lll.weights == draw(1) && LogisticLinearLearner(ds, epochs=1, rng=MersenneTwister(1)).weights != draw(1);
    @test predict(lll, [3.0]) ≈ 1 / (1 + exp(-(lll.weights[1] + 3 * lll.weights[2])));
end

let iris = DataSet(name="iris", examples="./aima-data/iris.csv")
    classes_to_numbers(iris, nothing);
    # with 0 epochs the weights are those drawn, unit by unit, from the generator
    local pl = PerceptronLearner(iris, epochs=0, rng=MersenneTwister(1));
    local rng = MersenneTwister(1);
    local drawn = [random_weights(-0.5, 0.5, length(u.weights), rng=rng) for layer in neural_network(4, Int64[], 3) for u in layer];
    @test [u.weights for layer in pl.network for u in layer] == drawn;
    @test predict(PerceptronLearner(iris, epochs=5, rng=MersenneTwister(3)), [5, 3, 1, 0.1]) ==
            predict(PerceptronLearner(iris, epochs=5, rng=MersenneTwister(3)), [5, 3, 1, 0.1]);
    # back-propagation with 0 epochs only draws the weights, and one epoch changes them
    local network = back_propagation_learning!(iris, neural_network(4, [2], 3), 0.1, 0, rng=MersenneTwister(1));
    rng = MersenneTwister(1);
    drawn = [random_weights(-0.5, 0.5, length(u.weights), rng=rng) for layer in neural_network(4, [2], 3) for u in layer];
    @test [u.weights for layer in network for u in layer] == drawn;
    local trained = back_propagation_learning!(iris, neural_network(4, [2], 3), 0.1, 1, rng=MersenneTwister(1));
    @test [u.weights for layer in trained for u in layer] != drawn;
end

# the nearest neighbor of a training example is itself, and k = n gives the plurality value
let ds = DataSet(examples=Any[0 "A"; 1 "A"; 2 "A"; 10 "B"; 11 "B"], attributes=[1, 2], target=2)
    @test all(predict(NearestNeighborLearner(ds, 1), [x]) == c for (x, c) in [(0, "A"), (11, "B")]);
    @test all(predict(NearestNeighborLearner(ds, 5), [x]) == "A" for x in (0, 11));
end

# [Section 19.7.5] the separator of two points is their perpendicular bisector, with the margin
# half their distance
let svc = fit!(SVC(), [0.0 0.0; 2.0 2.0], [-1.0, 1.0])
    @test isapprox(predict_score(svc, [1.0 1.0])[1], 0.0, atol=1e-6);
    @test predict(svc, [0.9 0.9; 1.1 1.1]) == [-1.0, 1.0];
    @test isapprox(1 / norm(svc.w), sqrt(2), atol=1e-6);
end

# a constant target lies in the tube of a flat regressor, without support vectors
let svr = fit!(SVR(), reshape([0.0, 1.0, 2.0], :, 1), [3.0, 3.0, 3.0])
    @test isempty(svr.alphas_p) && predict(svr, reshape([5.0], 1, 1)) ≈ [3.0];
end

# an ensemble of one learner predicts as that learner, a forest of one tree has one predictor
let restaurant = RestaurantDataSet()
    local ensemble = EnsembleLearner(restaurant, [PluralityLearner]);
    @test all(predict(ensemble, restaurant.examples[i, :]) == predict(PluralityLearner(restaurant), restaurant.examples[i, :]) for i in 1:12);
    @test length(RandomForest(restaurant, n=1, rng=MersenneTwister(1)).predictors) == 1;
    local predictions(rf) = [predict(rf, restaurant.examples[i, :]) for i in 1:12];
    @test predictions(RandomForest(restaurant, rng=MersenneTwister(4))) == predictions(RandomForest(restaurant, rng=MersenneTwister(4)));
    # the learning curve on all the examples but one tests a single example
    local curve = learning_curve(DecisionTreeLearner, restaurant, trials=1, sizes=[11], rng=MersenneTwister(1));
    @test curve[1][1] == 11 && curve[1][2] in (0.0, 1.0);
end
# the single example left out has the class of all the others, so it is classified right on every seed
let ds = DataSet(examples=[0 1 1; 1 0 1; 1 1 1; 0 0 1; 1 0 1], attributes=[1, 2, 3], target=3)
    for seed in 1:5
        @test learning_curve(DecisionTreeLearner, ds, trials=1, sizes=[4], rng=MersenneTwister(seed)) == [(4, 1.0)];
    end
end

# a single predictor is the weighted majority
@test weighted_majority([ConstantLearner("A")], [0.1])([1]) == "A";

# a weight of 0 is never replicated, integer multiples are exact, n = 0 gives nothing
@test weighted_replicate(["A", "B"], [0, 1], 3, rng=MersenneTwister(1)) == ["B", "B", "B"];
@test weighted_replicate(["A", "B"], [1, 3], 8) == ["A", "A", "B", "B", "B", "B", "B", "B"];
@test isempty(weighted_replicate(["A", "B"], [1, 1], 0));

# naive Bayes on examples of a single class predicts it
let ds = DataSet(examples=Any[1 "y"; 2 "y"], attributes=[1, 2], target=2)
    @test predict(NaiveBayesLearner(ds, continuous=false), [1]) == "y";
    @test predict(NaiveBayesLearner(ds, continuous=false), [3]) == "y";
end
# a value never seen says nothing about the class, so the prior decides, whichever class is listed first
for examples in (Any[1 "a"; 1 "a"; 2 "b"], Any[2 "b"; 1 "a"; 1 "a"])
    @test predict(NaiveBayesLearner(DataSet(examples=examples, attributes=[1, 2], target=2), continuous=false), [3]) == "a";
end

# EM with a single component fits the sample mean (and the frequencies) with weight 1
let model = gaussian_mixture_em([1.0 2.0; 3.0 4.0; 5.0 0.0], 1, rng=MersenneTwister(1))
    @test model["means"] ≈ [3.0 2.0] && model["weights"] ≈ [1.0];
end
let model = naive_bayes_em([1 0; 1 1; 0 1; 1 1], 1, rng=MersenneTwister(1))
    @test model["probabilities"] ≈ [0.75 0.75] && model["weights"] ≈ [1.0];
end

# a data set of a single example
let ds = DataSet(examples=[1 2 3], attributes=[1, 2, 3], target=3)
    @test ds.inputs == [1, 2] && ds.values == [[1], [2], [3]];
end

# the smoothing of the counts gives an unseen observation the default count
let cpd = CountingProbabilityDistribution(["a", "a"], default=1)
    @test cpd["b"] == 1 / 4 && cpd["a"] == 3 / 4;
    @test isempty(top(CountingProbabilityDistribution(), 3));
end

# [Figure 19.5] PLURALITY-VALUE breaks a tie at random: over several seeds both classes come out,
# and nothing else
let ds = DataSet(examples=[1 0 0; 0 1 1], attributes=[1, 2, 3], target=3)
    @test Set(plurality_value(ds, ds.examples, rng=MersenneTwister(seed)).result for seed in 1:30) == Set([0, 1]);
end

# [Figure 19.8] when the validation errors of all the sizes tie, model selection keeps the first size
struct SizeLearner <: aima.AbstractLearner
    size::Int64
end
SizeLearner(ds::DataSet, size::Int64) = SizeLearner(size);
aima.predict(l::SizeLearner, example::AbstractVector) = 1;
let ds = DataSet(examples=[0 1 1; 1 0 0; 1 1 1; 0 0 0], attributes=[1, 2, 3], target=3)
    @test cross_validation_wrapper(SizeLearner, ds, k=2, rng=MersenneTwister(1)).size == 1;
end

# [Figure 19.11] DECISION-LIST-LEARNING and the learners trained on a single example predict its class
let ds = DataSet(examples=Any[7 "C"], attributes=[1, 2], target=2)
    @test predict(NearestNeighborLearner(ds), [100]) == "C";
    @test predict(NaiveBayesLearner(ds, continuous=false), [7]) == "C";
    @test predict(DecisionTreeLearner(ds), [100]) == "C";
    @test all(predict(RandomForest(ds, n=3, rng=MersenneTwister(seed)), [7]) == "C" for seed in 1:5);
end

# [Section 19.6] linear regression fits a single example exactly, logistic regression moves towards
# its class, and a perceptron of a single class predicts it
let one = DataSet(examples=[1.0 3.0], attributes=[1, 2], target=2), positive = DataSet(examples=[2.0 1.0], attributes=[1, 2], target=2)
    for seed in 1:5
        @test isapprox(predict(LinearRegressionLearner(one, learning_rate=0.1, epochs=2000, rng=MersenneTwister(seed)), [1.0]), 3.0, atol=1e-6);
        @test predict(LogisticLinearLearner(positive, learning_rate=1.0, epochs=2000, rng=MersenneTwister(seed)), [2.0]) > 0.95;
    end
    local single_class = DataSet(examples=[5.0 3.0 2; 4.0 3.5 2], attributes=[1, 2, 3], target=3);
    classes_to_numbers(single_class, nothing);
    @test predict(PerceptronLearner(single_class, epochs=50, rng=MersenneTwister(1)), [5.0, 3.0]) == 1;
    @test predict(PerceptronLearner(DataSet(examples=[5.0 3.0 1], attributes=[1, 2, 3], target=3), epochs=50, rng=MersenneTwister(1)), [5.0, 3.0]) == 1;
end

# [Section 19.7.1] a tie of the k nearest neighbors goes to the first example of the data set
@test predict(NearestNeighborLearner(DataSet(examples=Any[0 "A"; 2 "B"], attributes=[1, 2], target=2), 2), [1]) == "A";
@test predict(NearestNeighborLearner(DataSet(examples=Any[2 "B"; 0 "A"], attributes=[1, 2], target=2), 2), [1]) == "B";

# ensembles and weighted majorities break their ties by the first answer
let restaurant = RestaurantDataSet()
    @test weighted_majority([ConstantLearner("A"), ConstantLearner("B")], [0.5, 0.5])([1]) == "A";
    @test weighted_majority([ConstantLearner("B"), ConstantLearner("A")], [0.5, 0.5])([1]) == "B";
    @test weighted_mode(["x", "y", "y", "x"], [1, 1, 1, 1]) == "x";
end

# a support vector regression of a single example predicts its target there
@test predict(fit!(SVR(), reshape([2.0], 1, 1), [5.0]), reshape([2.0], 1, 1)) ≈ [5.0];

# a single item is replicated with any weight
@test weighted_replicate(["A"], [3], 4) == ["A", "A", "A", "A"];

# naive Bayes: an attribute value seen only with the other class has probability 0 for this one
# (no smoothing beyond the values of the domain), so the evidence decides against the prior
let ds = DataSet(examples=Any[1 "y"; 1 "y"; 2 "n"], attributes=[1, 2], target=2)
    @test predict(NaiveBayesLearner(ds, continuous=false), [2]) == "n" && predict(NaiveBayesLearner(ds, continuous=false), [1]) == "y";
end

# Gaussian naive Bayes: a class of a single example, a single class
let ds = DataSet(examples=[1.0 0; 3.0 1], attributes=[1, 2], target=2)
    @test predict(NaiveBayesLearner(ds), [3.0]) == 1 && predict(NaiveBayesLearner(ds), [1.0]) == 0;
    @test predict(NaiveBayesLearner(DataSet(examples=[1.0 0; 1.4 0], attributes=[1, 2], target=2)), [9.2]) == 0;
    @test predict(NaiveBayesLearner(DataSet(examples=[1.0 0], attributes=[1, 2], target=2)), [5.0]) == 0;
end

# [Section 20.3] EM with no iterations returns its starting point: uniform weights, the means at data
# points, the initial probabilities given
let model = gaussian_mixture_em([1.0 2.0; 3.0 4.0; 5.0 0.0], 2, max_iterations=0, rng=MersenneTwister(1))
    @test model["weights"] == [0.5, 0.5];
    @test all(any(model["means"][i, :] == row for row in eachrow([1.0 2.0; 3.0 4.0; 5.0 0.0])) for i in 1:2);
end
@test naive_bayes_em([1 0; 1 1; 0 1; 1 1], 2, max_iterations=0, initial_probabilities=[0.3 0.6; 0.8 0.1])["probabilities"] == [0.3 0.6; 0.8 0.1];

# Baum-Welch: no observations leave the model as it is, and a single observation has
# no transition, so only the prior and the sensor model are learned
let hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    local same = baum_welch(hmm, Bool[]);
    @test same.transition_model == hmm.transition_model && same.sensor_model == hmm.sensor_model && same.prior == hmm.prior;
    local one = baum_welch(hmm, [true], iterations=1);
    @test one.transition_model == hmm.transition_model && one.prior ≈ [0.45, 0.1] ./ 0.55 && one.sensor_model[1] == [1.0, 1.0];
end

# back-propagation on a single example learns it
let ds = DataSet(examples=[1.0 0.0 1], attributes=[1, 2, 3], target=3)
    for seed in 1:3
        local network = back_propagation_learning!(ds, neural_network(2, [2], 1), 0.5, 500, rng=MersenneTwister(seed));
        local output = network[end][1];
        for (u, v) in zip(network[1], [1.0, 0.0])
            u.value = v;
        end
        for layer in network[2:end], u in layer
            u.value = u.activation(sum(i.value * w for (i, w) in zip(u.inputs, u.weights)));
        end
        @test output.value > 0.9;
    end
end

# a data set without examples has empty domains, and the counts of a single observation give it
# probability 1 and every other value 0
let ds = DataSet(examples=zeros(Int64, 0, 3), attributes=[1, 2, 3], target=3)
    @test size(ds.examples, 1) == 0 && all(isempty, ds.values);
end
let cpd = CountingProbabilityDistribution(["a"])
    @test cpd["a"] == 1.0 && cpd["b"] == 0.0;
end

# [Figure 19.8] when a single size fits the examples (here the size 1, which predicts the target
# x1 while every larger size predicts 1 - x1), model selection returns it once the training
# errors of the larger sizes stop changing
struct OneSizeLearner <: aima.AbstractLearner
    size::Int64
end
OneSizeLearner(ds::DataSet, size::Int64) = OneSizeLearner(size);
aima.predict(l::OneSizeLearner, example::AbstractVector) = (l.size == 1) ? example[1] : 1 - example[1];
let ds = DataSet(examples=[0 1 0; 1 0 1; 1 1 1; 0 0 0], attributes=[1, 2, 3], target=3)
    for seed in 1:3
        @test cross_validation_wrapper(OneSizeLearner, ds, k=2, rng=MersenneTwister(seed)).size == 1;
    end
end
