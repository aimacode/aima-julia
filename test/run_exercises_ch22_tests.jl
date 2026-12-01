using Test;

using Random;

using aima;

# Tests of the exercises of chapter 22 (Natural Language Processing), 3rd edition.

flatland_words = extract_words(String(read("./aima-data/EN-text/flatland.txt")));

# 22-Natural-Language-Processing/ex_1
@testset "ch22_ex1" begin
    local models = [UnigramWordModel(flatland_words), NgramWordModel(2, flatland_words), NgramWordModel(3, flatland_words)];
    local vocabulary = Set(flatland_words);
    @test length(models[1].dict) == length(vocabulary);
    # the counts of the n-grams add up to the number of n-grams in the text
    for (n, model) in enumerate(models)
        @test sum(values(model.dict)) == model.number_of_observations == length(flatland_words) - n + 1;
        # the generated text has only words of the text
        @test all(w in vocabulary for w in split(samples(model, 30)));
    end
    # the perplexity of each model on the text it was trained on, over the same words, from the third
    local log_probability(n, i) = (n == 1) ? log(models[1][flatland_words[i]]) :
                                    log(models[n].conditional_probabilities[Tuple(flatland_words[(i - n + 1):(i - 1)])][flatland_words[i]]);
    local M = length(flatland_words) - 2;
    local perplexity = [exp(-sum(log_probability(n, i) for i in 3:length(flatland_words)) / M) for n in 1:3];
    @test perplexity[1] > perplexity[2] > perplexity[3] >= 1;
end

# 22-Natural-Language-Processing/ex_2
@testset "ch22_ex2" begin
    local words = vcat(flatland_words, extract_words(String(read("./aima-data/EN-text/wordlist.txt"))));
    local P = UnigramWordModel(words);
    local vocabulary = Set(words);
    local url = "thelongestlistofthelongeststuffatthelongestdomainnameatlonglast";
    local segmentation, probability = viterbi_text_segmentation(url, P);
    @test join(segmentation) == url;
    @test all(w in vocabulary for w in segmentation);
    @test probability > 0 && probability ≈ prod(P[w] for w in segmentation);
    @test segmentation[1:4] == ["the", "longest", "list", "of"];
end

# 22-Natural-Language-Processing/ex_3
@testset "ch22_ex3" begin
    local P = UnigramWordModel(flatland_words);
    local frequencies = [Float64(c) for (c, w) in top(P, 1000)];
    @test all(frequencies[i] >= frequencies[i + 1] for i in 1:999);
    # the alpha of the least squares of f_I - alpha / I
    local alpha = sum(frequencies[i] / i for i in 1:1000) / sum(1 / i^2 for i in 1:1000);
    local error(a) = sum((frequencies[i] - a / i)^2 for i in 1:1000);
    @test error(alpha) < error(0.9 * alpha) && error(alpha) < error(1.1 * alpha);
    @test error(alpha) < error(frequencies[1]);
end

# 22-Natural-Language-Processing/ex_4
@testset "ch22_ex4" begin
    local authors = [extract_words(String(read("./aima-data/EN-text/flatland.txt"))),
                    extract_words(String(read("./aima-data/EN-text/pride.txt")))];
    # the letter bigrams of 80% of the text of each author, smoothed by one more for each bigram
    local cut = [floor(Int64, 0.8 * length(w)) for w in authors];
    local models = [NgramCharModel(2, authors[a][1:cut[a]], default=1) for a in 1:2];
    # the log probability of a passage under the model, from its letter bigrams
    local bigrams_of(words) = [Tuple(w[i:(i + 1)]) for w in (" " * x for x in words) for i in 1:(length(w) - 1)];
    local score(model, words) = sum(log(model[b]) for b in bigrams_of(words));
    for a in 1:2, start in (cut[a] + 1):1000:(cut[a] + 5000)
        local passage = authors[a][start:min(start + 999, end)];
        @test score(models[a], passage) > score(models[3 - a], passage);
    end
end

# 22-Natural-Language-Processing/ex_5
@testset "ch22_ex5" begin
    local spam_words = ["free", "money", "win", "offer", "click", "cash"];
    local ham_words = ["meeting", "report", "lunch", "project", "tomorrow", "notes"];
    local rng = MersenneTwister(5);
    # a message has 3 words of its own vocabulary and 1 of the other
    message(vocabulary, other) = Set(vcat(shuffle(rng, vocabulary)[1:3], [rand(rng, other)]));
    local data = vcat([(message(spam_words, ham_words), "spam") for _ in 1:30],
                    [(message(ham_words, spam_words), "ham") for _ in 1:20]);
    local features = vcat(spam_words, ham_words);
    encode(msg) = Any[Int64(w in msg) for w in features];
    local train, test = data[1:2:end], data[2:2:end];
    local examples = permutedims(hcat([vcat(encode(m), [label]) for (m, label) in train]...));
    local nb = NaiveBayesLearner(DataSet(examples=examples, attributes=collect(1:13), target=13), continuous=false);
    local accuracy = sum(predict(nb, encode(m)) == label for (m, label) in test) / length(test);
    local labels = [label for (_, label) in train];
    local majority = (count(==("spam"), labels) >= count(==("ham"), labels)) ? "spam" : "ham";
    local baseline = sum(label == majority for (_, label) in test) / length(test);
    @test accuracy > baseline;
end
