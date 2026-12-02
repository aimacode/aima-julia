using Test;

using Random;

using aima;

# Tests of the exercises of chapter 22 (Natural Language Processing), 3rd edition.

corpus(name) = extract_words(String(read("./aima-data/EN-text/$name.txt")));

flatland_words = corpus("flatland");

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
    # as in the community answer, with the five novels and essays of EN-text
    local Q = UnigramWordModel(vcat([corpus(name) for name in ("flatland", "pride", "sense", "federalist", "zola")]...));
    local expected = Dict(url=>"the longest list of the longest stuff at the longest domain name at long last",
                            "itisatruthuniversallyacknowledged"=>"it is a truth universally acknowledged",
                            "wheninthecourseofhumanevents"=>"when in the course of human events",
                            "choosespain"=>"choose spain");
    for (text, words_) in expected
        @test join(viterbi_text_segmentation(text, Q)[1], " ") == words_;
    end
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
    # as in the community answer: the counts of the words of Pride and Prejudice, and the alpha of the
    # least squares on the log-log graph (log f = log alpha - log rank) over all ranks and over the
    # ranks 10 to 1000
    local pride = corpus("pride");
    local frequency = Dict{String, Int64}();
    for w in pride
        frequency[w] = get(frequency, w, 0) + 1;
    end
    local counts = sort(collect(values(frequency)), rev=true);
    @test (sum(counts), length(counts), count(==(1), counts)) == (122826, 6325, 2425);
    @test counts[1:5] == [4330, 4162, 3609, 3585, 2228];
    local f, ranks = Float64.(counts), collect(1.0:length(counts));
    local log_alpha(range) = sum(log.(f[range]) .+ log.(ranks[range])) / length(range);
    @test round(exp(log_alpha(1:length(f)))) == 7638;
    local alpha_middle = exp(log_alpha(10:1000));
    @test round(alpha_middle) == 14864;
    local ratio = f[10:1000] ./ (alpha_middle ./ ranks[10:1000]);
    @test round(minimum(ratio), digits=2) == 0.79 && round(maximum(ratio), digits=2) == 1.50;
    local lx, ly = log.(ranks[10:1000]), log.(f[10:1000]);
    local slope = sum((lx .- sum(lx) / length(lx)) .* (ly .- sum(ly) / length(ly))) / sum((lx .- sum(lx) / length(lx)) .^ 2);
    @test round(slope, digits=2) == -1.13;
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
    # as in the community answer: the chunks of 300, 30 and 10 words of the last 3000 words of Austen and of
    # Abbott attributed correctly by the models of their first 15000 words, letters 1-, 2- and 3-grams
    # and words (a probability 0 counts as 1e-6, a tie goes to Austen)
    local texts = [corpus("pride"), corpus("flatland")];
    local held_out = [t[(end - 2999):end] for t in texts];
    local char_score(n) = function(model, words)
        local total = 0.0;
        for w in (" " * x for x in words), i in 1:(length(w) - n + 1)
            local dist = get(model.conditional_probabilities, Tuple(w[i:(i + n - 2)]), nothing);
            local p = (dist === nothing) ? 0.0 : dist[w[i + n - 1]];
            total += log((p > 0) ? p : 1e-6);
        end
        return total;
    end
    local word_score(model, words) = sum(log((model[w] > 0) ? model[w] : 1e-6) for w in words);
    local correct_chunks(models, score) = [Tuple(count(argmax(m -> score(models[m], held_out[a][i:(i + size - 1)]), 1:2) == a for i in 1:size:3000)
                                                for a in 1:2) for size in (300, 30, 10)];
    local expected = Dict(1=>[(9, 7), (71, 58), (185, 163)], 2=>[(10, 10), (89, 82), (232, 204)], 3=>[(10, 10), (90, 89), (240, 215)]);
    for (n, counts) in expected
        @test correct_chunks([NgramCharModel(n, t[1:15000]) for t in texts], char_score(n)) == counts;
    end
    @test correct_chunks([UnigramWordModel(t[1:15000]) for t in texts], word_score) == [(10, 10), (95, 77), (267, 197)];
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
    # as in the community answer (the accuracy of 1.0 depends on the messages drawn by Python's generator)
    @test length(train) == length(test) == 25 && count(l == "spam" for (_, l) in test) == 15 && count(l == "ham" for (_, l) in test) == 10;
    @test baseline == 0.6;
end
