using Test;

using Random;

using aima;

# Exercises new in the 4th edition, chapter 20 (Learning Probabilistic Models), by the ids of
# aima-exercises

close_to(x, y; tol=1e-9) = abs(x - y) <= tol;

# a DataSet of the examples (the target last) with the given values of each attribute
dataset_of(examples, values) = DataSet(examples=permutedims(hcat(examples...)), values=values);

# P(Y = classes[1] | x) of the naive Bayes model counted on examples (features first, class last), as
# NaiveBayesDiscreteModel counts it; the features take the values of the classes
function naive_bayes_posterior(examples, x; smoothing=0, classes=(1, -1))
    local prior = CountingProbabilityDistribution(default=smoothing);
    local dists = Dict();
    for v in classes
        smooth_for_observation(prior, v);
        for i in 1:length(x)
            dists[(v, i)] = CountingProbabilityDistribution(default=smoothing);
            for f in classes
                smooth_for_observation(dists[(v, i)], f);
            end
        end
    end
    for e in examples
        add(prior, e[end]);
        for (i, f) in enumerate(e[1:(end - 1)])
            add(dists[(e[end], i)], f);
        end
    end
    local score = Dict(v=>prior[v] * prod(dists[(v, i)][f] for (i, f) in enumerate(x)) for v in classes);
    return score[classes[1]] / sum(values(score));
end

@testset "ch4e20_ex1" begin
    # 4e/20/MISC.A
    local rng = MersenneTwister(1);
    local K = 2;
    local function example()
        local y = (rand(rng) < 0.7) ? 1 : -1;
        return vcat([(rand(rng) < 0.65) ? y : -y for _ in 1:K], [y]);
    end
    local doubled(e) = vcat(e[1:K], e[1:K], [e[end]]);
    local function accuracy(train, test, double)
        if (double)
            train, test = [doubled(e) for e in train], [doubled(e) for e in test];
        end
        local n = length(train[1]) - 1;
        local h = NaiveBayesLearner(dataset_of(train, fill([1, -1], n + 1)), continuous=false, smoothing=1);
        return count(e -> predict(h, e[1:(end - 1)]) == e[end], test);
    end
    local verdicts = Dict("i"=>false, "ii"=>false, "iv"=>false, "v"=>false, "vi"=>true);
    for _ in 1:200
        local train, test = [example() for _ in 1:12], [example() for _ in 1:30];
        local original, twice = accuracy(train, test, false), accuracy(train, test, true);
        verdicts["i"] |= original > twice;
        verdicts["ii"] |= twice > original;
        for e in train
            local p = naive_bayes_posterior(train, e[1:K], smoothing=1);
            local q = naive_bayes_posterior([doubled(d) for d in train], vcat(e[1:K], e[1:K]), smoothing=1);
            verdicts["iv"] |= abs(p - 0.5) > abs(q - 0.5) + 1e-9;
            verdicts["v"] |= abs(q - 0.5) > abs(p - 0.5) + 1e-9;
            verdicts["vi"] &= close_to(p, q);
        end
    end
    # (i), (v) true and (vi) false, as in the authors' answer; (iii) is false since (i) is true.
    # But (ii) and (iv) are true as well, while the authors' answer says false: doubling the
    # features doubles their log-likelihood ratio and not the log prior odds, so when the prior and
    # the features disagree the doubled features can turn a wrong prediction of the prior into a
    # right one, and the posterior of the original features, nearer to the prior, can be the more
    # extreme
    @test verdicts == Dict("i"=>true, "ii"=>true, "iv"=>true, "v"=>true, "vi"=>false);
end

@testset "ch4e20_ex2" begin
    # 4e/20/MISC.F
    local F1 = [0, 0, 1, 0, 1, 1, 1, 1];
    local Y = [0, 0, 0, 1, 1, 0, 0, 1];
    # the estimate of CountingProbabilityDistribution on the examples with Y = 0 is their frequency
    local dist = CountingProbabilityDistribution([f for (f, y) in zip(F1, Y) if y == 0]);
    @test close_to(dist[1], count(((f, y),) -> f == 1 && y == 0, zip(F1, Y)) / count(==(0), Y));
    @test close_to(dist[0] + dist[1], 1);
end

@testset "ch4e20_ex3" begin
    # 4e/20/NBSP
    local hours, words, senders = collect(1:24), ["yes", "no"], ["K", "S", "U"];
    local examples = [[3, "yes", "S", "spam"], [14, "no", "K", "ham"], [15, "no", "K", "ham"]];
    # (a) the free parameters: 1 for the class, (24 - 1) * 2, (2 - 1) * 2 and (3 - 1) * 2
    @test 1 + (length(hours) - 1) * 2 + (length(words) - 1) * 2 + (length(senders) - 1) * 2 == 53;
    # (b) the maximum-likelihood estimates, as in the authors' answer
    local prior = CountingProbabilityDistribution([e[end] for e in examples]);
    @test close_to(prior["spam"], 1 / 3);
    local given(c, i) = CountingProbabilityDistribution([e[i] for e in examples if e[end] == c]);
    @test close_to(given("spam", 1)[3], 1) && close_to(given("ham", 1)[14], 1 / 2);
    @test close_to(given("ham", 1)[15], 1 / 2) && close_to(given("spam", 2)["yes"], 1);
    @test close_to(given("spam", 3)["S"], 1) && close_to(given("ham", 3)["K"], 1);
    # (c) both classes give (H = 3, W = no, E = U) the likelihood 0
    local x = [3, "no", "U"];
    @test all(prior[c] * prod(given(c, i)[v] for (i, v) in enumerate(x)) == 0 for c in ("spam", "ham"));
end

const STOP = vcat(fill(("g", "r", "w"), 3), fill(("r", "g", "w"), 3), [("r", "r", "b")]);

@testset "ch4e20_ex4" begin
    # 4e/20/STOP
    local function frequency(event, given=d -> true)
        local chosen = [d for d in STOP if given(d)];
        return count(event, chosen) // length(chosen);
    end
    local pw = frequency(d -> d[3] == "w");
    local s1 = Dict(w=>frequency(d -> d[1] == "r", d -> d[3] == w) for w in ("w", "b"));
    local s2 = Dict(w=>frequency(d -> d[2] == "r", d -> d[3] == w) for w in ("w", "b"));
    # (a) the counts are those of the naive Bayes learner
    local h = NaiveBayesLearner(dataset_of([collect(d) for d in STOP], [["g", "r"], ["g", "r"], ["w", "b"]]), continuous=false);
    @test predict(h, ["g", "r"]) == "w";
    # (b) the posterior of the naive Bayes net, by enumeration, is Bayes' rule on the counts
    local net = BayesianNetwork([("W", "", Float64(pw)), ("S1", "W", Dict(true=>Float64(s1["w"]), false=>Float64(s1["b"]))),
                                ("S2", "W", Dict(true=>Float64(s2["w"]), false=>Float64(s2["b"])))]);
    local broken = enumeration_ask("W", Dict("S1"=>true, "S2"=>true), net)[false];
    local bayes = (1 - pw) * s1["b"] * s2["b"] / ((1 - pw) * s1["b"] * s2["b"] + pw * s1["w"] * s2["w"]);
    @test close_to(broken, Float64(bayes));
    # (c) the full model gives the frequency among the days with both lights red, which differs
    # from the naive Bayes posterior: the lights are not independent given W
    local full = frequency(d -> d[3] == "b", d -> d[1:2] == ("r", "r"));
    @test !close_to(Float64(full), broken);
end

@testset "ch4e20_ex6" begin
    # 4e/20/BOWS
    local spam = Dict("note"=>1 / 6, "to"=>1 / 8, "self"=>1 / 4, "become"=>1 / 4, "perfect"=>1 / 8);
    local ham = Dict("note"=>1 / 8, "to"=>1 / 3, "self"=>1 / 4, "become"=>1 / 12, "perfect"=>1 / 12);
    local function label(prior, email)
        local s = prior * prod(spam[w] for w in email);
        local h = (1 - prior) * prod(ham[w] for w in email);
        return (s > h) ? "spam" : "ham";
    end
    # (a) the threshold, by bisection, is where the two scores are equal
    local low, high = 0.0, 1.0;
    for _ in 1:60
        local middle = (low + high) / 2;
        if (label(middle, ["perfect", "note"]) == "spam")
            high = middle;
        else
            low = middle;
        end
    end
    @test close_to(high * spam["perfect"] * spam["note"], (1 - high) * ham["perfect"] * ham["note"], tol=1e-12);
    # (b) the word estimates of CountingProbabilityDistribution are the word frequencies in each class
    local training = [("dear sir i write to you in hope of recovering my gold watch", "spam"),
                    ("hey lunch at 12", "ham"), ("fine watch it tomorrow night", "ham")];
    local tokens(c) = [w for (text, d) in training if d == c for w in split(text)];
    local words = Dict(c=>CountingProbabilityDistribution(tokens(c)) for c in ("spam", "ham"));
    for c in ("spam", "ham")
        @test all(close_to(words[c][w], count(==(w), tokens(c)) / length(tokens(c))) for w in Set(tokens(c)));
    end
    @test words["ham"]["gauntlet"] == 0;
    local classes = CountingProbabilityDistribution([c for (text, c) in training]);
    @test close_to(classes["ham"] + classes["spam"], 1);
end

function hierarchical(p1, p2, q0, q1, r)
    local x(p) = Dict(true=>p, false=>1 - p);  # P(X = 1 | Y)
    return BayesianNetwork([("Z", "", r), ("Y1", "Z", Dict(true=>q1, false=>q0)), ("Y2", "Z", Dict(true=>q1, false=>q0)),
                            ("X11", "Y1", x(p1)), ("X21", "Y1", x(p2)), ("X12", "Y2", x(p1)), ("X22", "Y2", x(p2))]);
end

@testset "ch4e20_ex8" begin
    # 4e/20/HNBM
    local names = ["X11", "X21", "X12", "X22", "Y1", "Y2", "Z"];
    local rows = Dict("X11"=>[0, 1, 1, 0, 1, 0, 1, 1, 1, 0], "X21"=>[0, 0, 0, 1, 1, 1, 0, 1, 0, 0],
                    "X12"=>[0, 0, 0, 0, 0, 0, 1, 0, 0, 0], "X22"=>[0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                    "Y1"=>[0, 0, 0, 0, 1, 1, 1, 1, 1, 0], "Y2"=>[0, 0, 0, 1, 1, 1, 1, 1, 0, 0],
                    "Z"=>[0, 0, 0, 0, 1, 1, 1, 1, 0, 0]);
    local samples = [Dict(v=>rows[v][k] for v in names) for k in 1:10];
    local function likelihood(p1, p2, q0, q1, r)
        local net = hierarchical(p1, p2, q0, q1, r);
        return sum(log(max(probability(variable_node(net, v), Bool(s[v]), Dict(k=>Bool(x) for (k, x) in s)), 1e-300))
                    for s in samples for v in names);
    end
    # (a) the counts maximize the likelihood: no move on a grid around them does better
    local n = length(samples);
    local p1 = (count(s -> s["X11"] == s["Y1"], samples) + count(s -> s["X12"] == s["Y2"], samples)) // (2 * n);
    local p2 = (count(s -> s["X21"] == s["Y1"], samples) + count(s -> s["X22"] == s["Y2"], samples)) // (2 * n);
    local r = count(s -> s["Z"] == 1, samples) // n;
    local q0 = sum(s["Y1"] + s["Y2"] for s in samples if s["Z"] == 0) // (2 * count(s -> s["Z"] == 0, samples));
    local q1 = sum(s["Y1"] + s["Y2"] for s in samples if s["Z"] == 1) // (2 * count(s -> s["Z"] == 1, samples));
    local best = [Float64(v) for v in (p1, p2, q0, q1, r)];
    local top = likelihood(best...);
    for i in 1:5, step in (-0.02, 0.02)
        local moved = copy(best);
        moved[i] = min(max(moved[i] + step, 1e-6), 1 - 1e-6);
        @test likelihood(moved...) <= top + 1e-9;
    end
    # (b) the posterior of Y2 depends on p1 and p2 through the evidence on X^2
    local e = Dict("X12"=>true, "X22"=>true, "Y1"=>true);
    local posteriors = Set(round(enumeration_ask("Y2", e, hierarchical(a, b, 0.3, 0.9, 0.4))[true], digits=9)
                            for (a, b) in ((0.6, 0.8), (0.6, 0.9), (0.7, 0.7)));
    @test length(posteriors) == 3;
end

@testset "ch4e20_ex11" begin
    # 4e/20/NBLP
    local rng = MersenneTwister(11);
    for _ in 1:20
        local n = Dict(k=>rand(rng, 0:9) for k in Iterators.product((0, 1), (0, 1), (0, 1)));     # (x1, x2, y)
        local function log_likelihood(lam, p1, p2)
            local total = 0.0;
            for ((x1, x2, y), c) in n
                local py = (y == 0) ? lam : 1 - lam;
                total = total + c * (log(py) + log((x1 == y) ? p1 : 1 - p1) + log((x2 == y) ? p2 : 1 - p2));
            end
            return total;
        end
        # the counting estimates of M2, where each feature has its own parameter
        local total = sum(values(n));
        local lam = sum(c for ((x1, x2, y), c) in n if y == 0; init=0) / total;
        local p1 = sum(c for ((x1, x2, y), c) in n if x1 == y; init=0) / total;
        local p2 = sum(c for ((x1, x2, y), c) in n if x2 == y; init=0) / total;
        if (!(0 < lam < 1 && 0 < p1 < 1 && 0 < p2 < 1))
            continue;
        end
        local top = log_likelihood(lam, p1, p2);
        local grid = [k / 200 for k in 1:199];
        # they maximize the likelihood of M2, one parameter at a time
        @test all(max(log_likelihood(q, p1, p2), log_likelihood(lam, q, p2), log_likelihood(lam, p1, q)) <= top + 1e-9
                  for q in grid);
        # (c) and its likelihood is at least that of M1, the case p1 = p2, at every p
        @test all(log_likelihood(lam, q, q) <= top + 1e-9 for q in grid);
    end
    # (b) the class of largest joint probability is the sign of the log odds of naive Bayes
    local function classify(lam, p, x1, x2)
        local joint(y) = ((y == 0) ? lam : 1 - lam) * ((x1 == y) ? p : 1 - p) * ((x2 == y) ? p : 1 - p);
        return aima.argmax([0, 1], joint);
    end
    # log P(Y = 0 | x1, x2) - log P(Y = 1 | x1, x2)
    local log_odds(lam, p, x1, x2) = log(lam / (1 - lam)) + sum(((x == 0) ? 1 : -1) * log(p / (1 - p)) for x in (x1, x2));
    for (lam, p) in ((3 // 4, 5 // 8), (3 // 5, 3 // 7)), x1 in (0, 1), x2 in (0, 1)
        @test classify(lam, p, x1, x2) == ((log_odds(lam, p, x1, x2) >= 0) ? 0 : 1);
    end
end
