using Test;

using aima;

# Exercises new in the 4th edition, chapter 23 (Natural Language Processing), by the ids of
# aima-exercises

close_to(x, y; tol=1e-12) = abs(x - y) <= tol;

@testset "ch4e23_ex1" begin
    # 4e/23/LPCS
    local corpus = split("the cat sat on the mat and the dog sat on the log");
    local vocabulary = union(Set(corpus), Set(["bird", "tree"]));
    local N, d = length(corpus), length(vocabulary);
    for alpha in (0, 1, 2, 5)
        local dist = CountingProbabilityDistribution(default=alpha);
        for w in vocabulary
            smooth_for_observation(dist, w);
        end
        for w in corpus
            add(dist, w);
        end
        # CountingProbabilityDistribution with default alpha gives (x_w + alpha) / (N + alpha d)
        for w in vocabulary
            @test close_to(dist[w], (count(==(w), corpus) + alpha) / (N + alpha * d));
        end
    end
    # a larger alpha moves every estimate towards the uniform 1 / d
    for w in vocabulary
        local estimates = [(count(==(w), corpus) + a) / (N + a * d) for a in (0, 1, 2, 5, 100)];
        local gaps = [abs(e - 1 / d) for e in estimates];
        @test all(x >= y for (x, y) in zip(gaps, gaps[2:end]));
    end
end
