using Test;
using Random;

using aima;

# Exercises of chapter 13 (Quantifying Uncertainty) of aima-exercises

# a joint distribution over boolean variables from a function of the values
function boolean_joint(variables::AbstractVector, p::Function)
    local P = JointProbabilityDistribution(variables);
    for values in Iterators.product((fill((true, false), length(variables)))...)
        P[values] = p(values...);
    end
    return P;
end

# the full joint distribution of Toothache, Catch and Cavity (Fig. 13.3)
dentist_table = Dict((true, true, true)=>0.108, (true, false, true)=>0.012,
                    (false, true, true)=>0.072, (false, false, true)=>0.008,
                    (true, true, false)=>0.016, (true, false, false)=>0.064,
                    (false, true, false)=>0.144, (false, false, false)=>0.576);
dentist = boolean_joint(["Toothache", "Catch", "Cavity"], (t, c, v) -> dentist_table[(t, c, v)]);

# P(Cavity | toothache or catch): the query summed over the evidence events that satisfy the disjunction
function cavity_given_toothache_or_catch(P::JointProbabilityDistribution)
    local q = Dict(v => sum(enumerate_joint([], Dict("Toothache"=>t, "Catch"=>c, "Cavity"=>v), P)
                            for (t, c) in ((true, true), (true, false), (false, true))) for v in (true, false));
    return q[true] / (q[true] + q[false]);
end

# 13-Quantifying-Uncertainity/ex_3
@testset "ch13_ex3" begin
    # statement 1 holds as P(a | c) / P(b | c) = P(a | b, c) / P(b | a, c) on any joint
    local rng = MersenneTwister(13);
    for _ in 1:20
        local w = Dict(k => rand(rng) for k in Iterators.product((true, false), (true, false), (true, false)));
        local total = sum(values(w));
        local P = boolean_joint(["A", "B", "C"], (a, b, c) -> w[(a, b, c)] / total);
        local lhs = enumerate_joint_ask("A", Dict("C"=>true), P)[true] / enumerate_joint_ask("B", Dict("C"=>true), P)[true];
        local rhs = enumerate_joint_ask("A", Dict("B"=>true, "C"=>true), P)[true] / enumerate_joint_ask("B", Dict("A"=>true, "C"=>true), P)[true];
        @test isapprox(lhs, rhs);
    end
    # statement 2 is false: A independent of B and C, which depend on each other
    local bc = Dict((true, true)=>0.4, (true, false)=>0.1, (false, true)=>0.1, (false, false)=>0.4);
    local P = boolean_joint(["A", "B", "C"], (a, b, c) -> 0.5 * bc[(b, c)]);
    @test isapprox(enumerate_joint_ask("A", Dict("B"=>true, "C"=>true), P)[true], enumerate_joint_ask("A", Dict(), P)[true]);
    @test !isapprox(enumerate_joint_ask("B", Dict("C"=>true), P)[true], enumerate_joint_ask("B", Dict(), P)[true]);
    # statement 3 is false: A and B fair independent coins, C = A xor B
    P = boolean_joint(["A", "B", "C"], (a, b, c) -> (c == xor(a, b)) ? 0.25 : 0.0);
    @test isapprox(enumerate_joint_ask("A", Dict("B"=>true), P)[true], enumerate_joint_ask("A", Dict(), P)[true]);
    @test !isapprox(enumerate_joint_ask("A", Dict("B"=>true, "C"=>true), P)[true], enumerate_joint_ask("A", Dict("C"=>true), P)[true]);
end

# 13-Quantifying-Uncertainity/ex_8
@testset "ch13_ex8" begin
    local entries = (f -> sum(p for (k, p) in dentist_table if (f(k...))));
    @test isapprox(enumerate_joint_ask("Toothache", Dict(), dentist)[true], entries((t, c, v) -> t));
    @test isapprox(enumerate_joint_ask("Cavity", Dict(), dentist)[true], entries((t, c, v) -> v));
    local toothache = enumerate_joint_ask("Toothache", Dict("Cavity"=>true), dentist);
    @test isapprox(toothache[true], entries((t, c, v) -> t && v) / entries((t, c, v) -> v));
    @test isapprox(toothache[true] + toothache[false], 1.0);
    @test isapprox(cavity_given_toothache_or_catch(dentist), entries((t, c, v) -> v && (t || c)) / entries((t, c, v) -> t || c));
end

# 13-Quantifying-Uncertainity/ex_9
@testset "ch13_ex9" begin
    local entries = (f -> sum(p for (k, p) in dentist_table if (f(k...))));
    @test isapprox(enumerate_joint_ask("Toothache", Dict(), dentist)[true], 0.2);
    @test isapprox(enumerate_joint_ask("Catch", Dict(), dentist)[true], entries((t, c, v) -> c));
    @test isapprox(enumerate_joint_ask("Cavity", Dict("Catch"=>true), dentist)[true], entries((t, c, v) -> c && v) / entries((t, c, v) -> c));
    @test isapprox(cavity_given_toothache_or_catch(dentist), 0.192 / 0.416);
end

# a disease and a test whose positive rate is 'sensitivity' with the disease and 'false_positive' without
disease_test(prior, sensitivity, false_positive) = BayesianNetwork([("Disease", "", prior),
                                                                    ("Positive", "Disease", Dict(true=>sensitivity, false=>false_positive))]);

bayes_rule(prior, sensitivity, false_positive) = prior * sensitivity / (prior * sensitivity + (1 - prior) * false_positive);

# 13-Quantifying-Uncertainity/ex_16
@testset "ch13_ex16" begin
    local posterior_a = enumeration_ask("Disease", Dict("Positive"=>true), disease_test(0.01, 0.95, 0.10))[true];
    local posterior_b = enumeration_ask("Disease", Dict("Positive"=>true), disease_test(0.01, 0.90, 0.05))[true];
    @test isapprox(posterior_a, bayes_rule(0.01, 0.95, 0.10));
    @test isapprox(posterior_b, bayes_rule(0.01, 0.90, 0.05));
    @test posterior_b > posterior_a;
end

# 13-Quantifying-Uncertainity/ex_18
@testset "ch13_ex18" begin
    local posterior = enumeration_ask("Disease", Dict("Positive"=>true), disease_test(1 / 10000, 0.99, 0.01))[true];
    @test isapprox(posterior, bayes_rule(1 / 10000, 0.99, 0.01));
    @test posterior < 0.01;
end

# 13-Quantifying-Uncertainity/ex_19
@testset "ch13_ex19" begin
    local posterior = enumeration_ask("Disease", Dict("Positive"=>true), disease_test(1 / 100000, 0.99, 0.01))[true];
    @test isapprox(posterior, bayes_rule(1 / 100000, 0.99, 0.01));
    @test posterior < enumeration_ask("Disease", Dict("Positive"=>true), disease_test(1 / 10000, 0.99, 0.01))[true];
end

# 13-Quantifying-Uncertainity/ex_22
@testset "ch13_ex22" begin
    for n in (2, 5, 10), k in (1, 2, 4)
        local bn = BayesianNetwork(vcat([("Fake", "", 1 / n)],
                                        [(string("Head", i), "Fake", Dict(true=>1.0, false=>0.5)) for i in 1:k]));
        local heads = Dict(string("Head", i)=>true for i in 1:k);
        @test isapprox(enumeration_ask("Fake", heads, bn)[true], 2^k / (2^k + n - 1));
        @test isapprox(elimination_ask("Fake", heads, bn)[true], 2^k / (2^k + n - 1));
        # the procedure errs when a normal coin shows k heads, as a fake coin never shows a tail
        @test isapprox(aima.enumerate_all(bn.variables, merge(heads, Dict("Fake"=>false)), bn), (n - 1) / n / 2^k);
    end
end

# 13-Quantifying-Uncertainity/ex_23
@testset "ch13_ex23" begin
    local p_s_m, p_m, p_s_not_m = 0.7, 1 / 50000, 0.01;
    local unnormalized = Dict(true=>p_s_m * p_m, false=>p_s_not_m * (1 - p_m));
    local P = ProbabilityDistribution(variable_name="Meningitis", frequencies=unnormalized);
    @test isapprox(P[true] + P[false], 1.0);
    @test isapprox(P[true] / P[false], unnormalized[true] / unnormalized[false]);
end

# 13-Quantifying-Uncertainity/ex_26
@testset "ch13_ex26" begin
    local taxi(prior) = BayesianNetwork([("Blue", "", prior), ("LooksBlue", "Blue", Dict(true=>0.75, false=>0.25))]);
    @test isapprox(enumeration_ask("Blue", Dict("LooksBlue"=>true), taxi(0.1))[true], bayes_rule(0.1, 0.75, 0.25));
    @test enumeration_ask("Blue", Dict("LooksBlue"=>true), taxi(0.1))[true] < 0.5;
    @test isapprox(enumeration_ask("Blue", Dict("LooksBlue"=>true), taxi(0.5))[true], 0.75);
end

# 13-Quantifying-Uncertainity/ex_27
@testset "ch13_ex27" begin
    local prior = 0.3;
    local likelihoods = [(0.8, 0.1), (0.6, 0.3), (0.2, 0.5), (0.9, 0.4)];
    local bn = BayesianNetwork(vcat([("Cause", "", prior)],
                                    [(string("Effect", i), "Cause", Dict(true=>l[1], false=>l[2])) for (i, l) in enumerate(likelihoods)]));
    for e in (Dict("Effect1"=>true), Dict("Effect2"=>false, "Effect4"=>true), Dict("Effect1"=>false, "Effect3"=>true, "Effect4"=>false))
        local like(c) = prod(begin
                                local p = likelihoods[parse(Int, k[7:end])][c ? 1 : 2];
                                v ? p : 1 - p;
                            end for (k, v) in e);
        local expected = prior * like(true) / (prior * like(true) + (1 - prior) * like(false));
        @test isapprox(enumeration_ask("Cause", e, bn)[true], expected);
    end
end

# 13-Quantifying-Uncertainity/ex_28
@testset "ch13_ex28" begin
    local corpus = Dict("sports"=>split("ball goal team match ball score team goal win coach"),
                        "politics"=>split("vote party law senate vote election law policy party debate"));
    local learner = NaiveBayesLearner(Dict((c, 0.5) => CountingProbabilityDistribution(collect(words), default=1) for (c, words) in corpus), simple=true);
    @test predict(learner, ["goal", "team", "ball"]) == "sports";
    @test predict(learner, ["vote", "senate", "law"]) == "politics";
end

# the pits of the frontier [1,3], [2,2], [3,1] consistent with breezes in [1,2] and [2,1] (section 13.6)
frontier = ["P13", "P22", "P31"];
consistent_frontier(p13, p22, p31) = (p13 || p22) && (p22 || p31);

# 13-Quantifying-Uncertainity/ex_29
@testset "ch13_ex29" begin
    # exactly 3 pits among the 15 squares other than [1,1]; [1,2] and [2,1] are known to have none,
    # so the other 10 squares hold 3 - (pits in the frontier) pits
    local placements(k) = binomial(10, 3 - k);
    local P = boolean_joint(frontier, (a, b, c) -> consistent_frontier(a, b, c) ? placements(a + b + c) : 0.0);
    local total = sum(consistent_frontier(a, b, c) ? placements(a + b + c) : 0 for a in (true, false), b in (true, false), c in (true, false));
    local p13 = enumerate_joint_ask("P13", Dict(), normalize(P));
    local p22 = enumerate_joint_ask("P22", Dict(), normalize(P));
    @test isapprox(p13[true], sum(consistent_frontier(true, b, c) ? placements(1 + b + c) : 0 for b in (true, false), c in (true, false)) / total);
    @test isapprox(p13[true] + p13[false], 1.0) && isapprox(p22[true] + p22[false], 1.0);
    @test p22[true] > p13[true];
    # the pits are no longer independent, and the values differ from those of the independent prior 0.2
    @test !is_independent(frontier, normalize(P));
    local independent = boolean_joint(frontier, (a, b, c) -> consistent_frontier(a, b, c) ? prod(x ? 0.2 : 0.8 for x in (a, b, c)) : 0.0);
    @test !isapprox(p13[true], enumerate_joint_ask("P13", Dict(), independent)[true], atol=1e-3);
    @test !isapprox(p22[true], enumerate_joint_ask("P22", Dict(), independent)[true], atol=1e-3);
end

# 13-Quantifying-Uncertainity/ex_30
@testset "ch13_ex30" begin
    for (q, p13_book, p22_book) in ((0.2, 0.31, 0.86), (0.01, nothing, nothing))
        local weight(a, b, c) = consistent_frontier(a, b, c) ? prod(x ? q : 1 - q for x in (a, b, c)) : 0.0;
        local P = boolean_joint(frontier, weight);
        local models = [(a, b, c) for a in (true, false), b in (true, false), c in (true, false) if consistent_frontier(a, b, c)];
        local total = sum(weight(m...) for m in models);
        local p13 = enumerate_joint_ask("P13", Dict(), P)[true];
        local p22 = enumerate_joint_ask("P22", Dict(), P)[true];
        @test isapprox(p13, sum(weight(m...) for m in models if (m[1])) / total);
        @test isapprox(p22, sum(weight(m...) for m in models if (m[2])) / total);
        if (p13_book !== nothing)
            @test isapprox(p13, p13_book, atol=0.005) && isapprox(p22, p22_book, atol=0.005);
        else
            # with rare pits, one pit in [2,2] explains both breezes: [1,3] is almost surely safe
            @test p13 < 0.02 && p22 > 0.98;
        end
    end
end
