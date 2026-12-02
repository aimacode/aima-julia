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
    p(P, X, e) = enumerate_joint_ask(X, e, P)[true];
    # as in the community answer: a and b mutually exclusive, P(a) = 0.3, P(b) = 0.5, c always true
    local exclusive = Dict((true, false)=>0.3, (false, true)=>0.5, (false, false)=>0.2, (true, true)=>0.0);
    P = boolean_joint(["A", "B", "C"], (a, b, c) -> c ? exclusive[(a, b)] : 0.0);
    @test p(P, "A", Dict("B"=>true, "C"=>true)) == p(P, "B", Dict("A"=>true, "C"=>true)) == 0;
    @test isapprox(p(P, "A", Dict("C"=>true)), 0.3) && isapprox(p(P, "B", Dict("C"=>true)), 0.5);
    # statement 2: A independent of (B, C), but B = C, as in the community answer
    P = boolean_joint(["A", "B", "C"], (a, b, c) -> (b == c) ? 0.25 : 0.0);
    @test isapprox(p(P, "A", Dict("B"=>true, "C"=>true)), 0.5);
    @test isapprox(p(P, "B", Dict("C"=>true)), 1) && isapprox(p(P, "B", Dict()), 0.5);
    # statement 3: A = B xor C with B and C independent, as in the community answer
    P = boolean_joint(["A", "B", "C"], (a, b, c) -> (a == (b != c)) ? 0.25 : 0.0);
    @test isapprox(p(P, "A", Dict("B"=>true)), 0.5) && isapprox(p(P, "A", Dict("C"=>true)), 0.5);
    @test p(P, "A", Dict("B"=>true, "C"=>true)) == 0;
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
    # as in the community answer
    @test isapprox(enumerate_joint_ask("Cavity", Dict(), dentist)[true], 0.2);
    @test isapprox(toothache[true], 0.6);
    @test isapprox(entries((t, c, v) -> v && (t || c)), 0.192) && isapprox(entries((t, c, v) -> !v && (t || c)), 0.224);
end

# 13-Quantifying-Uncertainity/ex_9
@testset "ch13_ex9" begin
    local entries = (f -> sum(p for (k, p) in dentist_table if (f(k...))));
    @test isapprox(enumerate_joint_ask("Toothache", Dict(), dentist)[true], 0.2);
    @test isapprox(enumerate_joint_ask("Catch", Dict(), dentist)[true], entries((t, c, v) -> c));
    @test isapprox(enumerate_joint_ask("Cavity", Dict("Catch"=>true), dentist)[true], entries((t, c, v) -> c && v) / entries((t, c, v) -> c));
    @test isapprox(cavity_given_toothache_or_catch(dentist), 0.192 / 0.416);
    # as in the community answer
    @test isapprox(enumerate_joint_ask("Catch", Dict(), dentist)[true], 0.34);
    @test round(enumerate_joint_ask("Cavity", Dict("Catch"=>true), dentist)[true], digits=4) == 0.5294;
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
    @test (round(posterior_a, digits=4), round(posterior_b, digits=4)) == (0.0876, 0.1538);    # as in the community answer
end

# 13-Quantifying-Uncertainity/ex_18
@testset "ch13_ex18" begin
    local posterior = enumeration_ask("Disease", Dict("Positive"=>true), disease_test(1 / 10000, 0.99, 0.01))[true];
    @test isapprox(posterior, bayes_rule(1 / 10000, 0.99, 0.01));
    @test posterior < 0.01;
    @test round(posterior, digits=4) == 0.0098;    # as in the community answer
end

# 13-Quantifying-Uncertainity/ex_19
@testset "ch13_ex19" begin
    local posterior = enumeration_ask("Disease", Dict("Positive"=>true), disease_test(1 / 100000, 0.99, 0.01))[true];
    @test isapprox(posterior, bayes_rule(1 / 100000, 0.99, 0.01));
    @test posterior < enumeration_ask("Disease", Dict("Positive"=>true), disease_test(1 / 10000, 0.99, 0.01))[true];
    @test round(posterior, digits=5) == 0.00099;    # as in the community answer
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
    # as in the community answer: 2^k / (2^k + n - 1), and an error of 0.014 for n = 10 and k = 6
    local bn = BayesianNetwork(vcat([("Fake", "", 1 / 10)], [(string("Head", i), "Fake", Dict(true=>1.0, false=>0.5)) for i in 1:6]));
    local heads = Dict(string("Head", i)=>true for i in 1:6);
    @test round(aima.enumerate_all(bn.variables, merge(heads, Dict("Fake"=>false)), bn), digits=3) == 0.014;
    @test isapprox(2 / (2 + 10 - 1), 2 / 11);
end

# 13-Quantifying-Uncertainity/ex_23
@testset "ch13_ex23" begin
    local p_s_m, p_m, p_s_not_m = 0.7, 1 / 50000, 0.01;
    local unnormalized = Dict(true=>p_s_m * p_m, false=>p_s_not_m * (1 - p_m));
    local P = ProbabilityDistribution(variable_name="Meningitis", frequencies=unnormalized);
    @test isapprox(P[true] + P[false], 1.0);
    @test isapprox(P[true] / P[false], unnormalized[true] / unnormalized[false]);
    # as in the community answer
    @test isapprox(unnormalized[true], 0.000014) && isapprox(unnormalized[false], 0.0099998);
    @test round(P[true], digits=4) == 0.0014;
end

# 13-Quantifying-Uncertainity/ex_26
@testset "ch13_ex26" begin
    local taxi(prior) = BayesianNetwork([("Blue", "", prior), ("LooksBlue", "Blue", Dict(true=>0.75, false=>0.25))]);
    @test isapprox(enumeration_ask("Blue", Dict("LooksBlue"=>true), taxi(0.1))[true], bayes_rule(0.1, 0.75, 0.25));
    @test enumeration_ask("Blue", Dict("LooksBlue"=>true), taxi(0.1))[true] < 0.5;
    @test isapprox(enumeration_ask("Blue", Dict("LooksBlue"=>true), taxi(0.5))[true], 0.75);
    @test isapprox(bayes_rule(0.1, 0.75, 0.25), 0.25);    # as in the community answer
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
    # the network of the community answer: E1 and E3 observed, E2 not
    local answer = BayesianNetwork([("Cause", "", 0.3), ("E1", "Cause", Dict(true=>0.8, false=>0.3)),
                                    ("E2", "Cause", Dict(true=>0.4, false=>0.9)), ("E3", "Cause", Dict(true=>0.6, false=>0.5))]);
    local unnormalized = Dict(c => (c ? 0.3 : 0.7) * (c ? 0.8 : 0.3) * (1 - (c ? 0.6 : 0.5)) for c in (true, false));
    # as in the community answer
    @test isapprox(unnormalized[true], 0.096) && isapprox(unnormalized[false], 0.105);
    @test round(enumeration_ask("Cause", Dict("E1"=>true, "E3"=>false), answer)[true], digits=3) == 0.478;
end

# 13-Quantifying-Uncertainity/ex_28
@testset "ch13_ex28" begin
    local corpus = Dict("sports"=>split("ball goal team match ball score team goal win coach"),
                        "politics"=>split("vote party law senate vote election law policy party debate"));
    local learner = NaiveBayesLearner(Dict((c, 0.5) => CountingProbabilityDistribution(collect(words), default=1) for (c, words) in corpus), simple=true);
    @test predict(learner, ["goal", "team", "ball"]) == "sports";
    @test predict(learner, ["vote", "senate", "law"]) == "politics";
    # the documents of the community answer, with the counts smoothed by one: "ball goal" (without
    # "team", which occurs in every sport document) is sport, "vote law" politics
    local vocabulary = ["ball", "goal", "team", "vote", "party", "law"];
    local documents = [("ball goal team", "sport"), ("goal team", "sport"), ("ball team", "sport"),
                        ("vote party", "politics"), ("party law", "politics"), ("vote law party", "politics")];
    local examples = permutedims(reduce(hcat, [vcat(Any[Int(w in split(text)) for w in vocabulary], [label]) for (text, label) in documents]));
    local discrete = NaiveBayesLearner(DataSet(examples=examples, attributes=collect(1:7), target=7), continuous=false);
    @test predict(discrete, [1, 1, 0, 0, 0, 0, nothing]) == "sport";      # "ball goal", as in the community answer
    @test predict(discrete, [0, 0, 0, 1, 0, 1, nothing]) == "politics";   # "vote law"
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
    # as in the community answer: 21/76 and 66/76, and 13/455 for two given squares
    @test isapprox(p13[true], 21 / 76) && isapprox(p22[true], 66 / 76);
    @test isapprox(binomial(13, 1) / binomial(15, 3), 13 / 455) && binomial(15, 3) == 455;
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
            @test (round(p13, digits=4), round(p22, digits=4)) == (0.0197, 0.9902);    # as in the community answer
        end
    end
end

# a wumpus world of 4 x 4 squares drawn from 'rng': a pit in each square but [1, 1] with
# probability 0.2, the wumpus and the gold in squares other than [1, 1]
function random_wumpus_world(rng::AbstractRNG)
    local squares = [(x, y) for x in 1:4 for y in 1:4 if ((x, y) != (1, 1))];
    local pits = [s for s in squares if (rand(rng) < 0.2)];
    local w = squares[1 + floor(Int64, rand(rng) * length(squares))];
    local g = squares[1 + floor(Int64, rand(rng) * length(squares))];
    return WumpusEnvironment(pits=pits, wumpus=w, gold=g);
end

cave_neighbours((x, y)) = [(a, b) for (a, b) in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)) if (1 <= a <= 4 && 1 <= b <= 4)];

# P(pit or wumpus) of each candidate square, from the full joint distribution of the pits of the
# frontier (section 13.6) and by counting the squares of the wumpus that agree with the stenches
function danger_by_enumeration(observations::Dict, candidates::AbstractVector)
    local frontier = sort(unique([n for s in keys(observations) for n in cave_neighbours(s) if !haskey(observations, n)]));
    local names = [string("P", s[1], s[2]) for s in frontier];
    local P = boolean_joint(names, function(pits...)
                                local holes = Set(s for (s, p) in zip(frontier, pits) if p);
                                local agrees = all(b == any(n in holes for n in cave_neighbours(s)) for (s, (b, _)) in observations);
                                return agrees ? prod((p ? 0.2 : 0.8) for p in pits; init=1.0) : 0.0;
                            end);
    local wumpus_squares = [(x, y) for x in 1:4 for y in 1:4 if ((x, y) != (1, 1) && !haskey(observations, (x, y)) &&
                            all(st == ((x, y) in cave_neighbours(s)) for (s, (_, st)) in observations))];
    return Dict(square=>(1 - (1 - ((square in frontier) ? enumerate_joint_ask(string("P", square[1], square[2]), Dict(), P)[true] : 0.2)) *
                            (1 - (square in wumpus_squares) / length(wumpus_squares))) for square in candidates);
end

@testset "ch13_ex31" begin
    # 13-Quantifying-Uncertainity/ex_31
    local risks = 0;
    local provably_unsafe_risk, best = false, true;
    for seed in 1:30
        local agent = ProbabilisticWumpusAgentProgram(4);
        local env, explorer = random_wumpus_world(MersenneTwister(seed)), Explorer(agent);
        add_object(env, explorer);
        for _ in 1:200
            is_done(env) && break;
            local taken = length(agent.risks);
            aima.step(env);
            if (length(agent.risks) > taken)    # no unvisited square was provably safe
                risks = risks + 1;
                local target, candidates = agent.risks[end];
                provably_unsafe_risk |= any(aima.safe(agent, s) for s in aima.cave_squares(agent) if !(s in agent.visited));
                local d = danger_by_enumeration(agent.observations, candidates);
                best &= isapprox(d[target], minimum(values(d)));
            end
        end
    end
    @test !provably_unsafe_risk && best;
    @test risks > 10;
end

@testset "ch13_ex4" begin
    # 13-Quantifying-Uncertainity/ex_4
    # the payoffs to Agent 1, who believes P(a) = 0.4, P(b) = 0.3 and P(a or b) = p_or, when Agent 2
    # bets on a, on b and on not (a or b) at the odds that Agent 1 considers fair (Figure 13.2)
    function de_finetti_payoffs(p_or; stake=10)
        local payoffs = Dict{Tuple{Bool, Bool}, Float64}();
        for a in (true, false), b in (true, false)
            local total = sum(holds ? -stake * (1 - q) : stake * q for (holds, q) in ((a, 0.4), (b, 0.3)));
            total = total + ((a || b) ? stake * (1 - p_or) : -stake * p_or);
            payoffs[(a, b)] = round(total, digits=9);
        end
        return payoffs;
    end
    # as in the community answer: P(a & b) = 0.2, the two tables of payoffs, and zero expectation
    @test isapprox(0.4 + 0.3 - 0.5, 0.2);
    @test de_finetti_payoffs(0.5) == Dict((true, true)=>-8, (true, false)=>2, (false, true)=>2, (false, false)=>2);
    @test de_finetti_payoffs(0.7) == Dict((true, true)=>-10, (true, false)=>0, (false, true)=>0, (false, false)=>0);
    for (p_or, joint) in ((0.5, Dict((true, true)=>0.2, (true, false)=>0.2, (false, true)=>0.1, (false, false)=>0.5)),
                        (0.7, Dict((true, true)=>0.0, (true, false)=>0.4, (false, true)=>0.3, (false, false)=>0.3)))
        local P = boolean_joint(["A", "B"], (a, b) -> joint[(a, b)]);
        @test isapprox(enumerate_joint_ask("A", Dict(), P)[true], 0.4) && isapprox(enumerate_joint_ask("B", Dict(), P)[true], 0.3);
        @test isapprox(1 - joint[(false, false)], p_or);
        @test isapprox(sum(joint[k] * de_finetti_payoffs(p_or)[k] for k in keys(joint)), 0, atol=1e-9);
    end
end

@testset "ch13_ex5" begin
    # 13-Quantifying-Uncertainity/ex_5
    # as in the community answer: atomic events exclude each other, cover everything, and their
    # disjunction over the models of a proposition is equivalent to it
    local symbols = map(expr, ["X1", "X2", "X3"]);
    local atoms = [associate("&", Tuple(v ? x : Expression("~", x) for (x, v) in zip(symbols, values)))
                    for values in Iterators.product((true, false), (true, false), (true, false))][:];
    for (i, a) in enumerate(atoms), b in atoms[(i + 1):end]
        @test tt_entails(Expression("&", a, b), expr("A & ~A"));
    end
    @test tt_true(associate("|", Tuple(atoms)));
    for phi in map(expr, ["X1 ==> (X2 | ~X3)", "(X1 <=> X2) & X3", "X1 | X2 | X3"])
        local dnf = associate("|", Tuple(a for a in atoms if tt_entails(a, phi)));
        @test tt_true(Expression("<=>", dnf, phi));
    end
end

@testset "ch13_ex7" begin
    # 13-Quantifying-Uncertainity/ex_7
    # as in the community answer: hands, royal flushes and fours of a kind
    local hands = binomial(52, 5);
    @test hands == 2598960;
    @test hands ÷ 4 == 649740 && hands % 4 == 0;
    local fours = count(kicker ÷ 4 != r for r in 0:12 for kicker in 0:51);
    @test fours == 624 && hands ÷ fours == 4165 && hands % fours == 0;
end

@testset "ch13_ex10" begin
    # 13-Quantifying-Uncertainity/ex_10
    # as in the community answer: E, needing 3 points against 5, wins with probability 99/128
    p_win(a, b) = (a == 0) ? 1 // 1 : ((b == 0) ? 0 // 1 : (p_win(a - 1, b) + p_win(a, b - 1)) / 2);
    @test p_win(3, 5) == 99 // 128;
    for a in 1:6, b in 1:6
        local n = a + b - 1;
        @test p_win(a, b) == sum(binomial(n, k) for k in a:n) // 2^n;
    end
end

@testset "ch13_ex11" begin
    # 13-Quantifying-Uncertainity/ex_11
    local symbols = ("bar", "bell", "lemon", "cherry");
    function payout(w)
        (w[1] == w[2] == w[3]) && return Dict("bar"=>20, "bell"=>15, "lemon"=>5, "cherry"=>3)[w[1]];
        (w[1] == w[2] == "cherry") && return 2;
        return (w[1] == "cherry") ? 1 : 0;
    end
    local outcomes = [(a, b, c) for a in symbols for b in symbols for c in symbols];
    local payback = sum(payout(w) for w in outcomes) // length(outcomes);
    @test payback == 61 // 64;                                       # as in the community answer
    @test count(w -> payout(w) > 0, outcomes) // 64 == 19 // 64;      # as in the community answer
    @test count(w -> payout(w) > 1, outcomes) // 64 == 7 // 64;       # as in the community answer
    # Wald's identity: the coins decrease by at most 1 per play, so the player goes broke exactly at 0
    @test 10 / (1 - payback) == 640 // 3;                            # as in the community answer
end

@testset "ch13_ex12" begin
    # 13-Quantifying-Uncertainity/ex_12
    # as in the community answer: payback 63/64, a payout with probability 19/64 (7/64 a net gain),
    # mean 512 plays (Wald) and median 15 plays from 8 coins
    local payout = Dict{Int64, Rational{Int64}}();
    for reels in Iterators.product(fill(("BAR", "BELL", "LEMON", "CHERRY"), 3)...)
        local win = (reels[1] == reels[2] == reels[3]) ? Dict("BAR"=>21, "BELL"=>16, "LEMON"=>5, "CHERRY"=>3)[reels[1]] :
                    ((reels[1] == reels[2] == "CHERRY") ? 2 : ((reels[1] == "CHERRY") ? 1 : 0));
        payout[win] = get(payout, win, 0 // 1) + 1 // 64;
    end
    @test sum(w * p for (w, p) in payout) == 63 // 64;
    @test 1 - payout[0] == 19 // 64;
    @test sum(p for (w, p) in payout if (w > 1)) == 7 // 64;
    @test 8 / (1 - 63 // 64) == 512;
    local coins, broke, t = Dict(8=>1.0), 0.0, 0;
    while (broke < 0.5)
        t = t + 1;
        local next = Dict{Int64, Float64}();
        for (c, p) in coins, (w, q) in payout
            if (c - 1 + w == 0)
                broke = broke + p * q;
            else
                next[c - 1 + w] = get(next, c - 1 + w, 0.0) + p * q;
            end
        end
        coins = next;
    end
    @test t == 15 && isapprox(broke, 0.514, atol=5e-4);
end

@testset "ch13_ex13" begin
    # 13-Quantifying-Uncertainity/ex_13
    local eps, delta = 0.001, 0.01;
    p_correct(n) = (1 - eps)^(n + 1) + (n + 1) * eps * (1 - eps)^n;
    local n = 1;
    while (p_correct(n + 1) >= 1 - delta)
        n = n + 1;
    end
    @test n == 147;    # as in the community answer
    @test round(p_correct(147), digits=6) == 0.990125 && round(p_correct(148), digits=6) == 0.989998;    # as in the community answer
end

@testset "ch13_ex14" begin
    # 13-Quantifying-Uncertainity/ex_14
    # as in the community answer: with eps = 0.002 and delta = 0.01 the largest n is 73
    local eps, delta = 0.002, 0.01;
    correct(n) = (1 - eps)^(n + 1) + (n + 1) * eps * (1 - eps)^n;
    local n = 0;
    while (correct(n + 1) >= 1 - delta)
        n = n + 1;
    end
    @test n == 73;
    @test isapprox(correct(73), 0.99018, atol=1e-5) && isapprox(correct(74), 0.98992, atol=1e-5);
end

@testset "ch13_ex17" begin
    # 13-Quantifying-Uncertainity/ex_17
    # as in the community answer: with x equal to 0.9 or 0.1, P(H2) = 0.5 but P(H2 | H1) = 0.82
    local net = BayesianNetwork([("Bias", "", 0.5), ("H1", "Bias", Dict(true=>0.9, false=>0.1)), ("H2", "Bias", Dict(true=>0.9, false=>0.1))]);
    @test isapprox(enumeration_ask("H2", Dict(), net)[true], 0.5);
    @test isapprox(enumeration_ask("H2", Dict("H1"=>true), net)[true], 0.82);
    for bias in (true, false)
        @test isapprox(enumeration_ask("H2", Dict("H1"=>true, "Bias"=>bias), net)[true], bias ? 0.9 : 0.1);
    end
end

@testset "ch13_ex25" begin
    # 13-Quantifying-Uncertainity/ex_25
    # as in the community answer: X and Y are independent given Z iff ag = ce and bh = df, the
    # entries a, ..., h of the joint being in the order (T, T, T), (T, T, F), ..., (F, F, F)
    local order = [(x, y, z) for x in (true, false) for y in (true, false) for z in (true, false)];
    joint(entries) = boolean_joint(["X", "Y", "Z"], (x, y, z) -> entries[findfirst(==((x, y, z)), order)]);
    cond_indep(P) = all(isapprox(enumerate_joint_ask("X", Dict("Y"=>y, "Z"=>z), P)[true], enumerate_joint_ask("X", Dict("Z"=>z), P)[true])
                        for y in (true, false) for z in (true, false));
    local rng = MersenneTwister(25);
    for _ in 1:50
        local pz, px, py = rand(rng), [rand(rng), rand(rng)], [rand(rng), rand(rng)];
        local ent = [(z ? pz : 1 - pz) * (x ? px[z ? 1 : 2] : 1 - px[z ? 1 : 2]) * (y ? py[z ? 1 : 2] : 1 - py[z ? 1 : 2]) for (x, y, z) in order];
        local (a, b, c, d, e, f, g, h) = ent;
        @test cond_indep(joint(ent));
        @test isapprox(a * g, c * e, atol=1e-12) && isapprox(b * h, d * f, atol=1e-12);
        local noisy = [v + rand(rng) for v in ent];
        noisy = noisy ./ sum(noisy);
        (a, b, c, d, e, f, g, h) = noisy;
        @test cond_indep(joint(noisy)) == (isapprox(a * g, c * e) && isapprox(b * h, d * f));
    end
end
