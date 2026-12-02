using Test;
using Random;
using LinearAlgebra;

using aima;

import aima.utils.weighted_sampler;

# Exercises of chapter 14 (Probabilistic Reasoning) of aima-exercises

# the probability of a complete or partial assignment of the variables of a network
joint_probability(bn::AbstractBayesianNetwork, event::Dict) = aima.enumerate_all(bn.variables, event, bn);

all_booleans(n::Int) = vec(collect(Iterators.product(fill((true, false), n)...)));

# a bag of three biased coins, one drawn at random and flipped three times
function coin_network(p_heads::AbstractVector)
    local coins = ["a", "b", "c"];
    return DiscreteBayesianNetwork(vcat([("Coin", "", coins, Dict(()=>fill(1 / 3, 3)))],
                                        [(string("X", i), "Coin", ["heads", "tails"],
                                            Dict((c,)=>[p, 1 - p] for (c, p) in zip(coins, p_heads))) for i in 1:3]));
end

function check_coins(p_heads::AbstractVector)
    local bn = coin_network(p_heads);
    local e = Dict("X1"=>"heads", "X2"=>"heads", "X3"=>"tails");
    local by_enumeration = enumeration_ask("Coin", e, bn);
    local by_elimination = elimination_ask("Coin", e, bn);
    @test all(isapprox(by_enumeration[c], by_elimination[c]) for c in ["a", "b", "c"]);
    # with a uniform prior the posterior ranks the coins as the likelihood p^2 (1 - p) does
    local likelihood = Dict(c => p^2 * (1 - p) for (c, p) in zip(["a", "b", "c"], p_heads));
    @test argmax(c -> by_enumeration[c], ["a", "b", "c"]) == argmax(c -> likelihood[c], ["a", "b", "c"]);
    @test all(isapprox(by_enumeration[c], likelihood[c] / sum(values(likelihood))) for c in ["a", "b", "c"]);
    return argmax(c -> by_enumeration[c], ["a", "b", "c"]);
end

# 14-Probabilistic-Reasoning/ex_1
@testset "ch14_ex1" begin
    @test check_coins([0.2, 0.6, 0.8]) == "b";
    # as in the community answer
    local posterior = enumeration_ask("Coin", Dict("X1"=>"heads", "X2"=>"heads", "X3"=>"tails"), coin_network([0.2, 0.6, 0.8]));
    @test [round(posterior[c], digits=3) for c in ["a", "b", "c"]] == [0.105, 0.474, 0.421];
end

# 14-Probabilistic-Reasoning/ex_2
@testset "ch14_ex2" begin
    @test check_coins([0.3, 0.6, 0.75]) == "b";
    # as in the community answer
    local posterior = enumeration_ask("Coin", Dict("X1"=>"heads", "X2"=>"heads", "X3"=>"tails"), coin_network([0.3, 0.6, 0.75]));
    @test [round(posterior[c], digits=3) for c in ["a", "b", "c"]] == [0.181, 0.414, 0.405];
end

# 14-Probabilistic-Reasoning/ex_3
@testset "ch14_ex3" begin
    local rng = MersenneTwister(3);
    for _ in 1:10
        local theta_x, theta_y, theta_z = rand(rng), Dict(true=>rand(rng), false=>rand(rng)), Dict(true=>rand(rng), false=>rand(rng));
        local bn = BayesianNetwork([("X", "", theta_x), ("Y", "X", theta_y), ("Z", "Y", theta_z)]);
        for y in (true, false)
            @test isapprox(enumeration_ask("Z", Dict("Y"=>y), bn)[true], theta_z[y]);
            @test isapprox(elimination_ask("Z", Dict("Y"=>y), bn)[true], theta_z[y]);
        end
    end
end

# 14-Probabilistic-Reasoning/ex_4
@testset "ch14_ex4" begin
    local rng = MersenneTwister(4);
    local tf = [true, false];
    local table(parents::Int) = Dict(k => (p -> [p, 1 - p])(rand(rng)) for k in all_booleans(parents));
    for _ in 1:5
        # X has the parents U, V and Y has the parents V, W, X
        local p_x, p_y = table(2), table(3);
        local original = DiscreteBayesianNetwork([("U", "", tf, Dict(()=>[0.3, 0.7])), ("V", "", tf, Dict(()=>[0.6, 0.4])),
                                                ("W", "", tf, Dict(()=>[0.2, 0.8])),
                                                ("X", ["U", "V"], tf, p_x), ("Y", ["V", "W", "X"], tf, p_y)]);
        local P_x(x, u, v) = p_x[(u, v)][x ? 1 : 2];
        local P_y(y, v, w, x) = p_y[(v, w, x)][y ? 1 : 2];
        # the arc X -> Y reversed: Y gets the parents U, V, W and X the parents U, V, W, Y
        local new_y(y, u, v, w) = sum(P_y(y, v, w, x) * P_x(x, u, v) for x in tf);
        local q_y = Dict((u, v, w) => [new_y(true, u, v, w), new_y(false, u, v, w)] for (u, v, w) in all_booleans(3));
        local q_x = Dict((u, v, w, y) => [P_y(y, v, w, x) * P_x(x, u, v) / new_y(y, u, v, w) for x in tf] for (u, v, w, y) in all_booleans(4));
        local reversed = DiscreteBayesianNetwork([("U", "", tf, Dict(()=>[0.3, 0.7])), ("V", "", tf, Dict(()=>[0.6, 0.4])),
                                                ("W", "", tf, Dict(()=>[0.2, 0.8])),
                                                ("Y", ["U", "V", "W"], tf, q_y), ("X", ["U", "V", "W", "Y"], tf, q_x)]);
        @test all(isapprox(sum(values(d)), 1.0) for node in reversed.nodes for d in values(node.cpt));
        for values in all_booleans(5)
            local event = Dict(zip(["U", "V", "W", "X", "Y"], values));
            @test isapprox(joint_probability(original, event), joint_probability(reversed, event));
        end
        # the number of parameters, one per row of a boolean CPT, does not decrease
        local parameters(bn) = sum(length(node.cpt) for node in bn.nodes);
        @test parameters(reversed) >= parameters(original);
        @test (parameters(original), parameters(reversed)) == (15, 27);    # as in the community answer
    end
end

# 14-Probabilistic-Reasoning/ex_5
@testset "ch14_ex5" begin
    local bn = aima.burglary_network;
    @test isapprox(enumeration_ask("Burglary", Dict("Earthquake"=>true), bn)[true], enumeration_ask("Burglary", Dict(), bn)[true]);
    @test !isapprox(enumeration_ask("Burglary", Dict("Alarm"=>true, "Earthquake"=>true), bn)[true],
                    enumeration_ask("Burglary", Dict("Alarm"=>true), bn)[true]);
    # as in the community answer
    local alarm = enumeration_ask("Burglary", Dict("Alarm"=>true), bn)[true];
    local quake = enumeration_ask("Earthquake", Dict("Alarm"=>true), bn)[true];
    local both = enumeration_ask("Burglary", Dict("Alarm"=>true, "Earthquake"=>true), bn)[true];
    @test (round(alarm, digits=4), round(quake, digits=4), round(both, digits=4)) == (0.3736, 0.2310, 0.0033);
    @test round(joint_probability(bn, Dict("Alarm"=>true, "Burglary"=>true, "Earthquake"=>true)) / joint_probability(bn, Dict("Alarm"=>true)), digits=5) == 0.00076;
end

# 14-Probabilistic-Reasoning/ex_6
@testset "ch14_ex6" begin
    # A -> B -> Y -> C and A -> D, with the Markov blanket {B, C} of Y observed
    local with_y = BayesianNetwork([("A", "", 0.4), ("B", "A", Dict(true=>0.7, false=>0.2)), ("D", "A", Dict(true=>0.9, false=>0.3)),
                                    ("Y", "B", Dict(true=>0.6, false=>0.1)), ("C", "Y", Dict(true=>0.8, false=>0.25))]);
    local without_y = BayesianNetwork([("A", "", 0.4), ("B", "A", Dict(true=>0.7, false=>0.2)), ("D", "A", Dict(true=>0.9, false=>0.3)),
                                    ("C", "", 0.5)]);
    for b in (true, false), c in (true, false), X in ("A", "D")
        local e = Dict("B"=>b, "C"=>c);
        @test isapprox(enumeration_ask(X, e, with_y)[true], enumeration_ask(X, e, without_y)[true]);
    end
end

# 14-Probabilistic-Reasoning/ex_7
@testset "ch14_ex7" begin
    # network (a): the gene of the child depends on the genes of the parents, true stands for l
    local handedness(q, s, m) = BayesianNetwork([("GFather", "", q), ("GMother", "", q),
                            ("GChild", "GFather GMother", Dict((true, true)=>1 - m, (true, false)=>0.5, (false, true)=>0.5, (false, false)=>m)),
                            ("HFather", "GFather", Dict(true=>s, false=>1 - s)), ("HMother", "GMother", Dict(true=>s, false=>1 - s)),
                            ("HChild", "GChild", Dict(true=>s, false=>1 - s))]);
    local next_q(q, m) = q + m * (1 - 2 * q);
    for q in (0.1, 0.3, 0.5), m in (0.01, 0.05)
        @test isapprox(enumeration_ask("GChild", Dict(), handedness(q, 0.9, m))[true], next_q(q, m));
    end
    # the equilibrium q = 1/2 is the only fixed point of the map
    @test isapprox(next_q(0.5, 0.05), 0.5);
    @test all(!isapprox(next_q(q, 0.05), q) for q in (0.1, 0.3, 0.7));
    # as in the community answer
    @test [round(enumeration_ask("GChild", Dict(), handedness(q, 0.9, 0.05))[true], digits=2) for q in (0.1, 0.5, 0.8)] == [0.14, 0.5, 0.77];
end

# 14-Probabilistic-Reasoning/ex_10
@testset "ch14_ex10" begin
    local priors = Dict("Cold"=>0.1, "Flu"=>0.05, "Malaria"=>0.01);
    local inhibit = Dict("Cold"=>0.6, "Flu"=>0.2, "Malaria"=>0.1);
    local causes = ["Cold", "Flu", "Malaria"];
    local roots = [(c, "", priors[c]) for c in causes];
    local noisy_or = Dict(k => 1 - prod((on ? inhibit[c] : 1.0) for (c, on) in zip(causes, k)) for k in all_booleans(3));
    local noisy = BayesianNetwork(vcat(roots, [("Fever", "Cold Flu Malaria", noisy_or)]));
    # each cause induces the fever unless inhibited, and the fever is the deterministic or of the induced events
    local deterministic = BayesianNetwork(vcat(roots, [(string(c, "Induces"), c, Dict(true=>1 - inhibit[c], false=>0.0)) for c in causes],
                                            [("Fever", "ColdInduces FluInduces MalariaInduces", Dict(k => (any(k) ? 1.0 : 0.0) for k in all_booleans(3)))]));
    for X in causes
        local others = vcat(["Fever"], [c for c in causes if (c != X)]);
        for observed in Iterators.product(fill((true, false, missing), 3)...)
            local e = Dict(v => o for (v, o) in zip(others, observed) if (!ismissing(o)));
            if (joint_probability(noisy, e) > 0)
                @test isapprox(enumeration_ask(X, e, noisy)[true], enumeration_ask(X, e, deterministic)[true]);
            end
        end
    end
    # as in the community answer, with its priors 0.3, 0.1, 0.01: inhibitor roots I_C and deterministic
    # E_C = C and not I_C
    local answer_priors = Dict("Cold"=>0.3, "Flu"=>0.1, "Malaria"=>0.01);
    local answer_roots = [(c, "", answer_priors[c]) for c in causes];
    local compact = BayesianNetwork(vcat(answer_roots, [("Fever", "Cold Flu Malaria", noisy_or)]));
    local inhibited = BayesianNetwork(vcat(answer_roots, [(string("I", c), "", inhibit[c]) for c in causes],
                                            [(string("E", c), string(c, " I", c), Dict((true, true)=>0.0, (true, false)=>1.0, (false, true)=>0.0, (false, false)=>0.0))
                                            for c in causes],
                                            [("Fever", "ECold EFlu EMalaria", Dict(k => (any(k) ? 1.0 : 0.0) for k in all_booleans(3)))]));
    for values in all_booleans(3)
        local e = Dict(zip(causes, values));
        @test isapprox(enumeration_ask("Fever", e, inhibited)[true], enumeration_ask("Fever", e, compact)[true]);
    end
    @test isapprox(enumeration_ask("Fever", Dict("Cold"=>true, "Flu"=>true, "Malaria"=>false), inhibited)[true], 0.88);
end

# 14-Probabilistic-Reasoning/ex_11
@testset "ch14_ex11" begin
    # X1 ~ N(mu, s1^2) and X2 | X1 ~ N(a X1 + b, s2^2) make a bivariate Gaussian of covariance
    # [s1^2, a s1^2; a s1^2, a^2 s1^2 + s2^2]
    local mu, s1, a, b, s2 = 1.0, 0.5, 2.0, -1.0, 0.3;
    local x1 = ContinuousBayesianNetworkNode("X1", "", "", Dict(()=>Dict("b"=>mu, "a"=>Dict(), "sigma"=>s1)), "c");
    local x2 = ContinuousBayesianNetworkNode("X2", "", "X1", Dict(()=>Dict("b"=>b, "a"=>Dict("X1"=>a), "sigma"=>s2)), "c");
    local m = [mu, a * mu + b];
    local S = [s1^2 a * s1^2; a * s1^2 a^2 * s1^2 + s2^2];
    local bivariate(x) = exp(-0.5 * dot(x - m, S \ (x - m))) / (2 * pi * sqrt(det(S)));
    for (u, v) in ((1.0, 1.0), (0.5, 0.2), (1.4, 2.1), (0.0, -1.5))
        local density = continuous_probability(x1, u, Dict(), Dict()) * continuous_probability(x2, v, Dict("X1"=>u), Dict());
        @test isapprox(density, bivariate([u, v]));
    end
end

# 14-Probabilistic-Reasoning/ex_13
@testset "ch14_ex13" begin
    local x, y = 0.95, 0.4;
    local p_high = 0.05;
    local p_faulty_gauge = Dict("normal"=>0.01, "high"=>0.2);
    local temperatures = ["normal", "high"];
    local other(t) = (t == "normal") ? "high" : "normal";
    local bn = DiscreteBayesianNetwork([("T", "", temperatures, Dict(()=>[1 - p_high, p_high])),
                                        ("FG", "T", [true, false], Dict((t,)=>[p_faulty_gauge[t], 1 - p_faulty_gauge[t]] for t in temperatures)),
                                        ("FA", "", [true, false], Dict(()=>[0.02, 0.98])),
                                        ("G", "T FG", temperatures, Dict((t, fg) => Dict(t=>(fg ? y : x), other(t)=>(fg ? 1 - y : 1 - x))
                                                                        for t in temperatures for fg in (true, false))),
                                        ("A", "G FA", [true, false], Dict((g, fa) => ((!fa && (g == "high")) ? [1.0, 0.0] : [0.0, 1.0])
                                                                        for g in temperatures for fa in (true, false)))]);
    local e = Dict("A"=>true, "FA"=>false, "FG"=>false);
    local by_enumeration = enumeration_ask("T", e, bn)["high"];
    @test isapprox(by_enumeration, elimination_ask("T", e, bn)["high"]);
    # the alarm sounds only if the working gauge reads high
    local high = p_high * (1 - p_faulty_gauge["high"]) * x;
    local normal = (1 - p_high) * (1 - p_faulty_gauge["normal"]) * (1 - x);
    @test isapprox(by_enumeration, high / (high + normal));
    # the network of the community answer, with P(faulty gauge) 0.3 at a high temperature: the
    # posterior does not depend on y, the probability of a correct reading of a faulty gauge, as in
    # the community answer
    local answer_net(y) = BayesianNetwork([("High", "", 0.05), ("FaultyGauge", "High", Dict(true=>0.3, false=>0.01)),
                                            ("GaugeHigh", "High FaultyGauge", Dict((true, false)=>x, (true, true)=>y, (false, false)=>1 - x, (false, true)=>1 - y)),
                                            ("FaultyAlarm", "", 0.02),
                                            ("Alarm", "GaugeHigh FaultyAlarm", Dict((true, false)=>1.0, (true, true)=>0.0, (false, false)=>0.0, (false, true)=>0.0))]);
    local evidence = Dict("Alarm"=>true, "FaultyAlarm"=>false, "FaultyGauge"=>false);
    local expected = 0.05 * 0.7 * x / (0.05 * 0.7 * x + 0.95 * 0.99 * (1 - x));
    @test isapprox(enumeration_ask("High", evidence, answer_net(0.4))[true], expected);
    @test isapprox(enumeration_ask("High", evidence, answer_net(0.9))[true], expected);
end

# the telescope network (ii): N -> M1 <- F1 and N -> M2 <- F2
function telescope_m(n, focused_out::Bool, e)
    local d = Dict(m => 0.0 for m in 0:4);
    if (focused_out)
        # an out of focus telescope undercounts by 3 or more, and sees nothing if N < 3
        d[0] = 1.0;
    else
        d[n] = 1 - e;
        d[n - 1] += e / 2;
        d[n + 1] += e / 2;
    end
    return d;
end

function telescope_network(e, f)
    local tm(i) = (string("M", i), [string("N"), string("F", i)], collect(0:4),
                    Dict((n, fo) => telescope_m(n, fo, e) for n in 1:3 for fo in (true, false)));
    return DiscreteBayesianNetwork([("N", "", [1, 2, 3], Dict(()=>fill(1 / 3, 3))),
                                    ("F1", "", [true, false], Dict(()=>[f, 1 - f])), ("F2", "", [true, false], Dict(()=>[f, 1 - f])),
                                    tm(1), tm(2)]);
end

# 14-Probabilistic-Reasoning/ex_14
@testset "ch14_ex14" begin
    local e, f = 0.1, 0.01;
    for n in 1:3
        @test isapprox(sum(((1 - f) * telescope_m(n, false, e)[m] + f * telescope_m(n, true, e)[m]) for m in 0:4), 1.0);
    end
    local bn = telescope_network(e, f);
    local observations = Dict("M1"=>1, "M2"=>3);
    @test joint_probability(bn, merge(observations, Dict("N"=>1))) == 0;
    @test joint_probability(bn, merge(observations, Dict("N"=>3))) == 0;
    @test joint_probability(bn, merge(observations, Dict("N"=>2))) > 0;
    @test isapprox(enumeration_ask("N", observations, bn)[2], 1.0);
    # as in the community answer: the table of P(M1 | N), with e/2 for each direction of error
    local f5 = 0.05;
    local table = Dict(1=>[f5 + e / 2 * (1 - f5), (1 - e) * (1 - f5), e / 2 * (1 - f5), 0, 0],
                        2=>[f5, e / 2 * (1 - f5), (1 - e) * (1 - f5), e / 2 * (1 - f5), 0],
                        3=>[f5, 0, e / 2 * (1 - f5), (1 - e) * (1 - f5), e / 2 * (1 - f5)]);
    for (n, row) in table, (m, value) in zip(0:4, row)
        @test isapprox(f5 * telescope_m(n, true, e)[m] + (1 - f5) * telescope_m(n, false, e)[m], value, atol=1e-12);
    end
    # as in the community answer: the numbers of stars compatible with M1 = 1 and M2 = 3
    possible(n, m) = abs(m - n) <= 1 || ((n <= 3) ? (m == 0) : (m <= n - 3));
    @test [n for n in 0:10 if (possible(n, 1) && possible(n, 3))] == [2, 4, 6, 7, 8, 9, 10];
end

# 14-Probabilistic-Reasoning/ex_15
@testset "ch14_ex15" begin
    local bn = telescope_network(0.1, 0.01);
    local observations = Dict("M1"=>2, "M2"=>2);
    local by_enumeration = enumeration_ask("N", observations, bn);
    local by_elimination = elimination_ask("N", observations, bn);
    @test all(isapprox(by_enumeration[n], by_elimination[n]) for n in 1:3);
    @test isapprox(sum(by_enumeration[n] for n in 1:3), 1.0);
    @test argmax(n -> by_enumeration[n], 1:3) == 2;
    # as in the community answer: <(e/2)^2, (1 - e)^2, (e/2)^2> normalized, with e = 0.1
    @test isapprox(by_enumeration[2], 0.81 / (0.81 + 2 * 0.0025));
    @test [round(by_enumeration[n], digits=4) for n in 1:3] == [0.0031, 0.9939, 0.0031];
end

# the politics network: BrokeElectionLaw, Indicted, PoliticallyMotivatedProsecutor, FoundGuilty, Jailed
p_b, p_m = 0.9, 0.1;
p_i = Dict((true, true)=>0.9, (true, false)=>0.5, (false, true)=>0.5, (false, false)=>0.1);
p_g = Dict((true, true, true)=>0.9, (true, true, false)=>0.8, (false, true, true)=>0.2, (false, true, false)=>0.1,
        (true, false, true)=>0.0, (true, false, false)=>0.0, (false, false, true)=>0.0, (false, false, false)=>0.0);
p_j = Dict(true=>0.9, false=>0.0);
politics = BayesianNetwork([("B", "", p_b), ("M", "", p_m), ("I", "B M", p_i), ("G", "B I M", p_g), ("J", "G", p_j)]);

function check_politics(b, i, m, g, j)
    local event = Dict("B"=>b, "I"=>i, "M"=>m, "G"=>g, "J"=>j);
    local value(p, v) = v ? p : 1 - p;
    local product = value(p_b, b) * value(p_m, m) * value(p_i[(b, m)], i) * value(p_g[(b, i, m)], g) * value(p_j[g], j);
    @test isapprox(joint_probability(politics, event), product);
    local e = Dict("B"=>true, "I"=>true, "M"=>true);
    local jailed = enumeration_ask("J", e, politics)[true];
    @test isapprox(jailed, elimination_ask("J", e, politics)[true]);
    @test isapprox(jailed, p_g[(true, true, true)] * p_j[true]);
    return joint_probability(politics, event);
end

# 14-Probabilistic-Reasoning/ex_16
@testset "ch14_ex16" begin
    @test isapprox(check_politics(true, true, false, true, true), 0.9 * 0.9 * 0.5 * 0.8 * 0.9);
    # as in the community answer
    @test isapprox(joint_probability(politics, Dict("B"=>true, "I"=>true, "M"=>false, "G"=>true, "J"=>true)), 0.2916);
    @test isapprox(enumeration_ask("J", Dict("B"=>true, "I"=>true, "M"=>true), politics)[true], 0.81);
end

# 14-Probabilistic-Reasoning/ex_17
@testset "ch14_ex17" begin
    # nobody is jailed without being found guilty
    @test check_politics(true, true, true, false, true) == 0;
    # as in the community answer: 0 and 0.81, and G independent of B and M given ~I
    @test isapprox(enumeration_ask("J", Dict("B"=>true, "I"=>true, "M"=>true), politics)[true], 0.81);
    @test all(enumeration_ask("G", Dict("B"=>b, "I"=>false, "M"=>m), politics)[true] == 0 for b in (true, false) for m in (true, false));
end

# a network that counts the lookups in the conditional probability tables made by the inference
# algorithms: its nodes count the calls of probability() and pass them on
struct CountingNetwork <: AbstractBayesianNetwork
    bn::BayesianNetwork
    variables::AbstractVector
    lookups::Base.RefValue{Int}
    CountingNetwork(bn::BayesianNetwork) = new(bn, bn.variables, Ref(0));
end

struct CountingNode
    node::BayesianNetworkNode
    lookups::Base.RefValue{Int}
end

Base.getproperty(n::CountingNode, s::Symbol) = (s in (:node, :lookups)) ? getfield(n, s) : getproperty(getfield(n, :node), s);

aima.probability(n::CountingNode, value::Bool, event::Dict) = (n.lookups[] += 1; probability(n.node, value, event));

aima.variable_node(c::CountingNetwork, v::String) = CountingNode(variable_node(c.bn, v), c.lookups);

aima.variable_values(c::CountingNetwork, v::String) = variable_values(c.bn, v);

# 14-Probabilistic-Reasoning/ex_18
@testset "ch14_ex18" begin
    local e = Dict("JohnCalls"=>true, "MaryCalls"=>true);
    @test isapprox(elimination_ask("Burglary", e, aima.burglary_network)[true], enumeration_ask("Burglary", e, aima.burglary_network)[true]);
    @test isapprox(elimination_ask("Burglary", e, aima.burglary_network)[true], 0.2842, atol=1e-4);
    @test round(elimination_ask("Burglary", e, aima.burglary_network)[true], digits=3) == 0.284;    # as in the community answer
    # on the chain X1 -> ... -> Xn, P(X1 | Xn = true) costs exponentially many lookups by enumeration
    # and linearly many by elimination
    local chain(n) = BayesianNetwork(vcat([("X1", "", 0.5)], [(string("X", i), string("X", i - 1), Dict(true=>0.7, false=>0.2)) for i in 2:n]));
    local enumeration_lookups, elimination_lookups = Int[], Int[];
    for n in 4:10
        local c = CountingNetwork(chain(n));
        local q = enumeration_ask("X1", Dict(string("X", n)=>true), c);
        push!(enumeration_lookups, c.lookups[]);
        c.lookups[] = 0;
        @test isapprox(elimination_ask("X1", Dict(string("X", n)=>true), c)[true], q[true]);
        push!(elimination_lookups, c.lookups[]);
    end
    @test all(enumeration_lookups[k + 1] >= 1.9 * enumeration_lookups[k] for k in 1:(length(enumeration_lookups) - 1));
    @test length(Set(diff(elimination_lookups))) == 1;
    # as in the community answer: the lookups on the burglary network, and on the chains of 4 to 9 nodes
    local counted = CountingNetwork(aima.burglary_network);
    enumeration_ask("Burglary", e, counted);
    local by_enumeration = counted.lookups[];
    counted.lookups[] = 0;
    elimination_ask("Burglary", e, counted);
    @test (by_enumeration, counted.lookups[]) == (30, 16);
    @test enumeration_lookups[1:6] == [3 * 2^(n - 1) - 2 for n in 4:9] == [22, 46, 94, 190, 382, 766];
    @test elimination_lookups[1:6] == [4 * n - 4 for n in 4:9];
end

# 14-Probabilistic-Reasoning/ex_19
@testset "ch14_ex19" begin
    # a 3-SAT problem as a network: one root of prior 1/2 per symbol, a deterministic or per clause
    # and a deterministic and of the clauses
    local symbols = ["A", "B", "C", "D"];
    for clauses in ([[("A", true), ("B", false), ("C", true)], [("B", true), ("C", false), ("D", true)], [("A", false), ("C", true), ("D", false)]],
                    [[("A", a), ("B", b), ("C", c)] for (a, b, c) in all_booleans(3)])
        local specs = Any[(s, "", 0.5) for s in symbols];
        for (k, clause) in enumerate(clauses)
            push!(specs, (string("Clause", k), join(first.(clause), " "),
                            Dict(v => (any(x == sign for (x, (_, sign)) in zip(v, clause)) ? 1.0 : 0.0) for v in all_booleans(3))));
        end
        push!(specs, ("Sat", join((string("Clause", k) for k in 1:length(clauses)), " "),
                        Dict(v => (all(v) ? 1.0 : 0.0) for v in all_booleans(length(clauses)))));
        local bn = BayesianNetwork(specs);
        local p_sat = joint_probability(bn, Dict("Sat"=>true));
        local models = count(all(any(Dict(zip(symbols, v))[s] == sign for (s, sign) in clause) for clause in clauses)
                            for v in all_booleans(length(symbols)));
        @test isapprox(2^length(symbols) * p_sat, models);
        local sentence = join(("(" * join(((sign ? s : "~" * s) for (s, sign) in clause), " | ") * ")" for clause in clauses), " & ");
        @test (p_sat > 0) == (dpll_satisfiable(expr(sentence)) !== false);
    end
    # as in the community answer: (X1 | X2 | ~X3) & (~X1 | X2 | X3) has 12 models over X0, ..., X3
    local clauses = [[("X1", true), ("X2", true), ("X3", false)], [("X1", false), ("X2", true), ("X3", true)]];
    local specs = Any[(s, "", 0.5) for s in ["X0", "X1", "X2", "X3"]];
    for (k, clause) in enumerate(clauses)
        push!(specs, (string("Clause", k), join(first.(clause), " "),
                        Dict(v => (any(x == sign for (x, (_, sign)) in zip(v, clause)) ? 1.0 : 0.0) for v in all_booleans(3))));
    end
    push!(specs, ("All", "Clause1 Clause2", Dict(v => (all(v) ? 1.0 : 0.0) for v in all_booleans(2))));
    @test isapprox(joint_probability(BayesianNetwork(specs), Dict("All"=>true)), 12 / 16);
end

# 14-Probabilistic-Reasoning/ex_20
@testset "ch14_ex20" begin
    local outcomes = ["a", "b", "c", "d"];
    local p = [0.1, 0.2, 0.3, 0.4];
    # the alias method (Walker, Vose): one table lookup and one comparison per sample
    local k = length(p);
    local scaled = p .* k;
    local prob, alias = zeros(k), collect(1:k);
    local small, large = [i for i in 1:k if (scaled[i] < 1)], [i for i in 1:k if (scaled[i] >= 1)];
    while (!isempty(small) && !isempty(large))
        local s, l = pop!(small), pop!(large);
        prob[s], alias[s] = scaled[s], l;
        scaled[l] = scaled[l] + scaled[s] - 1;
        push!((scaled[l] < 1) ? small : large, l);
    end
    for i in vcat(small, large)
        prob[i] = 1.0;
    end
    local rng = MersenneTwister(20);
    local alias_sample() = (i = rand(rng, 1:k); (rand(rng) < prob[i]) ? outcomes[i] : outcomes[alias[i]]);
    local cdf_sample = weighted_sampler(outcomes, p, rng=rng);
    local N = 40000;
    for sampler in (alias_sample, cdf_sample)
        local draws = [sampler() for _ in 1:N];
        @test all(abs(count(isequal(o), draws) / N - q) < 0.01 for (o, q) in zip(outcomes, p));
    end
    # the table of the community answer, for the probabilities 0.1, 0.4, 0.2, 0.3 (with the
    # indices from 1)
    function alias_table(p)
        local k = length(p);
        local scaled = p .* k;
        local prob, alias = ones(k), collect(1:k);
        local small, large = [i for i in 1:k if (scaled[i] < 1)], [i for i in 1:k if (scaled[i] >= 1)];
        while (!isempty(small) && !isempty(large))
            local s, l = pop!(small), pop!(large);
            prob[s], alias[s] = scaled[s], l;
            scaled[l] = scaled[l] - (1 - scaled[s]);
            push!((scaled[l] < 1) ? small : large, l);
        end
        return prob, alias;
    end
    local answer_prob, answer_alias = alias_table([0.1, 0.4, 0.2, 0.3]);
    @test all(isapprox.(answer_prob, [0.4, 1.0, 0.8, 0.4])) && answer_alias == [4, 2, 4, 2];    # as in the community answer
end

# 14-Probabilistic-Reasoning/ex_21
@testset "ch14_ex21" begin
    local bn = aima.sprinkler_network;
    local e = Dict("Sprinkler"=>true, "WetGrass"=>true);
    local states = [(c, r) for c in (true, false) for r in (true, false)];
    # Gibbs sampling picks Cloudy or Rain with probability 1/2 and samples it given its Markov blanket
    local Q = zeros(4, 4);
    for (i, (c, r)) in enumerate(states), (j, (c2, r2)) in enumerate(states)
        if (r2 == r)
            Q[i, j] += 0.5 * enumeration_ask("Cloudy", merge(e, Dict("Rain"=>r)), bn)[c2];
        end
        if (c2 == c)
            Q[i, j] += 0.5 * enumeration_ask("Rain", merge(e, Dict("Cloudy"=>c)), bn)[r2];
        end
    end
    @test all(isapprox(sum(Q[i, :]), 1.0) for i in 1:4);
    local stationary = vec(fill(0.25, 1, 4) * Q^200);
    @test isapprox(vec(transpose(stationary) * Q), stationary);
    local p_rain = sum(stationary[i] for (i, (c, r)) in enumerate(states) if (r));
    @test isapprox(p_rain, enumeration_ask("Rain", e, bn)[true]);
    # the stationary distribution is the posterior of Cloudy and Rain
    local p_cloudy_rain = joint_probability(bn, merge(e, Dict("Cloudy"=>true, "Rain"=>true))) / joint_probability(bn, e);
    @test isapprox(stationary[1], p_cloudy_rain);
    @test abs(gibbs_ask("Rain", e, bn, 5000, rng=MersenneTwister(21))[true] - p_rain) < 0.05;
    # as in the community answer
    @test isapprox(Q, [0.6296 0.0926 0.2778 0; 0.4074 0.1164 0 0.4762; 0.2222 0 0.3856 0.3922; 0 0.0238 0.1078 0.8683], atol=1e-4);
    @test isapprox(stationary, [0.1424, 0.0324, 0.1780, 0.6472], atol=1e-4);
    @test round(p_rain, digits=4) == 0.3204;
end

# 14-Probabilistic-Reasoning/ex_24
@testset "ch14_ex24" begin
    local qualities = collect(0:3);
    local outcomes = ["win", "draw", "lose"];
    # the first team wins more often the better it is than the second, a draw has probability 0.2
    local match(d) = [0.8 * (d + 4) / 8, 0.2, 0.8 - 0.8 * (d + 4) / 8];
    local team(t) = (t, "", qualities, Dict(()=>fill(0.25, 4)));
    local game(t1, t2) = (string(t1, t2), [t1, t2], outcomes, Dict((q1, q2) => match(q1 - q2) for q1 in qualities for q2 in qualities));
    local bn = DiscreteBayesianNetwork([team("A"), team("B"), team("C"), game("A", "B"), game("A", "C"), game("B", "C")]);
    local e = Dict("AB"=>"win", "AC"=>"draw");
    local exact = enumeration_ask("BC", e, bn);
    @test isapprox(sum(exact[o] for o in outcomes), 1.0);
    @test all(isapprox(exact[o], elimination_ask("BC", e, bn)[o]) for o in outcomes);
    # A beat B and drew with C, so C is likely better than B
    @test exact["lose"] > exact["win"];
    local estimate = gibbs_ask("BC", e, bn, 20000, rng=MersenneTwister(24));
    @test all(abs(estimate[o] - exact[o]) < 0.03 for o in outcomes);
    # as in the community answer: its table of P(win | d), with P(loss | d) = P(win | -d)
    local win = Dict(-3=>0.05, -2=>0.1, -1=>0.2, 0=>0.35, 1=>0.5, 2=>0.7, 3=>0.85);
    local answer_game(t1, t2) = (string(t1, t2), [t1, t2], outcomes,
                                Dict((a, b) => [win[a - b], 1 - win[a - b] - win[b - a], win[b - a]] for a in qualities for b in qualities));
    local answer_net = DiscreteBayesianNetwork([team("A"), team("B"), team("C"), answer_game("A", "B"), answer_game("A", "C"), answer_game("B", "C")]);
    local answer_exact = enumeration_ask("BC", e, answer_net);
    @test [round(answer_exact[o], digits=3) for o in outcomes] == [0.290, 0.251, 0.460];
    @test [round(sum(q * enumeration_ask(t, e, answer_net)[q] for q in qualities), digits=2) for t in ("A", "B", "C")] == [1.94, 1.02, 1.61];
end

# 14-Probabilistic-Reasoning/ex_9
@testset "ch14_ex9" begin
    local starts = Dict((i, g, sm) => 0.0 for i in (true, false) for g in (true, false) for sm in (true, false));
    starts[(true, true, true)], starts[(true, true, false)] = 0.99, 0.10;
    local net = BayesianNetwork([("IcyWeather", "", 0.05), ("Gas", "", 0.95),
                                ("Battery", "IcyWeather", Dict(true=>0.80, false=>0.95)),
                                ("StarterMotor", "IcyWeather", Dict(true=>0.90, false=>0.98)),
                                ("Radio", "Battery", Dict(true=>0.95, false=>0.0)), ("Ignition", "Battery", Dict(true=>0.97, false=>0.0)),
                                ("Starts", "Ignition Gas StarterMotor", starts), ("Moves", "Starts", Dict(true=>0.90, false=>0.0))]);
    @test length(net.variables) == 8 && 2^8 - 1 == 255;    # as in the community answer
    @test sum(2^length(variable_node(net, v).parents) for v in net.variables) == 20;    # as in the community answer
    # Starts is a noisy-AND with r = 0.99, q_Ignition = q_Gas = 0 and q_StarterMotor = 0.1 / 0.99
    local r, q = 0.99, Dict("Ignition"=>0.0, "Gas"=>0.0, "StarterMotor"=>0.1 / 0.99);
    local node = variable_node(net, "Starts");
    for values in all_booleans(3)
        local noisy_and = r * prod((q[p] for (p, v) in zip(node.parents, values) if !v), init=1.0);
        @test isapprox(probability(node, true, Dict(zip(node.parents, values))), noisy_and, atol=1e-12);
    end
end
