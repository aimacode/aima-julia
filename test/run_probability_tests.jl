using Test;
using Random;

using aima;

#The following probability tests are from the aima-python doctests

cpt = variable_node(aima.burglary_network, "Alarm");
event = Dict([Pair("Burglary", true), Pair("Earthquake", true)]);

@test probability(cpt, true, event) == 0.95;

event["Burglary"] = false;

@test probability(cpt, false, event) == 0.71;

s = Dict([Pair("A", true),
        Pair("B", false),
        Pair("C", true),
        Pair("D", false)]);

@test consistent_with(s, Dict());

@test consistent_with(s, s);

@test !consistent_with(s, Dict(Pair("A", false)));

@test !consistent_with(s, Dict(Pair("D", true)));

p = ProbabilityDistribution(variable_name="Flip");
p["H"], p["T"] = 0.25, 0.75;

@test p["H"] == 0.25;

p = ProbabilityDistribution(variable_name="X", frequencies=Dict([Pair("lo", 125),
                                                                Pair("med", 375),
                                                                Pair("hi", 500)]));

@test ((p["lo"], p["med"], p["hi"]) == (0.125, 0.375, 0.5));

p = JointProbabilityDistribution(["X", "Y"]);
p[(1,1)] = 0.25;

@test p[(1,1)] == 0.25;

p[Dict([Pair("X", 0), Pair("Y", 1)])] = 0.5;

@test p[Dict([Pair("X", 0), Pair("Y", 1)])] == 0.5;

@test (event_values(Dict([Pair("A", 10), Pair("B", 9), Pair("C", 8)]), ["C", "A"]) == (8, 10));

@test (event_values((1, 2), ["C", "A"]) == (1, 2));

p = JointProbabilityDistribution(["X", "Y"]);
p[(0, 0)], p[(0, 1)], p[(1, 1)], p[(2, 1)] = 0.25, 0.5, 0.125, 0.125;

@test enumerate_joint(["Y"], Dict([Pair("X", 0)]), p) == 0.75;

@test enumerate_joint(["X"], Dict([Pair("Y", 2)]), p) == 0;

@test enumerate_joint(["X"], Dict([Pair("Y", 1)]), p) == 0.75;

@test show_approximation(enumerate_joint_ask("X", Dict([Pair("Y", 1)]), p)) == "0: 0.6667, 1: 0.1667, 2: 0.1667";

bn = BayesianNetworkNode("X", "Burglary", Dict([Pair(true, 0.2), Pair(false, 0.625)]));

@test probability(bn, false, Dict([Pair("Burglary", false), Pair("Earthquake", true)])) == 0.375;

@test probability(BayesianNetworkNode("W", "", 0.75), false, Dict([Pair("Random", true)])) == 0.25;

X = BayesianNetworkNode("X", "Burglary", Dict([Pair(true, 0.2), Pair(false, 0.625)]));

@test (sample(X, Dict([Pair("Burglary", false), Pair("Earthquake", true)]), MersenneTwister(1)) in (true, false));

Z = BayesianNetworkNode("Z", "P Q", Dict([Pair((true, true), 0.2),
                                            Pair((true, false), 0.3),
                                            Pair((false, true), 0.5),
                                            Pair((false, false), 0.7)]));

@test (sample(Z, Dict([Pair("P", true), Pair("Q", false)]), MersenneTwister(2)) in (true, false));

@test show_approximation(enumeration_ask("Burglary",
                                        Dict([Pair("JohnCalls", true), Pair("MaryCalls", true)]),
                                        aima.burglary_network)) == "false: 0.7158, true: 0.2842";

@test show_approximation(elimination_ask("Burglary",
                                        Dict([Pair("JohnCalls", true), Pair("MaryCalls", true)]),
                                        aima.burglary_network)) == "false: 0.7158, true: 0.2842";

# RandomDevice() does not allow seeding.

mt_rng = MersenneTwister(21);

p = rejection_sampling("Earthquake", Dict(), aima.burglary_network, 1000, mt_rng);

# Sampled estimates: the exact values depend on the random number generator of the Julia version,
# so they are checked against the exact answer (P(Earthquake) = 0.002) within a sampling margin
@test (abs(p[true] - 0.002) < 0.005 && p[true] + p[false] ≈ 1);

mt_rng = Random.seed!(mt_rng, 71);

p = likelihood_weighting("Earthquake", Dict(), aima.burglary_network, 1000, mt_rng);

@test (abs(p[true] - 0.002) < 0.005 && p[true] + p[false] ≈ 1);

mt_rng = Random.seed!(mt_rng, 1017);

# P(Burglary | JohnCalls, MaryCalls) = 0.284 exactly (section 13.3); the evidence is rare, so the weights
# are tiny and few samples count: many samples and a wide margin
let p_burglary = likelihood_weighting("Burglary",
                            Dict([Pair("JohnCalls", true), Pair("MaryCalls", true)]),
                            aima.burglary_network,
                            200000,
                            mt_rng)
    @test (abs(p_burglary[true] - 0.284) < 0.06);
end

umbrella_prior = [0.5, 0.5];
umbrella_transition = [[0.7, 0.3], [0.3, 0.7]];
umbrella_sensor =  [[0.9, 0.2], [0.1, 0.8]];
umbrella_hmm = HiddenMarkovModel(umbrella_transition, umbrella_sensor);
umbrella_evidence = [true, true, false, true, true];    # Umbrella observation sequence (Fig. 15.5b)

@test all(isapprox.(forward_backward(umbrella_hmm, umbrella_evidence, umbrella_prior),
        [[0.867339, 0.132661], [0.820419, 0.179581], [0.307484, 0.692516], [0.820419, 0.179581], [0.867339, 0.132661]], atol=1e-6));

umbrella_evidence = [true, false, true, false, true];

@test all(isapprox.(forward_backward(umbrella_hmm, umbrella_evidence, umbrella_prior),
        [[0.717684, 0.282316], [0.2324, 0.7676], [0.607195, 0.392805], [0.2324, 0.7676], [0.717684, 0.282316]], atol=1e-6));

umbrella_prior = [0.5, 0.5];
umbrella_transition = [[0.7, 0.3], [0.3, 0.7]];
umbrella_sensor =  [[0.9, 0.2], [0.1, 0.8]];
umbrella_hmm = HiddenMarkovModel(umbrella_transition, umbrella_sensor);
umbrella_evidence = [true, false, true, false, true];
e_t = false;
t = 4;
d = 2;

@test all(isapprox.(fixed_lag_smoothing(e_t, umbrella_hmm, d, umbrella_evidence; t=t), [0.111111, 0.888889], atol=1e-6));

d = 5;

@test (fixed_lag_smoothing(e_t, umbrella_hmm, d, umbrella_evidence; t=t) == nothing);

umbrella_evidence = [true, true, false, true, true];
e_t = true;
d = 1;

@test all(isapprox.(fixed_lag_smoothing(e_t, umbrella_hmm, d, umbrella_evidence; t=t), [0.993865, 0.00613497], atol=1e-6));

N = 10;
umbrella_evidence = true;
umbrella_transition = [[0.7, 0.3], [0.3, 0.7]];
umbrella_sensor = [[0.9, 0.2], [0.1, 0.8]];
umbrella_hmm = HiddenMarkovModel(umbrella_transition, umbrella_sensor);
s = particle_filtering(umbrella_evidence, N, umbrella_hmm, rng=MersenneTwister(10));

@test length(s) == N;

@test all(state in ("A", "B") for state in s);

# Probability Distribution Example (p.493)
p = ProbabilityDistribution(variable_name="Weather");
p["sunny"] = 0.6;
p["rain"] = 0.1;
p["cloudy"] = 0.29;
p["snow"] = 0.01;

@test p["rain"] == 0.1;

# Joint Probability Distribution Example (Fig. 13.3)
p = JointProbabilityDistribution(["Toothache", "Cavity", "Catch"]);
p[(true, true, true)] = 0.108;
p[(true, true, false)] = 0.012;
p[(false, true, true)] = 0.072;
p[(false, true, false)] = 0.008;
p[(true, false, true)] = 0.016;
p[(true, false, false)] = 0.064;
p[(false, false, true)] = 0.144;
p[(false, false, false)] = 0.576;

@test p[(true, true, true)] == 0.108;

# P(Cavity | Toothache) example from page 500
probability_cavity = enumerate_joint_ask("Cavity", Dict([Pair("Toothache", true)]), p);

@test show_approximation(probability_cavity) == "false: 0.4, true: 0.6";

@test (0.6 - 0.001 < probability_cavity[true] < 0.6 + 0.001);

@test (0.4 - 0.001 < probability_cavity[false] < 0.4 + 0.001);

# Seed the RNG for Monte Carlo localization Base.Tests
mt_rng = MersenneTwister(sum(Vector{UInt8}("aima-julia")));

m = MonteCarloLocalizationMap([0 0 0 0 0 0 0 0 0 0 1 1 1 0 0 1 0;
                                0 0 0 0 0 0 0 0 0 0 1 1 1 0 1 1 0;
                                1 1 1 1 1 1 1 1 0 0 1 1 1 0 1 1 0;
                                0 0 0 0 0 0 0 0 0 0 1 1 1 0 1 1 0;
                                0 1 1 1 1 1 1 1 1 1 1 1 1 0 1 1 0;
                                0 0 0 0 0 0 0 0 0 0 1 1 1 0 1 1 0;
                                0 0 0 0 0 0 0 0 0 0 1 1 1 0 1 1 0;
                                0 0 1 1 1 1 1 0 0 0 1 1 1 0 1 1 0;
                                0 0 1 1 1 1 1 0 0 0 0 0 0 0 0 1 0;
                                0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 0;
                                0 0 1 1 1 1 1 0 0 0 1 1 1 0 0 1 0],
                                rng=mt_rng);

"""
    P_motion_sample(kinematic_state::Tuple, v::Tuple, w::Int64)

Return a sample from the possible kinematic states (using a single element
probability distribution).
"""
function P_motion_sample(kinematic_state::Tuple, v::Tuple, w::Int64)
    local position::Tuple = kinematic_state[1:2];
    local orientation::Int64 = kinematic_state[3];

    # Rotate the robot.
    orientation = (orientation + w) % 4;

    for i in 1:orientation
        v = (v[2], -v[1]);
    end

    position = (position[1] + v[1], position[2] + v[2]);

    return (position..., orientation);
end

"""
    P_sensor(x::Int64, y::Int64)

Return the conditional probability for the range sensor noise reading.
"""
function P_sensor(x::Int64, y::Int64)
    if (x == y)
        return 0.8;
    elseif (abs(x - y) <= 2)
        return 0.05;
    else
        return 0.0;
    end
end

a = Dict([Pair("v", (0, 0)), Pair("w", 0.0)]);
z = (2, 4, 1, 6);
S = monte_carlo_localization(a, z, 1000, P_motion_sample, P_sensor, m, rng=mt_rng);
grid_1 = fill(0, 11, 17);

for (x, y, v) in S
    if ((0 < x <= 11) && (0 < y <= 17))
        grid_1[x, y] = grid_1[x, y] + 1;
    end
end

println("GRID 1:");
for x in 1:size(grid_1)[1]
    for y in 1:size(grid_1)[2]
        print(grid_1[x, y], " ");
    end
    println();
end
println();

a = Dict([Pair("v", (0, 1)), Pair("w", 0.0)]);
z = (2, 3, 5, 7);
S = monte_carlo_localization(a, z, 1000, P_motion_sample, P_sensor, m, S, rng=mt_rng);
grid_2 = fill(0, 11, 17);

for (x, y, v) in S
    if ((0 < x <= 11) && (0 < y <= 17))
        grid_2[x, y] = grid_2[x, y] + 1;
    end
end

println("GRID 2:");
for x in 1:size(grid_2)[1]
    for y in 1:size(grid_2)[2]
        print(grid_2[x, y], " ");
    end
    println();
end
println();

@test (grid_2[7, 8] > 700);


# [Figure 16.9] an information-gathering agent on the burglary network: calling the police costs
# 10 for nothing if there is no burglary, ignoring a burglary costs 1000
function burglary_utility(action::String, event::Dict)
    if (action == "CallPolice")
        return event["Burglary"] ? 0.0 : -10.0;
    else
        return event["Burglary"] ? -1000.0 : 0.0;
    end
end

let make_agent = (cost -> InformationGatheringAgentProgram(aima.burglary_network, ["CallPolice", "Ignore"], burglary_utility,
                                                            ["Burglary"], ["JohnCalls", "MaryCalls"], (v -> cost)))
    local agent = make_agent(0.01);
    # with no evidence, ignoring is best: EU(Ignore) = -1000 * 0.001 = -1
    @test first(best_action(agent, Dict())) == "Ignore";
    @test isapprox(last(best_action(agent, Dict())), -1.0, atol=1e-9);
    # information is never worth less than nothing, and perfect information about the burglary
    # is worth at least as much as either call: VPI(Burglary) = 1
    @test all(vpi(agent, v) >= -1e-12 for v in ["JohnCalls", "MaryCalls"]);
    @test isapprox(vpi(agent, "Burglary"), 1.0, atol=1e-9);
    @test vpi(agent, "Burglary") >= max(vpi(agent, "JohnCalls"), vpi(agent, "MaryCalls"));
    # the cheap observation with the highest VPI is requested
    local best_call = argmax(v -> vpi(agent, v), ["JohnCalls", "MaryCalls"]);
    @test execute(agent, Dict()) == ("Request", best_call);
    # once both calls are heard, there is nothing left to ask and calling the police is best
    @test execute(agent, Dict("JohnCalls"=>true, "MaryCalls"=>true)) == "CallPolice";
    # an observation that costs more than it is worth is not requested
    @test execute(make_agent(1000.0), Dict()) == "Ignore";
end

# The following tests are ported from the aima-python tests of probability.py

let P = JointProbabilityDistribution(["X", "Y"])
    P[(0, 0)], P[(0, 1)], P[(1, 1)], P[(1, 0)] = 0.25, 0.25, 0.25, 0.25;
    @test show_approximation(enumerate_joint_ask("X", Dict("Y"=>1), P)) == "0: 0.5, 1: 0.5";
    @test is_independent(["X", "Y"], P);
    @test length(gen_possible_events(["X", "Y"], P)) == 4;
    P[(0, 0)], P[(0, 1)], P[(1, 1)], P[(1, 0)] = 0.25, 0.5, 0.125, 0.125;
    @test !is_independent(["X", "Y"], P);
end

# rational probabilities stay exact, so that independence can be tested with no tolerance
let P = JointProbabilityDistribution(["X", "Y"])
    P[(0, 0)], P[(0, 1)], P[(1, 0)], P[(1, 1)] = 3 // 5, 1 // 5, 3 // 20, 1 // 20;
    @test enumerate_joint_ask("X", Dict("Y"=>0), P)[0] == 4 // 5;
    @test is_independent(["X", "Y"], P, epsilon=0.0);
    P[(1, 0)], P[(1, 1)] = 4 // 25, 1 // 25;
    @test !is_independent(["X", "Y"], P, epsilon=0.0);
end

@test gaussian_probability(Dict("sigma"=>0.5, "b"=>1, "a"=>Dict("h"=>0.5)), Dict("h"=>0.6), 1) ≈ 0.6664492057835993;
@test gaussian_probability(Dict("sigma"=>0.5, "b"=>1, "a"=>Dict("h1"=>0.5, "h2"=>1.5)), Dict("h1"=>0.6, "h2"=>0.3), 1) ≈ 0.2590351913317835;
@test logistic_probability(Dict("mu"=>0.5, "sigma"=>0.1), Dict("h"=>0.6), true) ≈ 0.16857376940725355;
@test logistic_probability(Dict("mu"=>0.5, "sigma"=>0.1), Dict("h"=>0.6), false) ≈ 0.8314262305927465;

let node = ContinuousBayesianNetworkNode("Cost", "Subsidy", "Harvest",
                                        Dict(true=>Dict("sigma"=>0.5, "b"=>1, "a"=>Dict("Harvest"=>0.5)),
                                            false=>Dict("sigma"=>0.6, "b"=>1, "a"=>Dict("Harvest"=>0.1))), "c")
    @test continuous_probability(node, 1, Dict("Harvest"=>0.6), Dict("Subsidy"=>true)) ≈ 0.6664492057835993;
    @test node.parents == ["Subsidy", "Harvest"];
end

# [Equation 14.11] the Viterbi algorithm on the umbrella world
let umbrella_hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    local ml_path, ml_probabilities = viterbi(umbrella_hmm, [true, true, false, true, true]);
    @test ml_path == [true, true, false, true, true];
    @test round.(ml_probabilities, digits=4) == [0.8182, 0.5155, 0.1237, 0.0334, 0.0210];
    ml_path, ml_probabilities = viterbi(umbrella_hmm, [true, false, true, false, true]);
    @test ml_path == [true, false, false, false, true];
    @test round.(ml_probabilities, digits=4) == [0.8182, 0.1964, 0.0275, 0.0154, 0.0042];
end

# [Section 20.3.3] the Baum-Welch algorithm never decreases the log likelihood of the observations
let umbrella_hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]]),
    observations = [true, true, false, true, true, false, false, false, true, false, true, true]
    local log_likelihood = function(hmm, obs)
        local A = permutedims(reduce(hcat, hmm.transition_model));
        local B = [e ? hmm.sensor_model[1] : hmm.sensor_model[2] for e in obs];
        local alpha = hmm.prior .* B[1];
        local ll = log(sum(alpha));
        alpha = alpha ./ sum(alpha);
        for t in 2:length(obs)
            alpha = B[t] .* vec(permutedims(alpha) * A);
            ll = ll + log(sum(alpha));
            alpha = alpha ./ sum(alpha);
        end
        return ll;
    end
    local lls = [log_likelihood(baum_welch(umbrella_hmm, observations, iterations=k), observations) for k in (1, 2, 5, 10, 20)];
    @test all(lls[i + 1] >= lls[i] - 1e-9 for i in 1:(length(lls) - 1));
    @test last(lls) >= log_likelihood(umbrella_hmm, observations) - 1e-9;
    local learned = baum_welch(umbrella_hmm, observations, iterations=20);
    @test all(isapprox(sum(row), 1.0) for row in learned.transition_model);
    @test isapprox(sum(learned.prior), 1.0);
    @test all(isapprox.(learned.sensor_model[1] .+ learned.sensor_model[2], 1.0));
end

# [Section 14.4] the 1-D random walk: prior N(0, 1), transition variance 2, sensor variance 1, z = 2.5
let kf = KalmanFilter([1], [1], [2], [1])
    local (mean, cov), = kalman_filter(kf, [0], [1;;], [2.5]);
    @test isapprox(mean[1], 1.875) && isapprox(cov[1, 1], 0.75);
    # the constant-velocity model: from increasing positions the filter infers a positive velocity
    kf = KalmanFilter([1 1; 0 1], [1 0], [0.01 0; 0 0.01], [1;;]);
    local estimates = kalman_filter(kf, [0, 0], [1 0; 0 1], [1, 2, 3, 4, 5]);
    @test length(estimates) == 5 && last(estimates)[1][2] > 0 && size(last(estimates)[2]) == (2, 2);
    # with unit variances the filtered variance converges to (sqrt(5) - 1) / 2
    kf = KalmanFilter([1], [1], [1], [1]);
    @test isapprox(last(kalman_filter(kf, [0], [1;;], zeros(60)))[2][1, 1], (sqrt(5) - 1) / 2, atol=1e-6);
end

# [Section 14.5] the umbrella world as a dynamic Bayesian network
let umbrella_dbn = DynamicBayesianNetwork([("Rain", "", 0.5)],
                                        [("Rain", "Rain_prev", Dict(true=>0.7, false=>0.3))],
                                        [("Umbrella", "Rain", Dict(true=>0.9, false=>0.2))]),
    umbrella_hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    @test unroll(umbrella_dbn, 2).variables == ["Rain_0", "Rain_1", "Umbrella_1", "Rain_2", "Umbrella_2"];
    @test isapprox(filter(umbrella_dbn, [Dict("Umbrella"=>true)], "Rain")[true], 0.8182, atol=1e-4);
    @test isapprox(filter(umbrella_dbn, [Dict("Umbrella"=>true), Dict("Umbrella"=>true)], "Rain")[true], 0.8834, atol=1e-4);
    local fv = umbrella_hmm.prior;
    for e in [true, true, false, true, true]
        fv = aima.forward(umbrella_hmm, fv, e);
    end
    local belief = filter(umbrella_dbn, [Dict("Umbrella"=>e) for e in [true, true, false, true, true]], "Rain", infer=enumeration_ask);
    @test isapprox(belief[true], fv[1]) && isapprox(belief[true], 0.8673, atol=1e-4);
end

# a multi-valued network: both exact inference algorithms give P(Rain | Traffic = high)
let net = DiscreteBayesianNetwork([("Rain", "", ["none", "light", "heavy"], Dict(()=>[0.6, 0.3, 0.1])),
                                    ("Traffic", "Rain", ["low", "high"], Dict(("none",)=>[0.9, 0.1], ("light",)=>[0.6, 0.4],
                                                                            ("heavy",)=>[0.2, 0.8]))])
    for ask in (enumeration_ask, elimination_ask)
        local q = ask("Rain", Dict("Traffic"=>"high"), net);
        @test isapprox(q["none"], 0.06 / 0.26) && isapprox(q["light"], 0.12 / 0.26) && isapprox(q["heavy"], 0.08 / 0.26);
    end
end

let net = read_bif("""
    network n { }
    variable A { type discrete [ 2 ] { yes, no }; }
    variable B { type discrete [ 3 ] { lo, mid, hi }; }
    probability ( A ) { table 0.3, 0.7; }
    probability ( B | A ) {
      (yes) 0.2, 0.3, 0.5;
      (no)  0.1, 0.1, 0.8;
    }
    """)
    @test Set(net.variables) == Set(["A", "B"]);
    @test variable_values(net, "B") == ["lo", "mid", "hi"];
    @test variable_node(net, "B").parents == ["A"];
    @test probability(variable_node(net, "A"), "yes", Dict()) == 0.3;
    @test probability(variable_node(net, "B"), "hi", Dict("A"=>"no")) == 0.8;
end

let net = insurance("./aima-data/insurance.bif")
    @test length(net.variables) == 27;
    @test variable_values(net, "Age") == ["Adolescent", "Adult", "Senior"];
    local age = elimination_ask("Age", Dict(), net);
    @test round.((age["Adolescent"], age["Adult"], age["Senior"]), digits=3) == (0.2, 0.6, 0.2);
end

# a decision network whose outcome variable is Alarm, with the utility -100 for an alarm
let dn = DecisionNetwork(aima.burglary_network, "Alarm", enumeration_ask, ((a, s) -> s ? -100.0 : 0.0))
    @test best_action(dn) == "Alarm";
    @test isapprox(get_expected_utility(dn, "Alarm", Dict("Burglary"=>true)), -100.0 * enumeration_ask("Alarm", Dict("Burglary"=>true), aima.burglary_network)[true]);
end

# [Figure 25.10] the Monte Carlo localization on a continuous map with a central obstacle
let rng = MersenneTwister(7), m = ContinuousMonteCarloLocalizationMap(10, 10, obstacles=[(4, 4, 6, 6)], rng=rng)
    @test ray_cast(m, 0, (2.0, 2.0, 0.0)) == 8.0;
    @test ray_cast(m, 1, (2.0, 2.0, 0.0)) == 8.0;
    @test ray_cast(m, 2, (2.0, 2.0, 0.0)) == 2.0;
    @test ray_cast(m, 3, (2.0, 2.0, 0.0)) == 2.0;
    @test ray_cast(m, 0, (1.0, 5.0, 0.0)) == 3.0;
    @test in_free_space(m, 2, 2) && !in_free_space(m, 5, 5);
    @test all(in_free_space(m, sample(m)[1:2]...) for _ in 1:100);
    local z = [ray_cast(m, s, (2.0, 2.0, 0.0)) for s in 0:3];
    local motion = (k, v, w) -> (k[1] + 0.1 * randn(rng), k[2] + 0.1 * randn(rng), mod(k[3] + 0.05 * randn(rng), 2 * pi));
    local sensor = (observed, expected) -> (expected == Inf) ? 1e-6 : exp(-((observed - expected)^2) / (2 * 0.5^2)) + 1e-6;
    local N = 2000;
    local S = monte_carlo_localization(Dict("v"=>0, "w"=>0), z, N, motion, sensor, m, rng=rng);
    for _ in 1:5
        S = monte_carlo_localization(Dict("v"=>0, "w"=>0), z, N, motion, sensor, m, S, rng=rng);
    end
    @test length(S) == N;
    @test count(s -> hypot(s[1] - 2, s[2] - 2) < 1.5, S) > N / 2;
end

# [Figure 13.1] a decision-theoretic agent takes the umbrella when the forecast makes rain likely enough:
# with U(take, rain) = 70, U(take, sun) = 80, U(leave, rain) = 0 and U(leave, sun) = 100 that is P(rain) > 2/9
let utility = Dict(("Take", true)=>70, ("Take", false)=>80, ("Leave", true)=>0, ("Leave", false)=>100),
    p_forecast = Dict(("Rainy", true)=>0.8, ("Rainy", false)=>0.15, ("Sunny", true)=>0.2, ("Sunny", false)=>0.85),
    observe(p, action, forecast) = p_forecast[(forecast, true)] * p / (p_forecast[(forecast, true)] * p + p_forecast[(forecast, false)] * (1 - p)),
    program = DecisionTheoreticAgentProgram(0.1, observe=observe, actions=(p -> ["Take", "Leave"]),
                                            expected_outcome_utility=((p, a) -> p * utility[(a, true)] + (1 - p) * utility[(a, false)]))
    @test execute(program, "Sunny") == "Leave";
    @test program.belief_state < 2 / 9;
    @test execute(program, "Rainy") == "Leave";
    @test execute(program, "Rainy") == "Take" && program.belief_state > 2 / 9;
end

# [Figure 13.2] a Bayesian network of two boolean variables: P(A | B) by Bayes' rule
let bn = BayesianNetwork([("A", "", 0.3), ("B", "A", Dict(true=>0.9, false=>0.2))])
    @test bn.variables == ["A", "B"] && length(bn.nodes) == 2;
    @test enumeration_ask("A", Dict("B"=>true), bn)[true] ≈ 0.27 / (0.27 + 0.14);
    @test enumeration_ask("B", Dict(), bn)[true] ≈ 0.41;
end

# [Figure 13.16] prior sampling of the sprinkler network: each event assigns all the variables,
# and the frequencies approach P(Cloudy) = 0.5 and P(Rain) = 0.5
let rng = MersenneTwister(5), samples = [prior_sample(aima.sprinkler_network, rng) for i in 1:5000]
    @test all(Set(keys(s)) == Set(aima.sprinkler_network.variables) for s in samples);
    @test abs(count(s -> s["Cloudy"], samples) / 5000 - 0.5) < 0.03;
    @test abs(count(s -> s["Rain"], samples) / 5000 - 0.5) < 0.03;
end

# [Figure 13.21] Gibbs sampling approaches P(Rain | Sprinkler, WetGrass), about <0.3, 0.7> (section 13.4.3)
let e = Dict("Sprinkler"=>true, "WetGrass"=>true)
    local exact = enumeration_ask("Rain", e, aima.sprinkler_network)[true];
    @test abs(gibbs_ask("Rain", e, aima.sprinkler_network, 10000, rng=MersenneTwister(16))[true] - exact) < 0.05;
    @test abs(exact - 0.3) < 0.03;
end

# Edge cases

# Probability-Distribution: an unseen value has probability 0, the values are kept in the order they
# were added, an empty distribution stays empty and a distribution of total 0 can't be normalized
let p = ProbabilityDistribution(variable_name="Flip")
    p["H"], p["T"] = 0.25, 0.75;
    @test p["edge"] == 0;
    @test p.values == ["H", "T"];
    @test isempty(ProbabilityDistribution(variable_name="X", frequencies=Dict()).probabilities);
    @test ProbabilityDistribution(variable_name="X", frequencies=Dict("only"=>3))["only"] == 1.0;
    @test_throws ErrorException ProbabilityDistribution(variable_name="X", frequencies=Dict("a"=>0, "b"=>0));
end

# Enumerate-Joint-Ask: a single variable, the query among the evidence, evidence of probability 0
let P = JointProbabilityDistribution(["X"])
    P[(1,)], P[(2,)] = 1, 3;
    @test enumerate_joint_ask("X", Dict(), P)[2] == 0.75;
    # the query among the evidence: all the probability on the observed value
    local observed = enumerate_joint_ask("X", Dict("X"=>1), P);
    @test observed[1] == 1.0 && observed[2] == 0.0;
    local Q = JointProbabilityDistribution(["X", "Y"]);
    Q[(0, 0)], Q[(1, 1)] = 0.5, 0.5;
    @test enumerate_joint_ask("X", Dict("Y"=>0), Q)[0] == 1.0;
    Q[(0, 1)] = 0.0;
    @test_throws ErrorException enumerate_joint_ask("Y", Dict("X"=>2), Q);
end

# a network with probabilities 0 and 1: A is always true and B always false
deterministic_network = BayesianNetwork([("A", "", 1.0), ("B", "A", Dict(true=>0.0, false=>1.0))]);

# Bayesian-Network: an invalid probability, a node added twice, a missing parent
@test_throws ErrorException BayesianNetworkNode("X", "", 1.5);
@test_throws ErrorException BayesianNetwork([("A", "", 0.5), ("A", "", 0.5)]);
@test_throws ErrorException BayesianNetwork([("B", "A", Dict(true=>0.5, false=>0.5))]);
@test_throws ErrorException variable_node(deterministic_network, "C");

# ENUMERATION-ASK and ELIMINATION-ASK: no evidence on a single node, certain answers, the query
# among the evidence (a point mass on the observed value), evidence of probability 0
for ask in (enumeration_ask, elimination_ask)
    @test ask("W", Dict(), BayesianNetwork([("W", "", 0.3)]))[true] ≈ 0.3;
    @test ask("B", Dict(), deterministic_network)[false] ≈ 1.0;
    @test ask("WetGrass", Dict("Sprinkler"=>false, "Rain"=>false), aima.sprinkler_network)[true] == 0;
    @test ask("A", Dict("A"=>true), deterministic_network)[true] == 1.0;
    @test ask("Rain", Dict("Rain"=>false, "Sprinkler"=>true), aima.sprinkler_network)[false] ≈ 1.0;
    @test ask("Rain", Dict("Rain"=>false, "Sprinkler"=>true), aima.sprinkler_network)[true] == 0.0;
    # an observed query of probability 0 can't be normalized
    @test_throws ErrorException ask("A", Dict("A"=>false), deterministic_network);
    @test_throws ErrorException ask("Cloudy", Dict("Sprinkler"=>false, "Rain"=>false, "WetGrass"=>true), aima.sprinkler_network);
end

# PRIOR-SAMPLE: a deterministic network always gives the same event
let rng = MersenneTwister(3)
    @test all(prior_sample(deterministic_network, rng) == Dict("A"=>true, "B"=>false) for _ in 1:20);
end

# REJECTION-SAMPLING: no samples, a negative number of samples, evidence never sampled, a certain answer
let rng = MersenneTwister(4)
    @test_throws ErrorException rejection_sampling("B", Dict(), deterministic_network, 0, rng);
    @test_throws ErrorException rejection_sampling("B", Dict(), deterministic_network, -1, rng);
    @test_throws ErrorException rejection_sampling("B", Dict("A"=>false), deterministic_network, 50, rng);
    @test rejection_sampling("B", Dict("A"=>true), deterministic_network, 50, rng)[false] == 1.0;
end

# LIKELIHOOD-WEIGHTING: a negative number of samples, evidence of weight 0, a certain answer
let rng = MersenneTwister(5)
    @test_throws ErrorException likelihood_weighting("B", Dict(), deterministic_network, -1, rng);
    @test_throws ErrorException likelihood_weighting("B", Dict("A"=>false), deterministic_network, 50, rng);
    @test likelihood_weighting("A", Dict("B"=>false), deterministic_network, 50, rng)[true] == 1.0;
end

# GIBBS-ASK: a negative number of samples, the query among the evidence, a certain answer, a
# single variable, and the same estimate from the same seed
let rng = MersenneTwister(6)
    @test_throws ErrorException gibbs_ask("B", Dict(), deterministic_network, -1, rng=rng);
    @test gibbs_ask("A", Dict("A"=>true), deterministic_network, 10, rng=rng)[true] == 1.0;
    @test gibbs_ask("Rain", Dict("Rain"=>true), aima.sprinkler_network, 20, rng=rng)[false] == 0.0;
    @test gibbs_ask("B", Dict("A"=>true), deterministic_network, 50, rng=rng)[false] == 1.0;
    @test abs(gibbs_ask("W", Dict(), BayesianNetwork([("W", "", 0.3)]), 5000, rng=rng)[true] - 0.3) < 0.03;
    local e = Dict("Sprinkler"=>true);
    @test gibbs_ask("Rain", e, aima.sprinkler_network, 200, rng=MersenneTwister(7))[true] ==
            gibbs_ask("Rain", e, aima.sprinkler_network, 200, rng=MersenneTwister(7))[true];
end

# Hybrid-Bayesian-Network: no continuous parents, and the logistic at its mean
@test gaussian_probability(Dict("sigma"=>2.0, "b"=>3.0, "a"=>Dict()), Dict(), 3.0) ≈ 1 / (2.0 * sqrt(2 * pi));
@test logistic_probability(Dict("mu"=>0.5, "sigma"=>0.1), Dict("h"=>0.5), true) ≈ 0.5;

# Read-BIF: a single variable without parents
let net = read_bif("variable A { type discrete [ 2 ] { yes, no }; }\nprobability ( A ) { table 1.0, 0.0; }")
    @test net.variables == ["A"] && isempty(variable_node(net, "A").parents);
    @test elimination_ask("A", Dict(), net)["yes"] == 1.0;
end

# Hidden-Markov-Model: the default prior is uniform
@test HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]]).prior == [0.5, 0.5];

let hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    # FORWARD-BACKWARD: no evidence gives no estimate, one observation gives the filtered estimate
    @test isempty(forward_backward(hmm, Bool[], [0.5, 0.5]));
    @test all(isapprox.(only(forward_backward(hmm, [true], [0.5, 0.5])), forward(hmm, [0.5, 0.5], true)));
    # FIXED-LAG-SMOOTHING: a lag of 0 is filtering
    @test all(isapprox.(fixed_lag_smoothing(true, hmm, 0, [true]; t=1), forward(hmm, hmm.prior, true)));
    # Viterbi: a single observation
    local path, probabilities = viterbi(hmm, [false]);
    @test path == [false] && isapprox(probabilities[1], forward(hmm, hmm.prior, false)[2]);
    # Baum-Welch: no iterations return the model unchanged
    local same = baum_welch(hmm, [true, false, true], iterations=0);
    @test same.transition_model == hmm.transition_model && same.sensor_model == hmm.sensor_model && same.prior == hmm.prior;
end

# PARTICLE-FILTERING: a single particle, and a sensor that rules out the second state
let rng = MersenneTwister(8)
    local hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]]);
    @test length(particle_filtering(true, 1, hmm, rng=rng)) == 1;
    local certain = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[1.0, 0.0], [0.0, 1.0]]);
    @test all(s == "A" for s in particle_filtering(true, 50, certain, rng=rng));
end

# Kalman-Filter: no observations, and a noiseless sensor that pins the estimate to the observation
let kf = KalmanFilter([1], [1], [1], [0])
    @test isempty(kalman_filter(kf, [0], [1;;], Float64[]));
    local (mean, cov), = kalman_filter(kf, [0], [1;;], [2.5]);
    @test isapprox(mean[1], 2.5) && isapprox(cov[1, 1], 0.0, atol=1e-12);
end

# DBN-Unrolling and Dynamic-Bayesian-Network: no steps leave the prior slice alone
let umbrella_dbn = DynamicBayesianNetwork([("Rain", "", 0.5)],
                                        [("Rain", "Rain_prev", Dict(true=>0.7, false=>0.3))],
                                        [("Umbrella", "Rain", Dict(true=>0.9, false=>0.2))])
    @test unroll(umbrella_dbn, 0).variables == ["Rain_0"];
    @test filter(umbrella_dbn, Dict[], "Rain")[true] ≈ 0.5;
end

# DT-AGENT: a single action is always chosen
let program = DecisionTheoreticAgentProgram(0.5, observe=((p, a, percept) -> p), actions=(p -> ["Stay"]),
                                            expected_outcome_utility=((p, a) -> 0.0))
    @test execute(program, "anything") == "Stay";
end

# INFORMATION-GATHERING-AGENT: with nothing to observe the agent acts at once
let agent = InformationGatheringAgentProgram(aima.burglary_network, ["CallPolice", "Ignore"], burglary_utility,
                                            ["Burglary"], String[], (v -> 0.0))
    @test execute(agent, Dict()) == "Ignore";
end

# INFORMATION-GATHERING-AGENT on a discrete network: a three-valued weather decides the umbrella
let weather = DiscreteBayesianNetwork([("W", "", ["sun", "cloud", "rain"], Dict(()=>[0.5, 0.3, 0.2]))]),
    agent = InformationGatheringAgentProgram(weather, ["take", "leave"], ((a, s) -> (a == "take") ? 1.0 : ((s["W"] == "rain") ? -10.0 : 2.0)),
                                            ["W"], ["W"], (v -> 0.1))
    @test expected_utility(agent, "leave", Dict()) ≈ 0.8 * 2.0 - 0.2 * 10.0;
    @test vpi(agent, "W") ≈ 0.8 * 2.0 + 0.2 * 1.0 - 1.0;
    @test execute(agent, Dict()) == ("Request", "W");
end

# Decision-Network: a certain outcome has the expected utility of that outcome
let dn = DecisionNetwork(deterministic_network, "B", enumeration_ask, ((a, s) -> s ? 5.0 : -1.0))
    @test get_expected_utility(dn, "B", Dict("A"=>true)) ≈ -1.0;
end

# HMMs with any number of states and a Dict sensor model: three states, viterbi agrees with
# enumerating the paths, and the smoothed distributions sum to 1
let T3 = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]],
    O3 = Dict("a"=>[0.7, 0.2, 0.1], "b"=>[0.2, 0.5, 0.3], "c"=>[0.1, 0.3, 0.6]),
    hmm = HiddenMarkovModel(T3, O3, states=["x", "y", "z"]),
    ev = ["a", "c", "b", "c"]
    @test hmm.prior ≈ fill(1 / 3, 3);
    local joint(path) = prod((k == 1 ? sum(hmm.prior[i] * T3[i][path[1]] for i in 1:3) : T3[path[k - 1]][path[k]]) * O3[ev[k]][path[k]]
                            for k in 1:length(ev));
    local best = collect(Base.argmax(joint, vec(collect(Iterators.product(1:3, 1:3, 1:3, 1:3)))));
    local path, probabilities = viterbi(hmm, ev);
    @test path == [hmm.states[i] for i in best];
    local p_e1 = sum(sum(hmm.prior[i] * T3[i][j] for i in 1:3) * O3["a"][j] for j in 1:3);
    @test probabilities[end] * p_e1 ≈ joint(best);
    local smoothed = forward_backward(hmm, ev, hmm.prior);
    @test length(smoothed) == 4 && all(sum(s) ≈ 1 for s in smoothed);
end

# the backward message of an asymmetric chain: b(i) = sum_j T[i][j] P(e | j)
let hmm = HiddenMarkovModel([[1.0, 0.0], [0.5, 0.5]], [[0.9, 0.2], [0.1, 0.8]])
    @test backward(hmm, [1.0, 1.0], true) ≈ [0.9, 0.55] ./ 1.45;
end

# hmm_sample on a deterministic HMM, and the mixture of two HMMs
let hmm = HiddenMarkovModel([[0.0, 1.0], [1.0, 0.0]], Dict("x"=>[1.0, 0.0], "y"=>[0.0, 1.0]), [1.0, 0.0], states=["A", "B"])
    local states, evidence = hmm_sample(hmm, 4, rng=MersenneTwister(0));
    @test states == ["B", "A", "B", "A"] && evidence == ["y", "x", "y", "x"];
    local other = HiddenMarkovModel([[1.0]], Dict("z"=>[1.0]), states=["C"]);
    local mix = hmm_mixture([hmm, other], weights=[0.25, 0.75]);
    @test mix.states == [(1, "A"), (1, "B"), (2, "C")];
    @test mix.prior ≈ [0.25, 0.0, 0.75];
    @test mix.transition_model == [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    @test sensor_distribution(mix, "z") == [0.0, 0.0, 1.0];
    # the filtered mass of each block is the posterior of its model
    @test forward(mix, mix.prior, "y")[2] ≈ 1.0;
    # a single step from a prior on one state
    @test hmm_sample(hmm, 1, rng=MersenneTwister(1), prior=[0.0, 1.0])[1] == ["A"];
    @test hmm_sample(hmm, 0, rng=MersenneTwister(1)) == ([], []);
end

# maze_hmm: the random walk, the southeast bias and the bump-and-turn robot
let maze = ["#####", "#...#", "#.#.#", "#####"]
    local walk = maze_hmm(maze, 0.1);
    @test walk.states == [(2, 2), (2, 3), (2, 4), (3, 2), (3, 4)];
    @test all(sum(row) ≈ 1 for row in walk.transition_model);
    # (2, 3) has two neighbours
    @test walk.transition_model[2][1] ≈ 0.5;
    # (3, 2) has walls south, west and east: that reading is right on all four bits there
    @test sensor_distribution(walk, (false, true, true, true))[4] ≈ 0.9^4;
    @test sum(values(walk.sensor_model)) ≈ ones(5);
    @test !maze_free(maze, (2, 2), "N") && maze_free(maze, (2, 2), "E") && maze_move((2, 2), "S") == (3, 2);
    local southeast = maze_hmm(maze, 0.1, policy="southeast", bias=1.0);
    @test southeast.transition_model[1][2] + southeast.transition_model[1][4] ≈ 1;
    # only east is south or east of (2, 3)
    @test southeast.transition_model[2][3] ≈ 1;
    local bump = maze_hmm(maze, 0.1, policy="bump");
    local i = findfirst(==(((2, 3), "E")), bump.states);
    @test bump.transition_model[i][findfirst(==(((2, 4), "E")), bump.states)] == 1;
    # blocked: west or south at random
    i = findfirst(==(((2, 4), "E")), bump.states);
    @test bump.transition_model[i][findfirst(==(((3, 4), "S")), bump.states)] ≈ 0.5;
end

# [Section 13.6] the probabilistic wumpus agent: with breezes in [1, 2] and [2, 1] and none in
# [1, 1], a pit is in [1, 3] with probability 0.31 and in [2, 2] with probability 0.86
let agent = ProbabilisticWumpusAgentProgram(4)
    agent.belief = Dict(pit(1, 1)=>false, wumpus(1, 1)=>false, breeze(1, 1)=>false, stench(1, 1)=>false);
    for s in [(1, 2), (2, 1)]
        merge!(agent.belief, Dict(pit(s...)=>false, wumpus(s...)=>false, breeze(s...)=>true, stench(s...)=>false));
    end
    local d = danger(agent);
    @test round(d[(1, 3)], digits=2) == 0.31 && round(d[(2, 2)], digits=2) == 0.86;
    @test choose_risk(agent, [(2, 2), (3, 1)]) == (3, 1);
end

# DT-AGENT: when two actions have the same expected utility the first one is chosen
let program = DecisionTheoreticAgentProgram(0.5, observe=((p, a, percept) -> p), actions=(p -> ["Stay", "Go"]),
                                            expected_outcome_utility=((p, a) -> 1.0))
    @test execute(program, "anything") == "Stay";
end

# PRIOR-SAMPLE, REJECTION-SAMPLING and LIKELIHOOD-WEIGHTING on a network of a single variable give
# its prior, also with no evidence on a larger network, and the query among the evidence gets all
# the probability on the observed value
let single = BayesianNetwork([("W", "", 0.3)])
    for seed in 1:5
        local rng = MersenneTwister(seed);
        @test abs(count(e -> e["W"], [prior_sample(single, rng) for _ in 1:5000]) / 5000 - 0.3) < 0.03;
        @test abs(rejection_sampling("W", Dict(), single, 5000, rng)[true] - 0.3) < 0.03;
        @test abs(likelihood_weighting("W", Dict(), single, 5000, rng)[true] - 0.3) < 0.03;
        @test abs(rejection_sampling("Cloudy", Dict(), aima.sprinkler_network, 5000, rng)[true] - 0.5) < 0.03;
        @test abs(likelihood_weighting("Cloudy", Dict(), aima.sprinkler_network, 5000, rng)[true] - 0.5) < 0.03;
        @test rejection_sampling("Rain", Dict("Rain"=>true), aima.sprinkler_network, 200, rng)[true] == 1.0;
        @test likelihood_weighting("Rain", Dict("Rain"=>false), aima.sprinkler_network, 200, rng)[false] == 1.0;
    end
end

# Bayesian-Network: a network without nodes has no variables, so no query can be asked of it
let empty = BayesianNetwork([])
    @test isempty(empty.variables);
    @test_throws ErrorException enumeration_ask("X", Dict(), empty);
    @test_throws ErrorException elimination_ask("X", Dict(), empty);
end

# Hybrid-Bayesian-Network: the value of a discrete parent is needed to choose the parameters
let node = ContinuousBayesianNetworkNode("Cost", "Subsidy", "Harvest",
                                        Dict(true=>Dict("sigma"=>0.5, "b"=>1, "a"=>Dict("Harvest"=>0.5)),
                                            false=>Dict("sigma"=>0.6, "b"=>1, "a"=>Dict("Harvest"=>0.1))), "c")
    @test_throws KeyError continuous_probability(node, 1, Dict("Harvest"=>0.6), Dict());
end

# Read-BIF: an empty text has no variables, and a table of an undeclared variable is an error
@test isempty(read_bif("").variables);
@test_throws ErrorException read_bif("probability ( A ) { table 1.0, 0.0; }");
@test_throws ErrorException read_bif("variable A { type discrete [ 2 ] { yes, no }; }\nprobability ( A | B ) { (yes) 1.0, 0.0; (no) 0.5, 0.5; }");

# FORWARD-BACKWARD: a certain prior that no transition leaves stays certain, whatever the evidence
let certain = HiddenMarkovModel([[1.0, 0.0], [0.0, 1.0]], [[0.9, 0.2], [0.1, 0.8]], [1.0, 0.0])
    @test forward_backward(certain, [false, false, true], [1.0, 0.0]) == [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]];
end

# Viterbi: no evidence gives the empty sequence, and when every path is equally likely the ties go
# to the first state
let hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    @test viterbi(hmm, Bool[]) == (Bool[], Float64[]);
    local flat = HiddenMarkovModel([[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]]);
    @test first(viterbi(flat, [true, false, true])) == [true, true, true];
end

# Hidden-Markov-Model: a model of a single state, and a deterministic model sampled with any seed
let one = HiddenMarkovModel([[1.0]], Dict("x"=>[1.0], "y"=>[0.0]), states=["S"])
    @test forward_backward(one, ["x", "x"], [1.0]) == [[1.0], [1.0]];
    @test viterbi(one, ["x", "x"]) == (["S", "S"], [1.0, 1.0]);
    @test all(hmm_sample(one, 3, rng=MersenneTwister(seed)) == (["S", "S", "S"], ["x", "x", "x"]) for seed in 1:5);
end

# Dynamic-Bayesian-Network: a single slice of the umbrella DBN filters as the HMM does
let umbrella_dbn = DynamicBayesianNetwork([("Rain", "", 0.5)],
                                        [("Rain", "Rain_prev", Dict(true=>0.7, false=>0.3))],
                                        [("Umbrella", "Rain", Dict(true=>0.9, false=>0.2))])
    @test unroll(umbrella_dbn, 1).variables == ["Rain_0", "Rain_1", "Umbrella_1"];
    @test filter(umbrella_dbn, [Dict("Umbrella"=>true)], "Rain")[true] ≈ 0.45 / 0.55;
end

# INFORMATION-GATHERING-AGENT: a request whose value equals its cost is not made, and two actions of
# the same expected utility leave the first one
let make_agent = (cost -> InformationGatheringAgentProgram(aima.burglary_network, ["CallPolice", "Ignore"], burglary_utility,
                                                            ["Burglary"], ["Burglary"], (v -> cost)))
    local value = vpi(make_agent(0.0), "Burglary");
    @test value > 0;
    @test execute(make_agent(value), Dict()) == "Ignore";
    @test execute(make_agent(value / 2), Dict()) == ("Request", "Burglary");
    local indifferent = InformationGatheringAgentProgram(aima.burglary_network, ["Ignore", "CallPolice"], ((a, e) -> 0.0),
                                                        ["Burglary"], String[], (v -> 0.0));
    @test best_action(indifferent, Dict()) == ("Ignore", 0.0);
end

# Decision-Network: with a single outcome the expected utility is the utility of that outcome, and two
# outcomes of equal utility give that utility
let dn = DecisionNetwork(BayesianNetwork([("W", "", 1.0)]), "W", enumeration_ask, ((a, s) -> s ? 3.0 : -7.0))
    @test get_expected_utility(dn, "W", Dict()) ≈ 3.0;
    local tie = DecisionNetwork(aima.burglary_network, "Burglary", enumeration_ask, ((a, s) -> 2.0));
    @test get_expected_utility(tie, "Burglary", Dict()) ≈ 2.0 && best_action(tie) == "Burglary";
end

# MONTE-CARLO-LOCALIZATION: no particles give none, a single particle stays one, and a scan that rules
# out every pose resamples the moved particles uniformly instead of copying the last one
let rng = MersenneTwister(9), m = ContinuousMonteCarloLocalizationMap(10, 10, obstacles=[(4, 4, 6, 6)], rng=rng)
    local z = [ray_cast(m, s, (2.0, 2.0, 0.0)) for s in 0:3];
    local still = (k, v, w) -> k;
    local sensor = (observed, expected) -> exp(-((observed - expected)^2) / (2 * 0.5^2)) + 1e-6;
    @test isempty(monte_carlo_localization(Dict("v"=>0, "w"=>0), z, 0, still, sensor, m, rng=rng));
    @test monte_carlo_localization(Dict("v"=>0, "w"=>0), z, 1, still, sensor, m, [(2.0, 2.0, 0.0)], rng=rng) == [(2.0, 2.0, 0.0)];
    local S = [sample(m) for _ in 1:50];
    for seed in 1:5
        local lost = monte_carlo_localization(Dict("v"=>0, "w"=>0), z, 50, still, ((o, e) -> 0.0), m, S, rng=MersenneTwister(seed));
        @test length(lost) == 50 && all(s in S for s in lost) && length(unique(lost)) > 10;
    end
end

# [Section 12.4] Weather is independent of Cavity: each entry of the joint is a product such as
# 0.2 * 0.6, which the conditional distributions match only up to rounding
let P = JointProbabilityDistribution(["Cavity", "Weather"]),
    weather = Dict("sunny"=>0.6, "rain"=>0.1, "cloudy"=>0.29, "snow"=>0.01)
    for (cavity, p) in [(true, 0.2), (false, 0.8)], (w, q) in weather
        P[(cavity, w)] = p * q;
    end
    @test is_independent(["Cavity", "Weather"], P);
    P[(true, "sunny")], P[(true, "rain")] = 0.2 * 0.6 + 0.01, 0.2 * 0.1 - 0.01;
    @test !is_independent(["Cavity", "Weather"], P);
end

# [Fig. 13.2] the alarm screens the burglary from the calls, and [Fig. 13.15a] Rain is in the
# Markov blanket of Sprinkler as the other parent of WetGrass
@test markov_blanket(burglary_network, "Alarm") == Set(["Burglary", "Earthquake", "JohnCalls", "MaryCalls"]);
@test markov_blanket(burglary_network, "Burglary") == Set(["Earthquake", "Alarm"]);
@test markov_blanket(burglary_network, "JohnCalls") == Set(["Alarm"]);
@test markov_blanket(sprinkler_network, "Sprinkler") == Set(["Cloudy", "Rain", "WetGrass"]);

# [Fig. 13.2] the causes of the alarm are independent until it, or a call it makes, is observed
@test d_separated(burglary_network, "Burglary", "Earthquake");
@test !d_separated(burglary_network, "Burglary", "Earthquake", "Alarm");
@test !d_separated(burglary_network, "Burglary", "Earthquake", ["MaryCalls"]);
@test !d_separated(burglary_network, "JohnCalls", "MaryCalls");
@test d_separated(burglary_network, "JohnCalls", "MaryCalls", "Alarm");
@test d_separated(burglary_network, ["Burglary", "Earthquake"], ["JohnCalls", "MaryCalls"], "Alarm");
# [Fig. 13.15a] Sprinkler and Rain have the common cause Cloudy and the common effect WetGrass
@test !d_separated(sprinkler_network, "Sprinkler", "Rain");
@test d_separated(sprinkler_network, "Sprinkler", "Rain", "Cloudy");
@test !d_separated(sprinkler_network, "Sprinkler", "Rain", ["Cloudy", "WetGrass"]);
@test d_separated(sprinkler_network, "Cloudy", "WetGrass", ["Sprinkler", "Rain"]);

# whenever X and Y are d-separated by Z, P(X | y, z) = P(X | z) for all the values of positive probability
for bn in (burglary_network, sprinkler_network), (X, Y) in aima.utils.combinations(bn.variables, 2)
    local others = [v for v in bn.variables if !(v in (X, Y))];
    for r in 0:length(others), Z in aima.utils.combinations(others, r)
        if (!d_separated(bn, X, Y, Z))
            continue;
        end
        for values in Iterators.product(fill((true, false), r + 1)...)
            local z = Dict{Any, Any}(zip(Z, values[2:end]));
            local yz = merge(z, Dict{Any, Any}(Y=>values[1]));
            # impossible evidence, e.g., wet grass with no sprinkler and no rain, is skipped
            if (aima.enumerate_all(bn.variables, yz, bn) == 0)
                continue;
            end
            @test enumeration_ask(X, yz, bn)[true] ≈ enumeration_ask(X, z, bn)[true];
        end
    end
end

# [Section 13.3.2] the default order sums out Alarm, which makes f(B, E), and then Earthquake, which
# makes f(B); summing out Earthquake first makes f(A, B) instead, with the same answer
let e = Dict("JohnCalls"=>true, "MaryCalls"=>true), trace = []
    @test show_approximation(elimination_ask("Burglary", e, burglary_network, trace=trace)) == "false: 0.7158, true: 0.2842";
    @test trace == [("Alarm", Set(["Burglary", "Earthquake"])), ("Earthquake", Set(["Burglary"]))];
    trace = [];
    @test show_approximation(elimination_ask("Burglary", e, burglary_network, order=["Earthquake", "Alarm"],
                                            trace=trace)) == "false: 0.7158, true: 0.2842";
    @test trace == [("Earthquake", Set(["Alarm", "Burglary"])), ("Alarm", Set(["Burglary"]))];
end

# with no evidence the calls are hidden too: summed out first they leave factors of Alarm alone,
# and every order gives the prior
let
    permutations(v) = isempty(v) ? [[]] : [vcat([x], p) for x in v for p in permutations([y for y in v if y != x])];
    for order in permutations(["Earthquake", "Alarm", "JohnCalls", "MaryCalls"])
        local trace = [];
        @test elimination_ask("Burglary", Dict(), burglary_network, order=order, trace=trace)[true] ≈ 0.001;
        @test [var for (var, _) in trace] == order;
    end
    local trace = [];
    elimination_ask("Burglary", Dict(), burglary_network, order=["JohnCalls", "MaryCalls", "Alarm", "Earthquake"], trace=trace);
    @test [scope for (_, scope) in trace] == [Set(["Alarm"]), Set(["Alarm"]), Set(["Burglary", "Earthquake"]), Set(["Burglary"])];
    @test_throws ErrorException elimination_ask("Burglary", Dict("JohnCalls"=>true), burglary_network, order=["Alarm"]);
end

# [Fig. 14.2] the likelihood of the umbrella evidence, with the prior <0.5, 0.5> of Rain_0: the
# unnormalized message after day 1 is <0.45, 0.1>, its prediction <0.345, 0.205>, and the umbrella
# of day 2 weights it to <0.3105, 0.041>
let umbrella_hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    @test forward_likelihood(umbrella_hmm, Bool[]) ≈ 1.0;
    @test forward_likelihood(umbrella_hmm, [true]) ≈ 0.55;
    @test forward_likelihood(umbrella_hmm, [true, true]) ≈ 0.3515;
    # the likelihoods of all the evidence sequences of a given length sum to 1, and each is the sum
    # over the hidden sequences of the joint probability
    for t in 1:4
        @test sum(forward_likelihood(umbrella_hmm, collect(ev)) for ev in Iterators.product(fill((true, false), t)...)) ≈ 1.0;
    end
    local ev = [true, true, false, true];
    local joint = 0.0;
    for x in Iterators.product(fill((1, 2), length(ev) + 1)...)
        local p = umbrella_hmm.prior[x[1]];
        for (i, e) in enumerate(ev)
            p *= umbrella_hmm.transition_model[x[i]][x[i + 1]] * sensor_distribution(umbrella_hmm, e)[x[i + 1]];
        end
        joint += p;
    end
    @test forward_likelihood(umbrella_hmm, ev) ≈ joint;
end
