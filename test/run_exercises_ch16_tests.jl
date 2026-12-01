using Test;

using Random;

using aima;

# Tests of the exercises of chapter 16 (Making Simple Decisions) of aima-exercises

# the candy network Flavor -> Shape, Flavor -> Wrapper (true = strawberry, round, red)
function check_candy(p_strawberry, p_round, p_red)
    local bn = BayesianNetwork([("Strawberry", "", p_strawberry),
                                ("Round", "Strawberry", Dict(true=>p_round[1], false=>p_round[2])),
                                ("Red", "Strawberry", Dict(true=>p_red[1], false=>p_red[2]))]);
    local red = p_strawberry * p_red[1] + (1 - p_strawberry) * p_red[2];
    @test enumeration_ask("Red", Dict(), bn)[true] ≈ red;
    local joint_s = p_strawberry * p_round[1] * p_red[1];
    local joint_a = (1 - p_strawberry) * p_round[2] * p_red[2];
    @test enumeration_ask("Strawberry", Dict("Round"=>true, "Red"=>true), bn)[true] ≈ joint_s / (joint_s + joint_a);
    # the shape tells nothing more about the wrapper than the flavor does
    @test enumeration_ask("Red", Dict("Strawberry"=>true, "Round"=>false), bn)[true] ≈ p_red[1];
end

# 16-Making-Simple-Decisions/ex_6
@testset "ch16_ex6" begin
    check_candy(0.75, (0.7, 0.1), (0.7, 0.1));
end

# 16-Making-Simple-Decisions/ex_7
@testset "ch16_ex7" begin
    check_candy(0.7, (0.8, 0.1), (0.8, 0.1));
end

# 16-Making-Simple-Decisions/ex_20
@testset "ch16_ex20" begin
    # a small decision network: the weather W, a forecast F of it, and the decision to take an umbrella
    local bn = BayesianNetwork([("Rain", "", 0.3), ("Forecast", "Rain", Dict(true=>0.8, false=>0.1))]);
    local utility = (a, e) -> (a == "Umbrella") ? (e["Rain"] ? 70.0 : 20.0) : (e["Rain"] ? 0.0 : 100.0);
    local agent = InformationGatheringAgentProgram(bn, ["Umbrella", "None"], utility, ["Rain"], ["Forecast", "Rain"], (v -> 1.0));
    # the best action is the one of maximal expected utility, computed here by hand
    for evidence in [Dict(), Dict("Forecast"=>true), Dict("Forecast"=>false)]
        local p = enumeration_ask("Rain", evidence, bn)[true];
        local eu = Dict(a=>p * utility(a, Dict("Rain"=>true)) + (1 - p) * utility(a, Dict("Rain"=>false)) for a in ["Umbrella", "None"]);
        local (best, value) = best_action(agent, evidence);
        @test value ≈ maximum(values(eu)) && eu[best] ≈ value;
    end
    @test all(vpi(agent, v) >= -1e-12 for v in ["Forecast", "Rain"]);
    @test vpi(agent, "Rain") >= vpi(agent, "Forecast");
    local dn = DecisionNetwork(bn, "Rain", enumeration_ask, ((a, s) -> s ? 1.0 : 0.0));
    @test best_action(dn) == "Rain" && get_expected_utility(dn, "Rain", Dict("Forecast"=>true)) ≈ enumeration_ask("Rain", Dict("Forecast"=>true), bn)[true];
end

# 16-Making-Simple-Decisions/ex_21
@testset "ch16_ex21" begin
    # B (buy the book) as a root node on which the evidence is set, M (mastery) and P (pass)
    local bn = BayesianNetwork([("B", "", 0.5), ("M", "B", Dict(true=>0.9, false=>0.7)),
                                ("P", "B M", Dict((true, true)=>0.9, (true, false)=>0.5, (false, true)=>0.8, (false, false)=>0.3))]);
    local dn = DecisionNetwork(bn, "P", enumeration_ask, ((a, passed) -> passed ? 2000.0 : 0.0));
    local eu = b -> (b ? -100.0 : 0.0) + get_expected_utility(dn, "P", Dict("B"=>b));
    local by_hand = b -> (b ? -100.0 : 0.0) + 2000.0 * sum((m ? (b ? 0.9 : 0.7) : (b ? 0.1 : 0.3)) * Dict((true, true)=>0.9, (true, false)=>0.5, (false, true)=>0.8, (false, false)=>0.3)[(b, m)]
                                                        for m in (true, false));
    @test eu(true) ≈ by_hand(true) && eu(false) ≈ by_hand(false);
    @test eu(true) ≈ 1620.0 && eu(false) ≈ 1300.0;
    @test argmax(eu, [true, false]) == true;
end

# 16-Making-Simple-Decisions/ex_23
@testset "ch16_ex23" begin
    # buying c1 gains 2000 - 1500 = 500 in good shape and 500 - 700 = -200 in bad shape
    local bn = BayesianNetwork([("Good", "", 0.7), ("Pass", "Good", Dict(true=>0.8, false=>0.35))]);
    local utility = (a, e) -> (a == "Buy") ? (e["Good"] ? 500.0 : -200.0) : 0.0;
    local agent = InformationGatheringAgentProgram(bn, ["Buy", "DontBuy"], utility, ["Good"], ["Pass"], (v -> 50.0));
    local p_pass = 0.7 * 0.8 + 0.3 * 0.35;
    @test enumeration_ask("Pass", Dict(), bn)[true] ≈ p_pass;
    @test enumeration_ask("Good", Dict("Pass"=>true), bn)[true] ≈ 0.7 * 0.8 / p_pass;
    @test enumeration_ask("Good", Dict("Pass"=>false), bn)[true] ≈ 0.7 * 0.2 / (1 - p_pass);
    @test best_action(agent, Dict()) == ("Buy", 0.7 * 500.0 - 0.3 * 200.0);
    local best_given = pass -> maximum(expected_utility(agent, a, Dict("Pass"=>pass)) for a in ["Buy", "DontBuy"]);
    @test vpi(agent, "Pass") ≈ p_pass * best_given(true) + (1 - p_pass) * best_given(false) - last(best_action(agent, Dict()));
    # the test cannot change the decision, so it is worth nothing and it is not worth its cost
    @test isapprox(vpi(agent, "Pass"), 0.0, atol=1e-9);
    @test execute(agent, Dict()) == "Buy";
end

# 16-Making-Simple-Decisions/ex_24
@testset "ch16_ex24" begin
    # the value of information is nonnegative on random networks A -> B -> C with a utility on C
    local rng = MersenneTwister(24);
    for k in 1:30
        local bn = BayesianNetwork([("A", "", rand(rng)), ("B", "A", Dict(true=>rand(rng), false=>rand(rng))),
                                    ("C", "B", Dict(true=>rand(rng), false=>rand(rng)))]);
        local u = rand(rng, 4) .* 10;
        local utility = (a, e) -> (a == "x") ? (e["C"] ? u[1] : u[2]) : (e["C"] ? u[3] : u[4]);
        local agent = InformationGatheringAgentProgram(bn, ["x", "y"], utility, ["C"], ["A", "B"], (v -> 1.0));
        @test all(vpi(agent, v) >= -1e-9 for v in ["A", "B", "C"]);
        # C determines the utility, so it is worth at least as much as B, which is worth at least as much as A
        @test vpi(agent, "C") >= vpi(agent, "B") - 1e-9 >= vpi(agent, "A") - 2e-9;
    end
    # VPI is not submodular: X = E1 xor E2, each E alone is worth nothing, both together are worth 0.5
    local bn = BayesianNetwork([("E1", "", 0.5), ("E2", "", 0.5),
                                ("X", "E1 E2", Dict((true, true)=>0.0, (true, false)=>1.0, (false, true)=>1.0, (false, false)=>0.0))]);
    local agent = InformationGatheringAgentProgram(bn, [true, false], ((a, e) -> (a == e["X"]) ? 1.0 : 0.0), ["X"], ["E1", "E2"], (v -> 0.0));
    @test isapprox(vpi(agent, "E1"), 0.0, atol=1e-12) && isapprox(vpi(agent, "E2"), 0.0, atol=1e-12);
    local now = last(best_action(agent, Dict()));
    local both = sum(0.25 * last(best_action(agent, Dict("E1"=>e1, "E2"=>e2))) for e1 in (true, false), e2 in (true, false));
    @test both - now ≈ 0.5;
    # the value of the pair does not depend on the order of the observations
    local first_e1 = sum(0.5 * (sum(0.5 * last(best_action(agent, Dict("E1"=>e1, "E2"=>e2))) for e2 in (true, false))) for e1 in (true, false));
    local first_e2 = sum(0.5 * (sum(0.5 * last(best_action(agent, Dict("E1"=>e1, "E2"=>e2))) for e1 in (true, false))) for e2 in (true, false));
    @test first_e1 ≈ first_e2 ≈ both;
end

# the airport-siting decision network: the chance nodes AirTraffic, Litigation and Construction do
# not depend on the site, and the utility adds the frugality, quietness and safety of the outcome
function airport(; noise_weight::Float64=1.0, noise_scale::Float64=1.0, priors=(0.6, 0.3, 0.2))
    local sites = ["North", "East", "West"];
    local cost = Dict("North"=>20.0, "East"=>70.0, "West"=>60.0);
    local noise = Dict("North"=>40.0, "East"=>10.0, "West"=>25.0);
    local deaths = Dict("North"=>5.0, "East"=>8.0, "West"=>6.0);
    local outcome = (site, w) -> (-(cost[site] + (w["Construction"] ? 30.0 : 0.0) + (w["Litigation"] ? 20.0 : 0.0)),
                                  -noise_scale * noise[site] * (w["AirTraffic"] ? 2.0 : 1.0),
                                  -deaths[site] * (w["AirTraffic"] ? 2.0 : 1.0));
    local utility = (site, w) -> (o = outcome(site, w); o[1] + noise_weight * o[2] + o[3]);
    local variables = ["AirTraffic", "Litigation", "Construction"];
    local bn = BayesianNetwork([(v, "", p) for (v, p) in zip(variables, priors)]);
    return InformationGatheringAgentProgram(bn, sites, utility, variables, variables, (v -> 0.0)), utility, sites;
end

meu(agent) = last(best_action(agent, Dict()));

# 16-Making-Simple-Decisions/ex_18
@testset "ch16_ex18" begin
    local agent, utility, sites = airport();
    # the action-utility table U(site, AirTraffic, Litigation, Construction), tabulated once
    local table = Dict((site, a, l, c)=>utility(site, Dict("AirTraffic"=>a, "Litigation"=>l, "Construction"=>c))
                       for site in sites for a in (true, false) for l in (true, false) for c in (true, false));
    local tabled = InformationGatheringAgentProgram(agent.bn, sites,
                                                    ((site, w) -> table[(site, w["AirTraffic"], w["Litigation"], w["Construction"])]),
                                                    agent.utility_variables, agent.observable, (v -> 0.0));
    @test first(best_action(tabled, Dict())) == first(best_action(agent, Dict()));
    for site in sites
        @test expected_utility(tabled, site, Dict()) ≈ expected_utility(agent, site, Dict());
    end
end

# 16-Making-Simple-Decisions/ex_19
@testset "ch16_ex19" begin
    local agent, _, _ = airport();
    local base = meu(agent);
    local priors = [0.6, 0.3, 0.2];
    local changes = Dict{String, Float64}();
    for (k, v) in enumerate(agent.utility_variables)
        local perturbed = copy(priors);
        perturbed[k] = perturbed[k] + 0.01;
        changes[v] = abs(meu(first(airport(priors=Tuple(perturbed)))) - base);
    end
    # for the best site (North) heavy air traffic costs 40 in noise and 5 in safety, more than
    # construction (30) or litigation (20)
    @test first(best_action(agent, Dict())) == "North";
    @test argmax(changes) == "AirTraffic";
    @test changes["AirTraffic"] ≈ 0.45 && changes["Construction"] ≈ 0.3 && changes["Litigation"] ≈ 0.2;
end

# 16-Making-Simple-Decisions/ex_22
@testset "ch16_ex22" begin
    local agent, _, _ = airport();
    @test first(best_action(agent, Dict())) == "North";
    # halving the noise keeps North, weighing the noise three times more moves the airport East
    @test first(best_action(first(airport(noise_scale=0.5)), Dict())) == "North";
    @test first(best_action(first(airport(noise_weight=3.0)), Dict())) == "East";
    @test all(vpi(agent, v) >= -1e-12 for v in agent.utility_variables);
end
