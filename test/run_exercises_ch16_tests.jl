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
candy_network(p, p_round, p_red) = BayesianNetwork([("Strawberry", "", p), ("Round", "Strawberry", Dict(true=>p_round[1], false=>p_round[2])),
                                                    ("Red", "Strawberry", Dict(true=>p_red[1], false=>p_red[2]))]);

@testset "ch16_ex6" begin
    check_candy(0.75, (0.7, 0.1), (0.7, 0.1));
    # as in the community answer
    local bn = candy_network(0.75, (0.7, 0.1), (0.7, 0.1));
    @test enumeration_ask("Red", Dict(), bn)[true] ≈ 0.55;
    @test enumeration_ask("Red", Dict("Round"=>true), bn)[true] ≈ 0.37 / 0.55;
    @test enumeration_ask("Strawberry", Dict("Round"=>true, "Red"=>true), bn)[true] ≈ 0.3675 / 0.37;
    @test round(0.3675 / 0.37, digits=3) == 0.993;
    @test enumeration_ask("Strawberry", Dict("Red"=>true), bn)[true] ≈ 0.525 / 0.55 && enumeration_ask("Strawberry", Dict("Red"=>false), bn)[true] ≈ 0.5;
end

# 16-Making-Simple-Decisions/ex_7
@testset "ch16_ex7" begin
    check_candy(0.7, (0.8, 0.1), (0.8, 0.1));
    # as in the community answer
    local bn = candy_network(0.7, (0.8, 0.1), (0.8, 0.1));
    @test enumeration_ask("Red", Dict(), bn)[true] ≈ 0.59;
    @test enumeration_ask("Strawberry", Dict("Round"=>true, "Red"=>true), bn)[true] ≈ 0.448 / 0.451;
    @test round(0.448 / 0.451, digits=4) == 0.9933;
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
    # the oil network of the community answer: drilling and passing are both worth 0, the survey
    # 8.4 and the oil 12, as in the community answer
    local oil = BayesianNetwork([("Oil", "", 0.4), ("Survey", "Oil", Dict(true=>0.9, false=>0.2))]);
    local driller = InformationGatheringAgentProgram(oil, ["drill", "pass"], ((a, w) -> (a == "drill") ? (w["Oil"] ? 30.0 : -20.0) : 0.0),
                                                    ["Oil"], ["Survey", "Oil"], (v -> 0.0));
    @test isapprox(expected_utility(driller, "drill", Dict()), 0, atol=1e-12) && expected_utility(driller, "pass", Dict()) == 0;
    @test vpi(driller, "Survey") ≈ 8.4 && vpi(driller, "Oil") ≈ 12;
    @test first(best_action(driller, Dict("Survey"=>true))) == "drill" && first(best_action(driller, Dict("Survey"=>false))) == "pass";
    @test enumeration_ask("Oil", Dict("Survey"=>true), oil)[true] ≈ 0.75;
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
    # as in the community answer
    @test enumeration_ask("P", Dict("B"=>true), bn)[true] ≈ 0.86 && enumeration_ask("P", Dict("B"=>false), bn)[true] ≈ 0.65;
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
    # as in the community answer
    @test p_pass ≈ 0.665;
    @test round(enumeration_ask("Good", Dict("Pass"=>true), bn)[true], digits=4) == 0.8421;
    @test round(enumeration_ask("Good", Dict("Pass"=>false), bn)[true], digits=4) == 0.4179;
    @test expected_utility(agent, "Buy", Dict("Pass"=>true)) ≈ 259 / 0.665 && expected_utility(agent, "Buy", Dict("Pass"=>false)) ≈ 31 / 0.335;
    @test round(259 / 0.665, digits=2) == 389.47 && round(31 / 0.335, digits=2) == 92.54;
    @test first(best_action(agent, Dict("Pass"=>true))) == first(best_action(agent, Dict("Pass"=>false))) == "Buy";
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
    # as in the community answer
    @test now ≈ 0.5 && last(best_action(agent, Dict("E1"=>true))) ≈ 0.5 && both - now ≈ 0.5;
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

# the airport network of the community answer, with the Deaths node summed out: the sites S1, S2, S3 of
# costs 1800, 2300, 2600 (plus 600, 300, 100 with litigation and 200, 300, 1000 with construction),
# P(Deaths = 150 | site, traffic) = r[site] traffic / 100, Noise = n[site] traffic / 100 (thousand
# residents) and U = -(Cost + 10 Deaths + 10 Noise) in millions of dollars; return the action-utility
# table U(site, traffic, litigation, construction) and the joint distribution of the three chance nodes
const ANSWER_SITES = ["S1", "S2", "S3"];

function airport_answer(; traffic=Dict(100=>0.3, 200=>0.5, 300=>0.2), p_litigation=0.3, p_construction=0.2,
                        noise_weight=10, noise_scale=1.0, p_deaths=Dict())
    local base = Dict("S1"=>1800, "S2"=>2300, "S3"=>2600);
    local litigation = Dict("S1"=>600, "S2"=>300, "S3"=>100);
    local construction = Dict("S1"=>200, "S2"=>300, "S3"=>1000);
    local r, n = Dict("S1"=>0.04, "S2"=>0.05, "S3"=>0.06), Dict("S1"=>30, "S2"=>8, "S3"=>1);
    local utility(site, t, lit, con) = -(base[site] + litigation[site] * lit + construction[site] * con +
                                        10 * 150 * get(p_deaths, (site, t), r[site] * t / 100) + noise_weight * noise_scale * n[site] * t / 100);
    local worlds = [((t, lit, con), pt * (lit ? p_litigation : 1 - p_litigation) * (con ? p_construction : 1 - p_construction))
                    for (t, pt) in sort(collect(traffic)) for lit in (true, false) for con in (true, false)];
    return utility, worlds;
end

answer_eu(utility, worlds, site, given=(w -> true)) =
    sum(p * utility(site, w...) for (w, p) in worlds if given(w)) / sum(p for (w, p) in worlds if given(w));

answer_meu(utility, worlds, given=(w -> true)) = maximum(answer_eu(utility, worlds, s, given) for s in ANSWER_SITES);

# the VPI of the chance node at the position index (1 traffic, 2 litigation, 3 construction)
answer_vpi(utility, worlds, index) =
    sum(sum(p for (w, p) in worlds if w[index] == x) * answer_meu(utility, worlds, w -> w[index] == x)
        for x in unique(w[index] for (w, _) in worlds)) - answer_meu(utility, worlds);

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
    # as in the community answer, on its network
    for (kwargs, eus, vpis) in [((;), [-2704, -2744.5, -3020], [37, 50.85, 0]),
                                ((noise_scale=0.5,), [-2419, -2668.5, -3010.5], [0, 0, 0]),
                                ((noise_weight=30,), [-3844, -3048.5, -3058], [46, 39.15, 104.4])]
        local u, worlds = airport_answer(; kwargs...);
        @test all(isapprox(answer_eu(u, worlds, site), eu) for (site, eu) in zip(ANSWER_SITES, eus));
        @test all(isapprox(answer_vpi(u, worlds, index), v, atol=1e-9) for (index, v) in enumerate(vpis));
    end
    local u, worlds = airport_answer();
    @test u("S1", 300, true, true) ≈ -3680;
    @test answer_eu(u, worlds, "S1", w -> w[1] == 300) ≈ -3100 && answer_eu(u, worlds, "S2", w -> w[1] == 300) ≈ -2915;
    # the traffic coefficients a = 15 r + 0.1 n of the table
    for (site, a) in zip(ANSWER_SITES, [3.6, 1.55, 1.0])
        @test u(site, 200, false, false) - u(site, 100, false, false) ≈ -100 * a;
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
    # as in the community answer: the derivatives of MEU = EU(S1) with respect to the CPT entries
    local meu0, h = answer_meu(airport_answer()...), 1e-6;
    local slope(; kwargs...) = (answer_meu(airport_answer(; kwargs...)...) - meu0) / h;
    @test meu0 ≈ -2704;
    @test isapprox(slope(p_litigation=0.3 + h), -600, rtol=1e-5);
    @test isapprox(slope(p_construction=0.2 + h), -200, rtol=1e-5);
    @test isapprox(slope(traffic=Dict(100=>0.3 - h, 200=>0.5, 300=>0.2 + h)), -720, rtol=1e-5);
    @test isapprox(slope(traffic=Dict(100=>0.3 - h, 200=>0.5 + h, 300=>0.2)), -360, rtol=1e-5);
    @test isapprox(slope(traffic=Dict(100=>0.3, 200=>0.5 - h, 300=>0.2 + h)), -360, rtol=1e-5);
    for (t, d) in [(100, -450), (200, -750), (300, -300)]
        @test isapprox(slope(p_deaths=Dict(("S1", t)=>0.04 * t / 100 + h)), d, rtol=1e-5);
        @test isapprox(slope(p_deaths=Dict(("S2", t)=>0.05 * t / 100 + h)), 0, atol=1e-6);
    end
    # how far each entry must move before S2 becomes the best site
    local best(; kwargs...) = (aw = airport_answer(; kwargs...); argmax(s -> answer_eu(aw..., s), ANSWER_SITES));
    @test best(p_litigation=0.434) == "S1" && best(p_litigation=0.436) == "S2";
    @test best(p_deaths=Dict(("S1", 200)=>0.134)) == "S1" && best(p_deaths=Dict(("S1", 200)=>0.135)) == "S2";
    @test best(traffic=Dict(100=>0.202, 200=>0.5, 300=>0.298)) == "S1";
    @test best(traffic=Dict(100=>0.2, 200=>0.5, 300=>0.3)) == "S2";
    @test all(best(p_construction=pc) == "S1" for pc in (0, 0.5, 1));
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

# the root of a continuous function f that changes sign on [a, b], by bisection
function bisect(f, a, b; tolerance=1e-12)
    local fa = f(a);
    while (b - a > tolerance)
        local m = (a + b) / 2;
        if (sign(f(m)) == sign(fa))
            a, fa = m, f(m);
        else
            b = m;
        end
    end
    return (a + b) / 2;
end

# the expected maximum of k independent standard normal variables, the integral of
# x k phi(x) Phi(x)^(k - 1) on [-12, 12] by the trapezoidal rule, with Phi integrated along
function expected_max_normal(k; h=1e-4)
    local xs = collect(-12:h:12);
    local phi = exp.(-xs .^ 2 ./ 2) ./ sqrt(2 * pi);
    local Phi = cumsum(vcat([0.0], (phi[1:(end - 1)] .+ phi[2:end]) .* (h / 2)));
    local integrand = xs .* k .* phi .* Phi .^ (k - 1);
    return sum((integrand[1:(end - 1)] .+ integrand[2:end]) .* (h / 2));
end

@testset "ch16_ex1" begin
    # 16-Making-Simple-Decisions/ex_1
    # at most 5 of 20 calibrated quartile intervals hit
    local p = sum(binomial(20, k) for k in 0:5) / 2^20;
    @test round(p, digits=2) == 0.02;                           # as in the community answer
    @test round(sqrt(20 * 0.5 * 0.5), digits=1) == 2.2;          # as in the community answer
end

@testset "ch16_ex2" begin
    # 16-Making-Simple-Decisions/ex_2
    local e4, e10 = expected_max_normal(4), expected_max_normal(10);
    @test round(e4, digits=2) == 1.03 && round(e10, digits=2) == 1.54;    # as in the community answer
    @test round(e10 - e4, digits=2) == 0.51;                              # as in the community answer
end

@testset "ch16_ex3" begin
    # 16-Making-Simple-Decisions/ex_3
    local e5, e11 = expected_max_normal(5), expected_max_normal(11);
    @test round(e5, digits=2) == 1.16 && round(e11, digits=2) == 1.59;    # as in the community answer
    @test round(e11 - e5, digits=2) == 0.42;                              # as in the community answer
end

@testset "ch16_ex4" begin
    # 16-Making-Simple-Decisions/ex_4
    local a, b = 3.0, 1.0;
    local eu = sum(2.0^-n * (a * log2(2.0^n) + b) for n in 1:199);
    @test isapprox(eu, 2 * a + b) && isapprox(eu, a * log2(4) + b);    # as in the community answer
    # the largest price for the St. Petersburg game with log2 utility and k of wealth
    max_price(k; terms=200) = bisect(c -> sum(2.0^-n * log2(k - c + 2.0^n) for n in 1:(terms - 1)) - log2(k), 0, k + 1.999);
    local table = Dict(1=>2.82, 10=>4.97, 100=>7.79, 1000=>10.95, 10000=>14.24, 10^6=>20.87, 10^9=>30.84);
    for (k, price) in table
        @test round(max_price(k), digits=2) == price;    # as in the community answer
    end
end

@testset "ch16_ex10" begin
    # 16-Making-Simple-Decisions/ex_10
    local emv = 10 / 50 + 1_000_000 / 2_000_000 - 1;
    @test isapprox(emv, -0.3);    # as in the community answer
    # EU(buy) = (1/50) 10 U1 + U_M / 2e6 > U1  <=>  U_M > 1.6e6 U1 (with U1 = U(S_k+1) = 1)
    eu_buy(u_million) = 10 / 50 + u_million / 2_000_000;
    @test isapprox(eu_buy(1_600_000), 1);    # as in the community answer
    @test eu_buy(1_600_001) > 1 > eu_buy(1_000_000);
end

@testset "ch16_ex11" begin
    # 16-Making-Simple-Decisions/ex_11
    local M2 = 10000;
    U(x, R) = (1 - exp(-x / R)) / (1 - exp(-M2 / R));
    # the certainty equivalent 3000 for [0.5, 10000; 0.5, 0]
    local R = bisect(R -> U(3000, R) - 0.5, 100, 1e6, tolerance=1e-9);
    @test round(R, digits=-1) == 5550;    # as in the community answer
    local table = Dict(500=>0.10, 1000=>0.20, 2000=>0.36, 3000=>0.50, 5000=>0.71, 7500=>0.89);
    for (m, p) in table
        @test round(U(m, R), digits=2) == p;    # as in the community answer
    end
end

# (U(sure), EU([p, prize; 1 - p, 0]), certainty equivalent) for U(x) = -exp(-x / R)
function exponential_utility_lottery(R, sure, p, prize)
    U(x) = -exp(-x / R);
    local eu = p * U(prize) + (1 - p) * U(0);
    return U(sure), eu, -R * log(-eu);
end

# R at which 100 for sure ~ [0.5, 500; 0.5, 0] with U(x) = -exp(-x / R)
indifference_R() = bisect(R -> -exp(-100 / R) + 0.5 * exp(-500 / R) + 0.5, 10, 10000);

@testset "ch16_ex14" begin
    # 16-Making-Simple-Decisions/ex_14
    local sure, lottery, ce = exponential_utility_lottery(500, 500, 0.6, 5000);
    @test round(sure, digits=4) == -0.3679 && round(lottery, digits=4) == -0.4000;    # as in the community answer
    @test sure > lottery && round(ce) == 458;                                         # as in the community answer
    local R = indifference_R();
    @test round(R, digits=2) == 152.38 && round(exp(-100 / R), digits=4) == 0.5188;   # as in the community answer
end

@testset "ch16_ex15" begin
    # 16-Making-Simple-Decisions/ex_15
    local sure, lottery, ce = exponential_utility_lottery(400, 400, 0.6, 5000);
    @test round(sure, digits=4) == -0.3679 && round(lottery, digits=4) == -0.4000;    # as in the community answer
    @test sure > lottery && round(ce) == 367;                                         # as in the community answer
    @test round(indifference_R()) == 152;                                             # as in the community answer
end

@testset "ch16_ex16" begin
    # 16-Making-Simple-Decisions/ex_16
    local game1, game2 = [(0.5, 100), (0.5, 0)], [(0.25, 100), (0.5, 50), (0.25, 0)];
    mean(g) = sum(p * x for (p, x) in g);
    var(g) = sum(p * (x - mean(g))^2 for (p, x) in g);
    @test mean(game1) == mean(game2) == 50;                  # as in the community answer
    @test var(game1) == 2500 && var(game2) == 1250;           # as in the community answer
    eu(g, U) = sum(p * U(x) for (p, x) in g);
    for U in (sqrt, (x -> log(1 + x)))    # risk averse: game 2 preferred
        @test eu(game2, U) > eu(game1, U);
    end
    @test eu(game2, x -> x * x) < eu(game1, x -> x * x);     # risk seeking: game 1 preferred
end

@testset "ch16_ex17" begin
    # 16-Making-Simple-Decisions/ex_17
    local g = Dict((0, 0)=>0, (0, 1)=>1, (1, 1)=>2, (1, 0)=>3);
    V(x) = 4 * x[1] + g[(x[2], x[3])];
    local outcomes = [(a, b, c) for a in 0:1 for b in 0:1 for c in 0:1];
    @test sort(outcomes, by=V) == [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
                                    (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)];    # as in the community answer
    # is the order of the outcomes differing only on the pair the same for every value of the third?
    function preferentially_independent(pair)
        local (i, j), k = pair, 6 - sum(pair);
        function order(z)
            function outcome(a, b)
                local x = zeros(Int64, 3);
                x[i], x[j], x[k] = a, b, z;
                return Tuple(x);
            end
            return sort([(a, b) for a in 0:1 for b in 0:1], by=(ab -> V(outcome(ab...))));
        end
        return order(0) == order(1);
    end
    @test preferentially_independent((1, 2)) && preferentially_independent((2, 3));    # as in the community answer
    @test !preferentially_independent((1, 3));                                       # as in the community answer
end
