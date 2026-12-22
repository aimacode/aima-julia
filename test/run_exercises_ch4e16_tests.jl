using Test;

using Random;

using aima;

# Exercises new in the 4th edition, chapter 16 (Making Simple Decisions), by the ids of
# aima-exercises

close_to(x, y; tol=1e-9) = abs(x - y) <= tol;

# a decision network: the Bayesian network, the actions and the utility of the action and of the
# values of the utility parents, with the given evidence; no variable is observable
decision_network(bn, actions, utility, parents; evidence=Dict()) =
    InformationGatheringAgentProgram(bn, actions, utility, parents, String[], v -> 1, initial_evidence=evidence);

meu(dn, evidence=Dict()) = last(best_action(dn, evidence));

@testset "ch4e16_ex5" begin
    # 4e/16/188-VALE
    local payoff = Dict((true, true)=>-100, (true, false)=>10, (false, true)=>0, (false, false)=>0);
    local bn = BayesianNetwork([("R", "", 0.1), ("S", "R", Dict(true=>0.7, false=>0.2))]);
    local cookie = decision_network(bn, [true, false], (a, s) -> payoff[(a, s["R"])], ["R"]);
    # (a), (b) the expectimax tree: the chance nodes average the leaves with P(R)
    for a in (true, false)
        @test close_to(expected_utility(cookie, a, Dict()),
                        sum(enumeration_ask("R", Dict(), bn)[r] * payoff[(a, r)] for r in (true, false)));
    end
    @test meu(cookie) == maximum(expected_utility(cookie, a, Dict()) for a in (true, false));
    # (c)-(e) the posterior by Bayes' rule, and the VPI from the MEU after each reading
    local S = variable_node(bn, "S");
    for s in (true, false)
        local p = enumeration_ask("R", Dict("S"=>s), bn)[true];
        @test close_to(p, probability(S, s, Dict("R"=>true)) * 0.1 /
                            sum(probability(S, s, Dict("R"=>r)) * (r ? 0.1 : 0.9) for r in (true, false)));
    end
    local value = sum(enumeration_ask("S", Dict(), bn)[s] * meu(cookie, Dict("S"=>s)) for s in (true, false)) - meu(cookie);
    @test close_to(vpi(cookie, "S"), value) && value >= 0;
    # observing R itself is worth at least as much as smelling
    @test vpi(cookie, "R") >= vpi(cookie, "S");
end

# the expected cost of digging the sites in order until the treasure is found
function expected_cost(order, p, c)
    local total, left = 0.0, 1.0;
    for j in order
        total = total + left * c[j];
        left = left - p[j];
    end
    return total;
end

# all the permutations of v
permutations_of(v) = (length(v) <= 1) ? [collect(v)] :
    [vcat([v[i]], rest) for i in 1:length(v) for rest in permutations_of(vcat(v[1:(i - 1)], v[(i + 1):end]))];

@testset "ch4e16_ex6" begin
    # 4e/16/HUNT
    local rng = MersenneTwister(6);
    for _ in 1:30
        local n = 5;
        local weights = rand(rng, n);
        local p = weights ./ sum(weights);
        local c = 1 .+ 9 .* rand(rng, n);
        local best = minimum(expected_cost(order, p, c) for order in permutations_of(collect(1:n)));
        # the order of the treasure-hunt algorithm, by P(E_j) / C(E_j), is optimal
        local ratio = sort(collect(1:n), by=j -> -p[j] / c[j]);
        @test close_to(expected_cost(ratio, p, c), best);
    end
end

@testset "ch4e16_ex7" begin
    # 4e/16/188-DSEP
    local rng = MersenneTwister(7);
    local cpt(parents) = isempty(parents) ? 0.1 + 0.8 * rand(rng) :
        Dict(((length(k) > 1) ? k : k[1])=>0.1 + 0.8 * rand(rng) for k in Iterators.product(ntuple(_ -> (true, false), length(parents))...));
    local table = Dict(k=>-10 + 20 * rand(rng) for k in Iterators.product((true, false), (true, false), (true, false)));
    local bn = BayesianNetwork([("A", "", cpt("")), ("B", "A", cpt("A")), ("C", "A", cpt("A")), ("D", "", cpt("")),
                                ("E", "A D", cpt("AD"))]);
    local utility(a, s) = table[(a, s["B"], s["C"])];
    local parents = ["B", "C"];
    # the nodes d-separated from the parents of U have VPI 0
    for (X, given) in (("D", Dict()), ("E", Dict("A"=>true)), ("A", Dict("B"=>true, "C"=>false)))
        @test d_separated(bn, X, [p for p in parents if !haskey(given, p)], collect(keys(given)));
        @test close_to(vpi(decision_network(bn, [true, false], utility, parents, evidence=given), X), 0);
    end
    # (b) with a constant utility every VPI is 0
    local flat = decision_network(bn, [true, false], (a, s) -> 0, parents);
    @test all(close_to(vpi(flat, X), 0) for X in ("A", "B", "C", "D", "E"));
end

# By enumeration over the door of the car (my first choice is door 0, and Monty opens k goat doors
# among the others, uniformly), the expected utilities of keeping and of switching to a uniformly
# chosen closed door, with car 1000 and goat 10.
function monty(n, k)
    local keep, switch = 0 // 1, 0 // 1;
    for car in 0:(n - 1)
        local goats = [d for d in 1:(n - 1) if d != car];
        local opened = aima.combinations(goats, k);
        for doors in opened
            local weight = (1 // n) / length(opened);
            local closed = [d for d in 1:(n - 1) if !(d in doors)];
            keep = keep + weight * ((car == 0) ? 1000 : 10);
            switch = switch + weight * sum(((d == car) ? 1000 : 10) // length(closed) for d in closed);
        end
    end
    return keep, switch;
end

# the expected utility of opening d more doors and keeping the best one seen
second_doors(n, d) = sum((1 // n) * ((car <= d) ? 1000 : 10) for car in 0:(n - 1));

@testset "ch4e16_ex9" begin
    # 4e/16/188-MONT
    local n, k = 6, 2;
    local no_offer = sum(((car == 0) ? 1000 : 10) // n for car in 0:(n - 1));
    local keep, switch = monty(n, k);
    # (b) keeping is worth what it was worth without the offer, and switching more
    @test keep == no_offer && switch > keep;
    # (c) the value of the information is that of the best action after it
    @test max(keep, switch) - no_offer > 0;
    # (d), (e) each door opened adds the same value, so its total grows linearly in d
    local gains = [second_doors(n, d) - second_doors(n, d - 1) for d in 1:(n - 1)];
    @test length(Set(gains)) == 1;
    # and the largest d worth its price d^3 is the one where the cube passes the value
    local worth = [d for d in 0:(n - 1) if d * gains[1] >= d^3];
    @test all(d * gains[1] < d^3 for d in (maximum(worth) + 1):(n - 1));
    @test isapprox(Float64(gains[1]), Float64(second_doors(n, 1) - no_offer));
end
