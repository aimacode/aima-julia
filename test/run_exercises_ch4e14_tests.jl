using Test;

using Random;

using LinearAlgebra;

using Statistics;

using aima;

# Exercises new in the 4th edition, chapter 14 (Probabilistic Reasoning over Time), by the ids of
# aima-exercises

close_to(x, y; tol=1e-9) = abs(x - y) <= tol;

const TF = (true, false);

# a random CPT for a boolean node with the given number of parents
function boolean_cpt(rng, parents::Int64)
    (parents == 0) && return 0.1 + 0.8 * rand(rng);
    (parents == 1) && return Dict(true=>0.1 + 0.8 * rand(rng), false=>0.1 + 0.8 * rand(rng));
    return Dict(k=>0.1 + 0.8 * rand(rng) for k in vec(collect(Iterators.product(ntuple(_ -> TF, parents)...))));
end

evidence_of(observations) = Dict(string(var, "_", t)=>v for (t, obs) in enumerate(observations) for (var, v) in obs);

bern(p, v) = v ? p : 1 - p;

# the rows of a matrix given as a vector of rows
as_matrix(rows) = permutedims(hcat(rows...));

@testset "ch4e14_ex1" begin
    # 4e/14/OBJT
    local p, q = 0.6, 0.3;
    local chain = HiddenMarkovModel([[p, 1 - p, 0], [0, q, 1 - q], [0, 0, 1]], Dict(nothing=>[1, 1, 1]), [1, 0, 0]);
    # the distribution at time n, by forward steps with no evidence
    local belief = [1.0, 0.0, 0.0];
    local beliefs = [copy(belief)];
    for n in 1:7
        belief = forward(chain, belief, nothing);
        push!(beliefs, collect(belief));
    end
    @test all(close_to(sum(b), 1) for b in beliefs);
    # they are the powers of the transition matrix
    local M = Float64.(as_matrix(chain.transition_model));
    for (n, b) in enumerate(beliefs)
        @test isapprox((M^(n - 1))[1, :], b);
    end
    # the first passages: make the target absorbing, and the probability of first reaching it at
    # time n is the increase of the probability of being there
    for target in (2, 3)
        local absorbing = copy(M);
        absorbing[target, :] = Matrix{Float64}(I, 3, 3)[target, :];
        if (target == 3)
            absorbing[2, :] = M[2, :];
        end
        local reached = [(absorbing^n)[1, target] for n in 0:29];
        local passages = [b - a for (a, b) in zip(reached, reached[2:end])];
        @test all(f >= 0 for f in passages) && close_to(sum(passages), 1, tol=1e-6);
    end
    # the state is A only at the start, so A is left at most once and never re-entered
    @test all(b[1] >= c[1] for (b, c) in zip(beliefs, beliefs[2:end]));
    @test all(b[3] <= c[3] for (b, c) in zip(beliefs, beliefs[2:end]));
end

@testset "ch4e14_ex2" begin
    # 4e/14/STAD
    local chain = HiddenMarkovModel([[0.25, 0.75, 0], [0.75, 0, 0.25], [0, 0.5, 0.5]], Dict(nothing=>[1, 1, 1]));
    local belief = [1.0, 0.0, 0.0];
    for _ in 1:200
        belief = forward(chain, belief, nothing);
    end
    # as in the authors' answer
    @test isapprox(belief, [0.4, 0.4, 0.2]);
    @test isapprox(vec(permutedims(belief) * as_matrix(chain.transition_model)), belief);
end

umbrella() = DynamicBayesianNetwork([("R", "", 0.5)], [("R", "R_prev", Dict(true=>0.7, false=>0.3))],
                                    [("U", "R", Dict(true=>0.9, false=>0.2))]);

@testset "ch4e14_ex3" begin
    # 4e/14/LIKL
    local hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]]);
    local dbn = umbrella();
    for ev in ([true], [true, true], [true, false, true], [false, false, true, true])
        # the unnormalized forward message gives P(e_1:t), as enumeration on the unrolled net
        local net = unroll(dbn, length(ev));
        local e = evidence_of([Dict("U"=>u) for u in ev]);
        local likelihood = 1.0;
        for t in 1:length(ev)
            local prefix = Dict(k=>v for (k, v) in e if parse(Int64, split(k, "_")[2]) < t);
            likelihood = likelihood * enumeration_ask(string("U_", t), prefix, net)[ev[t]];
        end
        @test close_to(forward_likelihood(hmm, ev), likelihood);
        # and its normalization is the filtering message of forward
        local message = Float64.(hmm.prior);
        for u in ev
            message = aima.sensor_distribution(hmm, u) .* vec(permutedims(message) * as_matrix(hmm.transition_model));
        end
        local belief = hmm.prior;
        for u in ev
            belief = forward(hmm, belief, u);
        end
        @test isapprox(message ./ sum(message), belief);
    end
end

const PAIRS = vec([(a, b) for b in TF, a in TF]);      # (true, true), (true, false), (false, true), (false, false)

# Filtering over the pairs (X, Z), each step a forward step of an HMM whose transition (built from
# the CPTs, and given the previous evidence) and sensor are the arguments.
function pair_filter(observations, prior, transition, sensor; previous=nothing)
    local belief = prior;
    for e in observations
        local hmm = HiddenMarkovModel([[transition(a, b, previous) for b in PAIRS] for a in PAIRS],
                                    Dict(e=>[sensor(e, b) for b in PAIRS]));
        belief = forward(hmm, belief, e);
        previous = e;
    end
    return Dict(zip(PAIRS, belief));
end

@testset "ch4e14_ex5" begin
    # 4e/14/ELPS
    local rng = MersenneTwister(5);
    local observations = [true, false, false, true];
    # (i) X_t depends on X_t-1 and Z_t-1, Z_t on nothing, E_t on X_t and Z_t
    local px, pz, pe = boolean_cpt(rng, 2), boolean_cpt(rng, 0), boolean_cpt(rng, 2);
    local first_dbn = DynamicBayesianNetwork([("X", "", 0.5), ("Z", "", pz)],
                                            [("X", "X_prev Z_prev", px), ("Z", "", pz)], [("E", "X Z", pe)]);
    local transition_i(a, b, previous) = bern(px[a], b[1]) * bern(pz, b[2]);
    # (ii) Z_t depends on E_t-1, X_t on X_t-1 and Z_t, E_t on X_t and Z_t
    local qz, qx, qe = boolean_cpt(rng, 1), boolean_cpt(rng, 2), boolean_cpt(rng, 2);
    local qz0 = 0.1 + 0.8 * rand(rng);
    local second_dbn = DynamicBayesianNetwork([("Z", "", qz0), ("X", "Z", boolean_cpt(rng, 1)), ("E", "X Z", qe)],
                                            [("Z", "E_prev", qz), ("X", "X_prev Z", qx)], [("E", "X Z", qe)]);
    local transition_ii(a, b, previous) = bern(qz[previous], b[2]) * bern(qx[(a[1], b[2])], b[1]);
    for (dbn, transition, sensor_cpt, e0) in ((first_dbn, transition_i, pe, nothing), (second_dbn, transition_ii, qe, true))
        local net = unroll(dbn, length(observations));
        local e = evidence_of([Dict("E"=>v) for v in observations]);
        if (e0 !== nothing)
            e["E_0"] = e0;
        end
        # the prior belief over the pair at slice 0, by enumeration
        local given0 = (e0 !== nothing) ? Dict("E_0"=>e0) : Dict();
        local slice0 = unroll(dbn, 0);
        local prior = [enumeration_ask("X_0", merge(given0, Dict("Z_0"=>b)), slice0)[a] * enumeration_ask("Z_0", given0, slice0)[b]
                        for (a, b) in PAIRS];
        local steps = length(observations);
        local belief = pair_filter(observations, prior, transition, (v, b) -> bern(sensor_cpt[b], v), previous=e0);
        # the filtered beliefs over the pair agree with enumeration on the unrolled net
        for ((a, b), p) in belief
            local exact = enumeration_ask(string("X_", steps), merge(e, Dict(string("Z_", steps)=>b)), net)[a] *
                            enumeration_ask(string("Z_", steps), e, net)[b];
            @test close_to(p, exact);
        end
        @test close_to(sum(values(belief)), 1);
    end
end

@testset "ch4e14_ex6" begin
    # 4e/14/TRFC
    local rng = MersenneTwister(6);
    local px, ps, pg = boolean_cpt(rng, 1), boolean_cpt(rng, 2), boolean_cpt(rng, 1);
    local dbn = DynamicBayesianNetwork([("X", "", 0.5)], [("X", "X_prev", px)], [("S", "X_prev X", ps), ("G", "X", pg)]);
    local observations = [Dict("S"=>true, "G"=>false), Dict("S"=>false, "G"=>false), Dict("S"=>true, "G"=>true)];
    # (a) the forward update of the authors' answer, normalized, agrees with enumeration
    local belief = Dict(true=>0.5, false=>0.5);
    for (t, obs) in enumerate(observations)
        local update = Dict(x=>sum(bern(ps[(y, x)], obs["S"]) * bern(pg[x], obs["G"]) * bern(px[y], x) * belief[y] for y in TF)
                            for x in TF);
        belief = Dict(x=>v / sum(values(update)) for (x, v) in update);
        local exact = enumeration_ask(string("X_", t), evidence_of(observations[1:t]), unroll(dbn, t));
        @test close_to(belief[true], exact[true]);
    end
    # (b) the Viterbi update of the authors' answer gives the most likely sequence
    local steps = length(observations);
    local m = Dict(x=>0.5 for x in TF);
    local back = [];
    for obs in observations
        local best = Dict(x=>aima.argmax(collect(TF), y -> bern(ps[(y, x)], obs["S"]) * bern(px[y], x) * m[y]) for x in TF);
        m = Dict(x=>bern(ps[(best[x], x)], obs["S"]) * bern(pg[x], obs["G"]) * bern(px[best[x]], x) * m[best[x]] for x in TF);
        push!(back, best);
    end
    local path = [aima.argmax(collect(TF), x -> m[x])];
    for best in reverse(back[2:end])
        pushfirst!(path, best[path[1]]);
    end
    local net = unroll(dbn, steps);
    local e = evidence_of(observations);
    local function joint(xs)
        local world = merge(e, Dict(string("X_", t - 1)=>x for (t, x) in enumerate(xs)));
        return prod(probability(n, world[n.variable], world) for n in net.nodes);
    end
    local brute = aima.argmax(vec(collect(Iterators.product(ntuple(_ -> TF, steps + 1)...))), joint);
    @test Tuple(path) == brute[2:end];
end

# draw N of the items with replacement, with the probabilities of the weights
function resample(rng, items, weights, N)
    local cumulative = cumsum(weights);
    return [items[min(searchsortedfirst(cumulative, rand(rng) * cumulative[end]), length(items))] for _ in 1:N];
end

# the net of the figure over slices 1..steps, with two policies and two states
function policy_net(steps, rng)
    local specs = Any[("Pi", "", 0.2 + 0.6 * rand(rng)), ("S_1", "", 0.2 + 0.6 * rand(rng))];
    local pa = boolean_cpt(rng, 2);
    local ps = boolean_cpt(rng, 2);
    for t in 1:steps
        if (t > 1)
            push!(specs, (string("S_", t), string("S_", t - 1, " A_", t - 1), ps));
        end
        push!(specs, (string("A_", t), string("Pi S_", t), pa));
    end
    return BayesianNetwork(specs), pa, ps;
end

@testset "ch4e14_ex12" begin
    # 4e/14/PFDP
    local rng = MersenneTwister(12);
    local net, pa, ps = policy_net(5, rng);
    # (a) the three sets of the authors' answer make S_4 independent of S_2, S_3 alone not
    local acts = ["A_1", "A_2", "A_3"];
    for given in (vcat(["S_3"], acts), ["Pi", "S_3"], vcat(["Pi", "S_3"], acts))
        @test d_separated(net, "S_4", "S_2", given);
    end
    @test !d_separated(net, "S_4", "S_2", ["S_3"]);
    local a = [true, false, false, true, true];
    # P(Pi, S_t | a_1:t) by enumeration
    local function exact(t)
        local e = Dict(string("A_", i)=>a[i] for i in 1:t);
        local slice(v) = occursin("_", v) ? parse(Int64, split(v, "_")[2]) : 0;
        local sub = BayesianNetwork([(n.variable, n.parents, n.cpt) for n in net.nodes if slice(n.variable) <= t]);
        return Dict((p, s)=>enumeration_ask("Pi", merge(e, Dict(string("S_", t)=>s)), sub)[p] *
                            enumeration_ask(string("S_", t), e, sub)[s] for p in TF for s in TF);
    end
    # (b) the recursion of the authors' answer
    local message = exact(1);
    for t in 2:5
        local update = Dict((p, s)=>sum(message[(p, y)] * bern(pa[(p, s)], a[t]) * bern(ps[(y, a[t - 1])], s) for y in TF)
                            for p in TF for s in TF);
        message = Dict(k=>v / sum(values(update)) for (k, v) in update);
        local target = exact(t);
        @test all(close_to(message[k], target[k]) for k in keys(message));
    end
    # (c) the adapted particle filter of the authors' answer comes close to it
    local sampler = MersenneTwister(120);
    local prior_pi, prior_s = variable_node(net, "Pi").cpt[()], variable_node(net, "S_1").cpt[()];
    local N = 20000;
    local particles = [(rand(sampler) < prior_pi, rand(sampler) < prior_s) for _ in 1:N];
    particles = resample(sampler, particles, [bern(pa[(p, s)], a[1]) for (p, s) in particles], N);
    for t in 2:5
        particles = [(p, rand(sampler) < ps[(s, a[t - 1])]) for (p, s) in particles];
        particles = resample(sampler, particles, [bern(pa[(p, s)], a[t]) for (p, s) in particles], N);
    end
    local estimate = count(first, particles) / N;
    @test abs(estimate - (message[(true, true)] + message[(true, false)])) < 0.02;
end

@testset "ch4e14_ex13" begin
    # 4e/14/BATT
    # a linear-Gaussian version of the battery: the state is (Battery, 1), the battery drains at
    # the rate r, and the meter reads it with standard deviation 0.1
    local r, drift, noise = 0.01, 0.005, 0.1;
    local kf = KalmanFilter([1 -r; 0 1], [1 0], [drift^2 0; 0 0], fill(noise^2, 1, 1));
    local rng = MersenneTwister(13);
    local level = 1.0;
    local levels, readings = Float64[], Float64[];
    for _ in 1:60
        level = max(level - r + drift * randn(rng), 0);
        push!(levels, level);
        push!(readings, level + noise * randn(rng));
    end
    local estimates = kalman_filter(kf, [0.9, 1], [0.05 0; 0 0], readings);
    local filtered = [first(mean) for (mean, cov) in estimates];
    # the filter tracks the level better than the meter alone, and its variance shrinks
    @test mean(abs.(filtered .- levels)[11:end]) < mean(abs.(readings .- levels)[11:end]) / 2;
    @test estimates[end][2][1, 1] < estimates[1][2][1, 1];
end

@testset "ch4e14_ex16" begin
    # 4e/14/DRGT
    # the CPTs read from the state diagrams
    local drought = Dict(true=>0.9, false=>0.1);
    local rain = Dict((true, true)=>0.2, (true, false)=>0.1, (false, true)=>0.4, (false, false)=>0.2);     # P(+r_t | d_t, r_t-1)
    local dbn = DynamicBayesianNetwork([("D", "", 0.5), ("R", "", 0.5)], [("D", "D_prev", drought), ("R", "D R_prev", rain)], []);
    local rains = [true, false, false, true];
    local t = length(rains);
    local e = Dict(string("R_", i)=>v for (i, v) in enumerate(rains));
    # the two prediction steps, from the filtered drought, agree with enumeration
    local pd = enumeration_ask(string("D_", t), e, unroll(dbn, t));
    local net = unroll(dbn, t + 1);
    local p_next = Dict(d=>sum(enumeration_ask(string("D_", t + 1), Dict(string("D_", t)=>y), net)[d] * pd[y] for y in TF) for d in TF);
    @test close_to(p_next[true], enumeration_ask(string("D_", t + 1), e, net)[true]);
    local r_next = sum(p_next[d] * enumeration_ask(string("R_", t + 1), Dict(string("D_", t + 1)=>d, string("R_", t)=>rains[end]), net)[true]
                    for d in TF);
    @test close_to(r_next, enumeration_ask(string("R_", t + 1), e, net)[true]);
    @test close_to(r_next, elimination_ask(string("R_", t + 1), e, net)[true]);
end
