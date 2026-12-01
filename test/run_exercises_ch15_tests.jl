using Test;
using Random;

using aima;

# Exercises of chapter 15 (Probabilistic Reasoning over Time) of aima-exercises

umbrella_hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]]);

umbrella_dbn = DynamicBayesianNetwork([("Rain", "", 0.5)],
                                    [("Rain", "Rain_prev", Dict(true=>0.7, false=>0.3))],
                                    [("Umbrella", "Rain", Dict(true=>0.9, false=>0.2))]);

# the fixed point in [0, 1] of the filtering map of a boolean state that stays true with probability
# 'stay' and becomes true with probability 'become', with the likelihoods of the repeated evidence
# 'like_true' and 'like_false': the root of a quadratic equation
function filtering_fixed_point(stay, become, like_true, like_false)
    local alpha, beta = become, stay - become;
    local a = (like_true - like_false) * beta;
    local b = like_false + (like_true - like_false) * alpha - like_true * beta;
    local c = -like_true * alpha;
    local roots = ((-b + sqrt(b^2 - 4 * a * c)) / (2 * a), (-b - sqrt(b^2 - 4 * a * c)) / (2 * a));
    return first(r for r in roots if (0 <= r <= 1));
end

# 15-Probabilistic-Reasoning-Over-Time/ex_2
@testset "ch15_ex2" begin
    local p = [0.5, 0.5];
    local rain = Float64[];
    for _ in 1:30
        p = forward(umbrella_hmm, p, true);
        push!(rain, p[1]);
    end
    @test all(rain[k + 1] > rain[k] for k in 1:5);
    @test all(rain[k + 1] >= rain[k] - 1e-12 for k in 1:29);
    local fixed = filtering_fixed_point(0.7, 0.3, 0.9, 0.2);
    @test isapprox(last(rain), fixed, atol=1e-9);
    @test isapprox(forward(umbrella_hmm, [fixed, 1 - fixed], true)[1], fixed);
    # forecasting from two umbrellas: the prediction converges to 1/2
    local f = forward(umbrella_hmm, forward(umbrella_hmm, [0.5, 0.5], true), true);
    local distances = Float64[];
    for k in 1:20
        f = f[1] .* umbrella_hmm.transition_model[1] .+ f[2] .* umbrella_hmm.transition_model[2];
        push!(distances, abs(f[1] - 0.5));
    end
    @test all(distances[k + 1] < distances[k] for k in 1:19);
    @test distances[20] < 1e-6;
end

# P(X_k | e_1:t) for k = lo, ..., hi given the forward message before lo and the backward message after hi
function divide_and_conquer_smoothing!(out, hmm, ev, f, b, lo, hi)
    if (lo == hi)
        out[lo] = aima.normalize_probability_distribution(forward(hmm, f, ev[lo]) .* b);
        return out;
    end
    local mid = (lo + hi) ÷ 2;
    local f_mid = f;
    for k in lo:mid
        f_mid = forward(hmm, f_mid, ev[k]);
    end
    local b_mid = b;
    for k in hi:-1:(mid + 1)
        b_mid = backward(hmm, b_mid, ev[k]);
    end
    divide_and_conquer_smoothing!(out, hmm, ev, f, b_mid, lo, mid);
    divide_and_conquer_smoothing!(out, hmm, ev, f_mid, b, mid + 1, hi);
    return out;
end

# 15-Probabilistic-Reasoning-Over-Time/ex_3
@testset "ch15_ex3" begin
    local rng = MersenneTwister(15);
    for t in (1, 2, 5, 8, 13)
        local ev = rand(rng, Bool, t);
        local smoothed = divide_and_conquer_smoothing!(Vector{Any}(undef, t), umbrella_hmm, ev, [0.5, 0.5], [1.0, 1.0], 1, t);
        local reference = forward_backward(umbrella_hmm, ev, [0.5, 0.5]);
        @test all(isapprox(smoothed[k], reference[k + 1], atol=1e-9) for k in 1:t);
    end
end

# 15-Probabilistic-Reasoning-Over-Time/ex_5
@testset "ch15_ex5" begin
    for ev in ([true], [true, true], [true, false, true], [false, false, true, true])
        # the unnormalized forward message l_t = O_t T' l_{t-1} sums to the likelihood P(e_1:t)
        local l = umbrella_hmm.prior;
        for e in ev
            local prediction = l[1] .* umbrella_hmm.transition_model[1] .+ l[2] .* umbrella_hmm.transition_model[2];
            l = sensor_distribution(umbrella_hmm, e) .* prediction;
        end
        local network = unroll(umbrella_dbn, length(ev));
        local evidence = Dict(string("Umbrella_", t) => e for (t, e) in enumerate(ev));
        @test isapprox(sum(l), aima.enumerate_all(network.variables, evidence, network));
    end
end

# 15-Probabilistic-Reasoning-Over-Time/ex_14
@testset "ch15_ex14" begin
    for (sx, sz) in ((1.0, 1.0), (2.0, 1.0), (0.1, 5.0), (4.0, 0.5))
        local estimates = kalman_filter(KalmanFilter(1, 1, sx, sz), 0, 1.0, zeros(200));
        local variances = [cov[1, 1] for (mean, cov) in estimates];
        # the fixed point solves sigma^4 + sx sigma^2 - sx sz = 0
        local fixed = (-sx + sqrt(sx^2 + 4 * sx * sz)) / 2;
        @test isapprox(last(variances), fixed, atol=1e-9);
        @test isapprox(fixed^2 + sx * fixed - sx * sz, 0.0, atol=1e-12);
        @test isapprox((fixed + sx) * sz / (fixed + sx + sz), fixed);
    end
end

# the sleep DBN: EnoughSleep with the evidence RedEyes and SleepInClass
sleep_dbn(prior, stay, become) = DynamicBayesianNetwork([("EnoughSleep", "", prior)],
                                                    [("EnoughSleep", "EnoughSleep_prev", Dict(true=>stay, false=>become))],
                                                    [("RedEyes", "EnoughSleep", Dict(true=>0.2, false=>0.7)),
                                                    ("SleepInClass", "EnoughSleep", Dict(true=>0.1, false=>0.3))]);

# filtering by the HMM whose single observation takes the four values (RedEyes, SleepInClass)
function four_symbol_filter(prior, stay, become, evidence)
    local T = [stay 1 - stay; become 1 - become];
    local p_r, p_s = [0.2, 0.7], [0.1, 0.3];
    local O(r, s) = (r ? p_r : 1 .- p_r) .* (s ? p_s : 1 .- p_s);
    local f = [prior, 1 - prior];
    local filtered = Float64[];
    for (r, s) in evidence
        f = O(r, s) .* vec(transpose(f) * T);
        f = f ./ sum(f);
        push!(filtered, f[1]);
    end
    return filtered;
end

function check_sleep(prior, stay, become)
    local dbn = sleep_dbn(prior, stay, become);
    local observations = [(false, false), (true, false), (true, true), (false, true), (true, true)];
    local hmm_filtered = four_symbol_filter(prior, stay, become, observations);
    for t in 1:length(observations)
        local evidence = [Dict("RedEyes"=>r, "SleepInClass"=>s) for (r, s) in observations[1:t]];
        @test isapprox(filter(dbn, evidence, "EnoughSleep")[true], hmm_filtered[t]);
    end
end

# 15-Probabilistic-Reasoning-Over-Time/ex_15
@testset "ch15_ex15" begin
    check_sleep(0.7, 0.8, 0.3);
end

# 15-Probabilistic-Reasoning-Over-Time/ex_16
@testset "ch15_ex16" begin
    check_sleep(0.6, 0.8, 0.2);
end

# 15-Probabilistic-Reasoning-Over-Time/ex_17
@testset "ch15_ex17" begin
    local dbn = sleep_dbn(0.7, 0.8, 0.3);
    local evidence = [Dict("RedEyes"=>false, "SleepInClass"=>false), Dict("RedEyes"=>true, "SleepInClass"=>false),
                    Dict("RedEyes"=>true, "SleepInClass"=>true)];
    local filtered = Float64[];
    for t in 1:3
        local by_elimination = filter(dbn, evidence[1:t], "EnoughSleep")[true];
        @test isapprox(by_elimination, filter(dbn, evidence[1:t], "EnoughSleep", infer=enumeration_ask)[true]);
        push!(filtered, by_elimination);
    end
    # smoothing queries the earlier slices of the network unrolled to t = 3
    local network = unroll(dbn, 3);
    local e = Dict(string(v, "_", t) => x for (t, obs) in enumerate(evidence) for (v, x) in obs);
    local smoothed = [elimination_ask(string("EnoughSleep_", t), e, network)[true] for t in 1:3];
    @test all(isapprox(smoothed[t], enumeration_ask(string("EnoughSleep_", t), e, network)[true]) for t in 1:3);
    @test isapprox(smoothed[3], filtered[3]);
    # the later signs of too little sleep lower the earlier estimates
    @test smoothed[1] < filtered[1] && smoothed[2] < filtered[2];
end

# 15-Probabilistic-Reasoning-Over-Time/ex_18
@testset "ch15_ex18" begin
    local dbn = sleep_dbn(0.7, 0.8, 0.3);
    local tired = Dict("RedEyes"=>true, "SleepInClass"=>true);
    local filtered = [filter(dbn, fill(tired, t), "EnoughSleep")[true] for t in 1:12];
    @test all(filtered[k + 1] <= filtered[k] + 1e-12 for k in 1:11);
    @test abs(filtered[12] - filtered[11]) < 1e-6;
    local fixed = filtering_fixed_point(0.8, 0.3, 0.2 * 0.1, 0.7 * 0.3);
    @test isapprox(filtered[12], fixed, atol=1e-6);
    @test fixed > 0;
end

# The matrix form of an HMM with any number of states and evidence symbols:
# A[i, j] = P(X_t+1 = j | X_t = i), B[i, o] = P(E_t = o | X_t = i), the prior on X_0.

function hmm_filtering(A::AbstractMatrix, B::AbstractMatrix, prior::AbstractVector, observations::AbstractVector)
    local f = Float64.(prior);
    local out = Vector{Float64}[];
    for o in observations
        f = B[:, o] .* (A' * f);
        f = f ./ sum(f);
        push!(out, f);
    end
    return out;
end

function hmm_smoothing(A::AbstractMatrix, B::AbstractMatrix, prior::AbstractVector, observations::AbstractVector)
    local forward_messages = vcat([Float64.(prior)], hmm_filtering(A, B, prior, observations));
    local b, smoothed = ones(length(prior)), Vector{Float64}[];
    for t in length(observations):-1:1
        local s = forward_messages[t + 1] .* b;
        pushfirst!(smoothed, s ./ sum(s));
        b = A * (B[:, observations[t]] .* b);
    end
    return smoothed;
end

function viterbi_path(A::AbstractMatrix, B::AbstractMatrix, prior::AbstractVector, observations::AbstractVector)
    local logA, logB = log.(A), log.(B);
    local m = log.(A' * Float64.(prior)) .+ logB[:, observations[1]];
    local pointers = Vector{Int64}[];
    for o in observations[2:end]
        local scores = m .+ logA;
        push!(pointers, [argmax(scores[:, j]) for j in 1:size(A, 2)]);
        m = [maximum(scores[:, j]) for j in 1:size(A, 2)] .+ logB[:, o];
    end
    local path = [argmax(m)];
    for p in reverse(pointers)
        pushfirst!(path, p[path[1]]);
    end
    return path;
end

function path_probability(A::AbstractMatrix, B::AbstractMatrix, prior::AbstractVector, observations::AbstractVector, path::AbstractVector)
    local p = (A' * Float64.(prior))[path[1]] * B[path[1], observations[1]];
    for k in 2:length(path)
        p = p * A[path[k - 1], path[k]] * B[path[k], observations[k]];
    end
    return p;
end

# 15-Probabilistic-Reasoning-Over-Time/ex_4
@testset "ch15_ex4" begin
    # states S, A, B, C, D: from S the chain goes to A (0.4), staying there, or to B (0.6), which
    # then splits evenly between C and D; the sensor tells nothing
    local A = [0 0.4 0.6 0 0; 0 1 0 0 0; 0 0 0 0.5 0.5; 0 0 0 1 0; 0 0 0 0 1];
    local B = ones(5, 1);
    local prior, observations = [1, 0, 0, 0, 0], [1, 1];
    # the most likely state of each step, B then A, is not a possible sequence
    local flawed = [argmax(s) for s in hmm_smoothing(A, B, prior, observations)];
    @test flawed == [3, 2];
    @test path_probability(A, B, prior, observations, flawed) == 0;
    local best = viterbi_path(A, B, prior, observations);
    @test best == [2, 2] && isapprox(path_probability(A, B, prior, observations, best), 0.4);
end

# a small maze, '#' walls and '.' free cells; the sensor reports the four wall bits (N, S, W, E),
# each wrong with probability epsilon; the cells are 0-based (row, column) pairs
const maze = ["#######",
            "#.....#",
            "#.#.#.#",
            "#.....#",
            "#######"];

function maze_hmm(epsilon::Float64)
    local cells = [(r, c) for r in 0:(length(maze) - 1) for c in 0:(length(maze[1]) - 1) if maze[r + 1][c + 1] == '.'];
    local moves = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    local free(r, c) = maze[r + 1][c + 1] == '.';
    local n = length(cells);
    local A = zeros(n, n);
    for (i, (r, c)) in enumerate(cells)
        local neighbors = [findfirst(==((r + dr, c + dc)), cells) for (dr, dc) in moves if free(r + dr, c + dc)];
        for j in neighbors
            A[i, j] = 1 / length(neighbors);
        end
    end
    local walls = [Tuple(!free(r + dr, c + dc) for (dr, dc) in moves) for (r, c) in cells];
    local symbols = vec([(a, b, c, d) for d in (true, false), c in (true, false), b in (true, false), a in (true, false)]);
    local B = [epsilon^count(w .!= s) * (1 - epsilon)^count(w .== s) for w in map(collect, walls), s in map(collect, symbols)];
    return cells, A, B, [findfirst(==(w), symbols) for w in walls];
end

# 15-Probabilistic-Reasoning-Over-Time/ex_6
@testset "ch15_ex6" begin
    local cells, A, B, true_symbol = maze_hmm(0.0);
    local path = [findfirst(==(c), cells) for c in [(1, 1), (1, 2), (1, 3), (2, 3)]];
    local observations = true_symbol[path];
    local prior = fill(1 / length(cells), length(cells));
    local exact = hmm_filtering(A, B, prior, observations)[end];
    # perfect sensing singles out one location, the true one
    @test count(!iszero, exact) == 1 && argmax(exact) == path[end];
    for epsilon in (0.01, 0.001)
        local _, A_e, B_e, _ = maze_hmm(epsilon);
        @test argmax(hmm_filtering(A_e, B_e, prior, observations)[end]) == argmax(exact);
    end
end

# The states (x, y, heading) of a robot on an n x m grid: it keeps its heading with probability
# 'keep', otherwise (or at a wall) it picks a new one at random; the sensor reports the true cell
# with probability 0.1, each of the 8 around it with 0.05, each of the 16 around those with 0.025,
# and nothing (the last symbol) otherwise, readings off the grid included.
function grid_heading_hmm(n::Int64, m::Int64, keep::Float64)
    local headings = [(0, 1), (1, 0), (0, -1), (-1, 0)];
    local states = [(x, y, h) for x in 0:(n - 1) for y in 0:(m - 1) for h in 1:4];
    local index = Dict(s => i for (i, s) in enumerate(states));
    local A = zeros(length(states), length(states));
    for (x, y, h) in states
        local inside(d) = (0 <= x + headings[d][1] < n) && (0 <= y + headings[d][2] < m);
        local options = [d for d in 1:4 if inside(d)];
        local weights = Dict(d => (inside(h) ? (1 - keep) / length(options) : 1 / length(options)) for d in options);
        if (inside(h))
            weights[h] = weights[h] + keep;
        end
        for (d, w) in weights
            A[index[(x, y, h)], index[(x + headings[d][1], y + headings[d][2], d)]] += w;
        end
    end
    local cells = [(x, y) for x in 0:(n - 1) for y in 0:(m - 1)];
    local B = zeros(length(states), length(cells) + 1);
    for (x, y, h) in states, (k, (cx, cy)) in enumerate(cells)
        B[index[(x, y, h)], k] = get(Dict(0 => 0.1, 1 => 0.05, 2 => 0.025), max(abs(cx - x), abs(cy - y)), 0.0);
    end
    B[:, end] = 1 .- sum(B[:, 1:(end - 1)], dims=2);
    return states, A, B;
end

draw(rng::AbstractRNG, p::AbstractVector) = min(searchsortedfirst(cumsum(p), rand(rng)), length(p));

# the mean Manhattan error of the most likely location, after the first 5 steps of a seeded run
function track(n::Int64, m::Int64, keep::Float64, steps::Int64, seed::Int64)
    local states, A, B = grid_heading_hmm(n, m, keep);
    local rng = MersenneTwister(seed);
    local prior = fill(1 / length(states), length(states));
    local state = draw(rng, prior);
    local truth, observations = Tuple{Int64, Int64}[], Int64[];
    for _ in 1:steps
        state = draw(rng, A[state, :]);
        push!(truth, states[state][1:2]);
        push!(observations, draw(rng, B[state, :]));
    end
    local errors = Int64[];
    for (f, (x, y)) in zip(hmm_filtering(A, B, prior, observations), truth)
        local location = zeros(n, m);
        for (p, (sx, sy, _)) in zip(f, states)
            location[sx + 1, sy + 1] += p;
        end
        local best = argmax(location);
        push!(errors, abs(best[1] - 1 - x) + abs(best[2] - 1 - y));
    end
    return sum(errors[6:end]) / length(errors[6:end]);
end

# 15-Probabilistic-Reasoning-Over-Time/ex_10
@testset "ch15_ex10" begin
    local _, A, B = grid_heading_hmm(6, 6, 0.8);
    @test all(isapprox.(sum(A, dims=2), 1.0)) && all(isapprox.(sum(B, dims=2), 1.0));
    # over 10 seeded runs the mean error is well below the 35/9 of a uniform guess on the 6 x 6 grid
    @test sum(track(6, 6, 0.8, 40, seed) for seed in 1:10) / 10 <= 2.5;
end

# 15-Probabilistic-Reasoning-Over-Time/ex_11
@testset "ch15_ex11" begin
    @test sum(track(6, 6, 0.7, 40, seed) for seed in 1:10) / 10 <= 2.5;
end

# variable elimination in the given order, with the largest number of variables of a factor
function eliminate(X::String, e::Dict, network, order::AbstractVector)
    local factors = [aima.make_factor(v, e, network) for v in network.variables];
    local largest = maximum(length(f.variables) for f in factors);
    for var in order
        factors = aima.sum_out(var, factors, network);
        largest = max(largest, maximum(length(f.variables) for f in factors));
    end
    return aima.normalize(aima.pointwise_product(factors, network)), largest;
end

# 15-Probabilistic-Reasoning-Over-Time/ex_20
@testset "ch15_ex20" begin
    local network = unroll(umbrella_dbn, 3);
    local e = Dict{Any, Any}("Umbrella_1"=>true, "Umbrella_2"=>true, "Umbrella_3"=>true);
    local p1, size1 = eliminate("Rain_3", e, network, ["Rain_0", "Rain_1", "Rain_2"]);
    local p2, size2 = eliminate("Rain_3", e, network, ["Rain_2", "Rain_1", "Rain_0"]);
    @test isapprox(p1[true], p2[true]) && isapprox(p1[true], enumeration_ask("Rain_3", e, network)[true]);
    # on a chain both orders keep the factors at two variables
    @test size1 == size2 == 2;
end
