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
