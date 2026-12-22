using Test;

using Random;

using aima;

# Exercises new in the 4th edition, chapter 17 (Making Complex Decisions), by the ids of
# aima-exercises

close_to(x, y; tol=1e-9) = abs(x - y) <= tol;

# An MDP2 from transitions[s][a] = [(p, s', r), ...], with the reward function R(s, a, s') that
# value_iteration_sequence takes; each state has its own actions.
function mdp_with_rewards(transitions::Dict, gamma; terminals=[])
    local rewards = Dict((s, a, s1)=>r for (s, acts) in transitions for (a, out) in acts for (p, s1, r) in out);
    local table = Dict(s=>Dict(a=>[(p, s1) for (p, s1, r) in out] for (a, out) in acts) for (s, acts) in transitions);
    local states = union(Set(keys(table)), Set(terminals));
    local mdp = MDP2(first(states), Dict(s=>collect(keys(acts)) for (s, acts) in table), Set(terminals), table,
                    states=states, gamma=Float64(gamma));
    return mdp, (s, a, s1) -> rewards[(s, a, s1)];
end

# the first k (0 for V_0) from which V_k stays equal to the last V (in state s, or everywhere)
function converged_at(V, s=nothing)
    local states = (s === nothing) ? collect(keys(V[end])) : [s];
    return first(k for k in 1:length(V) if all(close_to(V[j][x], V[end][x]) for j in k:length(V) for x in states)) - 1;
end

# draw an index of 'weights' with those probabilities
function draw(rng, weights)
    local r = rand(rng) * sum(weights);
    for (i, w) in enumerate(weights)
        r = r - w;
        (r < 0) && return i;
    end
    return length(weights);
end

const WIDTH, HEIGHT, PIECES = 4, 4, ((1,), (1, 1));     # a square and a horizontal domino

# the board (the sorted tuple of the filled cells) after the piece falls at column, the lines
# cleared, and whether the game is over
function drop(board, piece, column)
    local cells = Set{Tuple{Int64, Int64}}(board);
    local base = maximum(maximum([y + 1 for (x, y) in cells if x == c], init=0) for c in column:(column + length(piece) - 1));
    if (base >= HEIGHT)
        return board, 0, true;
    end
    union!(cells, Set((c, base) for c in column:(column + length(piece) - 1)));
    local full = [y for y in 0:(HEIGHT - 1) if all((x, y) in cells for x in 0:(WIDTH - 1))];
    cells = Set{Tuple{Int64, Int64}}((x, y - count(f -> f < y, full)) for (x, y) in cells if !(y in full));
    return Tuple(sort(collect(cells))), length(full), false;
end

placements(piece) = collect(0:(WIDTH - length(piece)));

function play(choose, rng, pieces)
    local board, total = (), 0;
    for _ in 1:pieces
        local piece = rand(rng, PIECES);
        local lines, over;
        board, lines, over = drop(board, piece, choose(board, piece));
        total = total + lines;
        over && break;
    end
    return total;
end

# UCT for the Tetris MDP: decision nodes are (board, piece), the next piece is the chance outcome,
# and the rollouts are random.
function uct(board, piece, rng; simulations=40, depth=8, C=sqrt(2))
    local N, Q = Dict(), Dict();
    local function rollout(board, depth)
        local total = 0;
        for _ in 1:depth
            local piece = rand(rng, PIECES);
            local lines, over;
            board, lines, over = drop(board, piece, rand(rng, placements(piece)));
            total = total + lines;
            over && break;
        end
        return total;
    end
    local simulate;
    simulate = function(board, piece, depth)
        (depth == 0) && return 0;
        local node = (board, piece);
        if (!haskey(N, node))
            N[node] = 0;
            for a in placements(piece)
                Q[(node, a)] = [0, 0.0];
            end
            local after, lines, over = drop(board, piece, rand(rng, placements(piece)));
            return lines + (over ? 0 : rollout(after, depth - 1));
        end
        local score(a) = (Q[(node, a)][1] == 0) ? Inf :
            Q[(node, a)][2] / Q[(node, a)][1] + C * sqrt(log(N[node]) / Q[(node, a)][1]);
        local a = aima.argmax(placements(piece), score);
        local after, lines, over = drop(board, piece, a);
        local value = lines + (over ? 0 : simulate(after, rand(rng, PIECES), depth - 1));
        N[node] = N[node] + 1;
        Q[(node, a)][1] = Q[(node, a)][1] + 1;
        Q[(node, a)][2] = Q[(node, a)][2] + value;
        return value;
    end
    for _ in 1:simulations
        simulate(board, piece, depth);
    end
    return aima.argmax(placements(piece), a -> Q[((board, piece), a)][1]);
end

@testset "ch4e17_ex1" begin
    # 4e/17/UCTT
    # dropping and clearing lines
    local board, lines, over = drop((), (1, 1), 0);
    board, lines, over = drop(board, (1, 1), 2);
    @test lines == 1 && board == () && !over;
    # UCT clears more lines than the random policy, on the same sequences of pieces
    local chooser, planner = MersenneTwister(0), MersenneTwister(1);
    local random_policy = [play((b, p) -> rand(chooser, placements(p)), MersenneTwister(s), 20) for s in 0:3];
    local with_uct = [play((b, p) -> uct(b, p, planner), MersenneTwister(s), 20) for s in 0:3];
    @test sum(with_uct) > sum(random_policy);
end

function cube(N, p, gamma)
    local cells = vec([(x, y, z) for x in 0:N, y in 0:N, z in 0:N]);
    local goal = (N, N, N);
    local steps = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)];
    local transitions = Dict();
    for c in cells
        (c == goal) && continue;
        transitions[c] = Dict{Any, Any}("stay"=>[(1.0, c, 0)]);
        for d in steps
            local c1 = c .+ d;
            if (all(0 .<= c1 .<= N))
                transitions[c][d] = [(p, c1, (c1 == goal) ? 1 : 0), (1 - p, c, 0)];
            end
        end
    end
    return mdp_with_rewards(transitions, gamma, terminals=[goal]);
end

@testset "ch4e17_ex4" begin
    # 4e/17/CUGD
    local N, p, gamma = 1, 0.5, 0.9;
    local mdp, reward = cube(N, p, gamma);
    local V = value_iteration_sequence(mdp, 400, R=reward);
    local k = first(k for k in 0:(length(V) - 1) if V[k + 1][(0, 0, 0)] > 0);
    # as in the authors' answer: k = 3N, then (gamma p)^3N / gamma, and V*
    @test k == 3 * N;
    @test close_to(V[k + 1][(0, 0, 0)], (gamma * p)^(3 * N) / gamma);
    @test close_to(V[end][(0, 0, 0)], (gamma * p / (1 - gamma + gamma * p))^(3 * N) / gamma);
end

@testset "ch4e17_ex5" begin
    # 4e/17/VALG
    local rng = MersenneTwister(5);
    for _ in 1:20
        local states, actions_list = 0:3, ("a", "b");
        local transitions = Dict();
        for s in states
            transitions[s] = Dict();
            for a in actions_list
                local w = rand(rng, length(states));
                transitions[s][a] = [(x / sum(w), s1, 5 * rand(rng)) for (x, s1) in zip(w, states)];
            end
        end
        local mdp, reward = mdp_with_rewards(transitions, 0.8);
        local V = value_iteration_sequence(mdp, 150, R=reward);
        # V_1 is the best expected reward of one step
        @test all(close_to(V[2][s], maximum(sum(p * r for (p, s1, r) in transitions[s][a]) for a in actions_list))
                for s in states);
        # with nonnegative rewards, V_k never decreases and never passes V*
        for (Vk, Vk1) in zip(V, V[2:end])
            @test all(Vk[s] <= Vk1[s] + 1e-12 && Vk[s] <= V[end][s] + 1e-9 for s in states);
        end
    end
end

const MOVES = Dict("up"=>(0, 1), "down"=>(0, -1), "left"=>(-1, 0), "right"=>(1, 0));

# the terminal state T of the grids, a cell outside them
const EXIT = (-1, -1);

# A deterministic grid world: moves into a wall stay, the cells in exits have the action exit, with
# their reward, to the terminal T; every other reward is 0, and the rewards are changed to
# scale * R + shift.
function exit_grid(cells, exits, gamma; shift=0, scale=1)
    local transitions = Dict();
    for c in cells
        transitions[c] = Dict();
        for (a, d) in MOVES
            local c1 = c .+ d;
            transitions[c][a] = [(1.0, (c1 in cells) ? c1 : c, shift)];
        end
        if (haskey(exits, c))
            transitions[c]["exit"] = [(1.0, EXIT, scale * exits[c] + shift)];
        end
    end
    return mdp_with_rewards(transitions, gamma, terminals=[EXIT]), transitions;
end

function optimal_actions(transitions, V, gamma)
    local q(s, a) = sum(p * (r + gamma * V[s1]) for (p, s1, r) in transitions[s][a]);
    return Dict(s=>Set(a for a in keys(acts) if close_to(q(s, a), maximum(q(s, b) for b in keys(acts))))
                for (s, acts) in transitions);
end

const GMDP = [(x, y) for x in 0:3 for y in 0:2 if (x, y) != (1, 1)];

@testset "ch4e17_ex6" begin
    # 4e/17/GMDP
    # (a)(ii) a discount factor can change the optimal policy: two states with a reward of 1 for
    # each move between them, and an exit from B worth 100
    for (gamma, best) in ((0.5, Set(["exit"])), (0.999, Set(["move"])))
        local transitions = Dict("A"=>Dict("move"=>[(1.0, "B", 1)]),
                                "B"=>Dict("move"=>[(1.0, "A", 1)], "exit"=>[(1.0, "T", 100)]));
        local mdp, reward = mdp_with_rewards(transitions, gamma, terminals=["T"]);
        local V = value_iteration_sequence(mdp, 20000, R=reward);
        @test optimal_actions(transitions, V[end], gamma)["B"] == best;
    end
    # (b) the first grid, with A = (1, 0) and B = (0, 2)
    local exits = Dict((3, 2)=>1, (3, 0)=>100);
    local (mdp, reward), transitions = exit_grid(GMDP, exits, 0.5);
    local V = value_iteration_sequence(mdp, 40, R=reward);
    # as in the authors' answer
    @test close_to(V[end][(1, 0)], 25) && close_to(V[end][(0, 2)], 25 / 8);
    @test converged_at(V) == 6;
    local policy = optimal_actions(transitions, V[end], 0.5);
    local same = String[];
    for (name, changed, change) in (("I", exits, (scale=10, shift=0)), ("II", exits, (scale=1, shift=1)),
                                    ("III", Dict(c=>r^2 for (c, r) in exits), (scale=1, shift=0)),
                                    ("IV", exits, (scale=0, shift=-1)))
        local (m, rw), t = exit_grid(GMDP, changed, 0.5; change...);
        if (optimal_actions(t, value_iteration_sequence(m, 200, R=rw)[end], 0.5) == policy)
            push!(same, name);
        end
    end
    @test same == ["I", "II", "III"];
    # (c) the second grid, with an exit worth x at (0, 0); C = (1, 2)
    for x in (40, 49, 50, 51, 100, 200, 201, 250)
        local (mdp, reward), transitions = exit_grid(GMDP, merge(exits, Dict((0, 0)=>x)), 0.5);
        local V = value_iteration_sequence(mdp, 60, R=reward);
        local left = optimal_actions(transitions, V[end], 0.5)[(1, 2)] == Set(["left"]);
        @test left == (x > 50);
        @test (converged_at(V) == 4) == (50 <= x <= 200) && converged_at(V) >= 4;
    end
end

# The grid of the figure: S = (0, 1), A at the end of the top row, B = (1, 0), and extra cells
# added between C = (1, 2) and A.
function pacman(; extra=0, R_A=64, gamma=0.5, shift=0, scale=1)
    local top = [(x, 2) for x in 0:(2 + extra)];
    local cells = vcat(top, [(0, 1), (0, 0), (1, 0)]);
    local A = top[end];
    return exit_grid(cells, Dict(A=>R_A, (1, 0)=>16), gamma, shift=shift, scale=scale), A;
end

@testset "ch4e17_ex8" begin
    # 4e/17/DLR
    local function run(; extra=0, iterations=300, R_A=64, gamma=0.5, shift=0, scale=1)
        local ((mdp, reward), transitions), A = pacman(extra=extra, R_A=R_A, gamma=gamma, shift=shift, scale=scale);
        local V = value_iteration_sequence(mdp, iterations, R=reward);
        local policy = optimal_actions(transitions, V[end], gamma);
        # follow the optimal policy from S, when it is unique
        local s, seen = (0, 1), Set();
        while (!(s in seen) && length(policy[s]) == 1)
            push!(seen, s);
            local a = only(policy[s]);
            if (a == "exit")
                return V, (s == A) ? "A" : "B";
            end
            s = transitions[s][a][1][2];
        end
        return V, (length(policy[s]) > 1) ? "tie" : "never";
    end
    local V, exit_cell = run();
    local S = (0, 1);
    # (a) as in the authors' answer: up, towards A, with V*(S) = 8 from k = 4, through 0, 4, 8
    @test exit_cell == "A" && close_to(V[end][S], 8);
    @test converged_at(V, S) == 4;
    @test sort(collect(Set(round(v[S], digits=9) for v in V))) == [0, 4, 8];
    # (b)(i), (ii) exit from B for gamma < 1/4 and for R(A) < 32
    @test [run(gamma=g)[2] for g in (0.2, 0.24, 0.26, 0.3)] == ["B", "B", "A", "A"];
    @test [run(R_A=r)[2] for r in (16, 31, 33, 64)] == ["B", "B", "A", "A"];
    # (iii) the changes that stop the exit from A: (B), (D), (E)
    local changes = [("A", (shift=1, scale=1)), ("B", (shift=100, scale=1)), ("C", (shift=-1, scale=1)),
                    ("D", (shift=-100, scale=1)), ("E", (shift=0, scale=-1)), ("F", (shift=0, scale=2))];
    @test [k for (k, change) in changes if run(; change...)[2] != "A"] == ["B", "D", "E"];
    # (iv) one cell more makes a tie, two make Pacman exit from B: x >= 2
    @test [run(extra=x)[2] for x in (0, 1, 2, 3)] == ["A", "tie", "B", "B"];
    # (c) only (D), +1 with gamma = 1, never converges
    for (name, change) in (("A", (shift=100, gamma=0.9)), ("B", (shift=-100, gamma=0.9)),
                            ("C", (shift=-1, gamma=1.0)), ("D", (shift=1, gamma=1.0)))
        local V = run(; iterations=400, change...)[1];
        @test (abs(V[end][S] - V[end - 1][S]) > 1e-6) == (name == "D");
    end
end

# [Section 17.4] action 0 saves, 1 deletes and 2 asks
voicemail() = POMDP(["0", "1", "2"], [[[0.65, 0.35], [0.65, 0.35]], [[0.65, 0.35], [0.65, 0.35]], [[1.0, 0.0], [0.0, 1.0]]],
                    [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.8, 0.2], [0.3, 0.7]]],
                    [[5, -10], [-20, 5], [-1, -1]], ["0", "1"], gamma=0.95);

# the value of the depth-step look-ahead of pomdp_lookahead
function exact_value(pomdp, belief, depth)
    (depth == 0) && return 0.0;
    local best = -Inf;
    for (i, a) in enumerate(pomdp.actions)
        local value = sum(belief[s] * pomdp.rewards[i][s] for s in 1:2);
        local predicted = [sum(belief[s] * pomdp.transitions[i][s, s1] for s in 1:2) for s1 in 1:2];
        for o in 1:2
            local p = sum(predicted[s1] * pomdp.evidences[i][s1, o] for s1 in 1:2);
            if (p > 0)
                value = value + pomdp.gamma * p * exact_value(pomdp, update_belief(pomdp, belief, a, o), depth - 1);
            end
        end
        best = max(best, value);
    end
    return best;
end

# POMCP with the POMDP as a generative model: each simulation samples a state from the particles of
# the root, and UCT runs over the histories of actions and percepts.
function pomcp(pomdp, particles, depth, simulations, rng; C=30)
    local N, Q = Dict(), Dict();
    local function step(s, a)
        local i = findfirst(isequal(a), pomdp.actions);
        local s1 = draw(rng, pomdp.transitions[i][s, :]);
        local o = draw(rng, pomdp.evidences[i][s1, :]);
        return s1, o, pomdp.rewards[i][s];
    end
    local simulate;
    simulate = function(s, h, depth)
        (depth == 0) && return 0.0;
        if (!haskey(N, h))
            N[h] = 0;
            for a in pomdp.actions
                Q[(h, a)] = [0, 0.0];
            end
        end
        local score(a) = (Q[(h, a)][1] == 0) ? Inf : Q[(h, a)][2] / Q[(h, a)][1] + C * sqrt(log(N[h]) / Q[(h, a)][1]);
        local a = aima.argmax(collect(pomdp.actions), score);
        local s1, o, r = step(s, a);
        local value = r + pomdp.gamma * simulate(s1, (h..., (a, o)), depth - 1);
        N[h] = N[h] + 1;
        Q[(h, a)][1] = Q[(h, a)][1] + 1;
        Q[(h, a)][2] = Q[(h, a)][2] + value;
        return value;
    end
    for _ in 1:simulations
        simulate(rand(rng, particles), (), depth);
    end
    local best = aima.argmax(collect(pomdp.actions), a -> Q[((), a)][1]);
    return best, Q[((), best)][2] / Q[((), best)][1];
end

@testset "ch4e17_ex11" begin
    # 4e/17/POMC
    local pomdp = voicemail();
    local rng = MersenneTwister(11);
    for belief in ([0.5, 0.5], [0.9, 0.1], [0.1, 0.9])
        local particles = [draw(rng, belief) for _ in 1:1000];
        local action, value = pomcp(pomdp, particles, 3, 20000, rng);
        # POMCP chooses the action of the exact look-ahead, and estimates its value
        @test action == pomdp_lookahead(pomdp, belief, 3);
        @test abs(value - exact_value(pomdp, belief, 3)) < 1.5;
    end
end
