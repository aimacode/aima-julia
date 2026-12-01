using Test;

using Random;

using aima;

# Tests of the exercises of chapter 25 (Robotics), 3rd edition.

# the motion of the robot: turn by w quarters, then move by v in the frame of the robot
function motion_sample(kinematic_state::Tuple, v::Tuple, w::Int64)
    local orientation = (kinematic_state[3] + w) % 4;
    for _ in 1:orientation
        v = (v[2], -v[1]);
    end
    return (kinematic_state[1] + v[1], kinematic_state[2] + v[2], orientation);
end

# the noise of the range sensors
range_sensor(z::Int64, z_expected::Int64) = (z == z_expected) ? 0.8 : ((abs(z - z_expected) <= 2) ? 0.05 : 0.0);

# 25-Robotics/ex_2
@testset "ch25_ex2" begin
    local grid = [0 0 0 0 0 0 0 0 0;
                0 1 1 0 0 0 1 0 0;
                0 0 0 0 1 0 1 0 0;
                0 0 1 0 1 0 0 0 1;
                0 0 1 0 0 0 0 0 0;
                1 0 0 0 0 1 1 0 0;
                0 0 0 1 0 0 0 0 0];
    local m = MonteCarloLocalizationMap(grid, rng=MersenneTwister(2));
    local rng = MersenneTwister(25);
    local N = 1000;
    # the robot in (4, 4) turns on itself, then moves one cell forward, scanning with its 4 range sensors
    local moves = [((0, 0), 0), ((0, 0), 1), ((0, 0), 1), ((0, 0), 1), ((0, 1), 0)];
    local pose = (4, 4, 0);
    local S = nothing;
    for (v, w) in moves
        pose = motion_sample(pose, v, w);
        @test grid[pose[1], pose[2]] == 0;
        local z = Tuple(ray_cast(m, j, pose) for j in 0:3);
        local a = Dict("v"=>v, "w"=>w);
        S = (S === nothing) ? monte_carlo_localization(a, z, N, motion_sample, range_sensor, m, rng=rng) :
                            monte_carlo_localization(a, z, N, motion_sample, range_sensor, m, S, rng=rng);
    end
    @test length(S) == N;
    @test count(s -> (s[1], s[2]) == pose[1:2], S) > N / 2;
end

# P(z | x_i) of the 4 states
const SENSOR = [0.8, 0.4, 0.1, 0.1];

# the exact distribution of one particle resampled from n uniform particles weighted by P(z | x),
# averaged over all the ways of drawing the n particles
function resampled_distribution(n::Int64)
    local dist = zeros(4);
    for sample in Iterators.product(fill(1:4, n)...)
        local total = sum(SENSOR[x] for x in sample);
        for x in sample
            dist[x] = dist[x] + SENSOR[x] / total / 4^n;
        end
    end
    return dist;
end

# 25-Robotics/ex_1
@testset "ch25_ex1" begin
    local posterior = SENSOR ./ sum(SENSOR);
    @test resampled_distribution(1) ≈ fill(0.25, 4);
    local errors = Float64[];
    for n in 1:6
        local dist = resampled_distribution(n);
        @test sum(dist) ≈ 1;
        push!(errors, sum(abs.(dist .- posterior)));
    end
    # the bias shrinks as n grows
    @test all(errors[k + 1] < errors[k] for k in 1:5);
    # sampling 3 particles and resampling one of them matches the exact distribution
    local rng = MersenneTwister(1);
    local counts, runs = zeros(Int64, 4), 40000;
    for _ in 1:runs
        local sample = rand(rng, 1:4, 3);
        local w = cumsum([SENSOR[x] for x in sample]);
        counts[sample[findfirst(>=(rand(rng) * w[end]), w)]] += 1;
    end
    @test all(abs.(counts ./ runs .- resampled_distribution(3)) .< 0.01);
end

const GRID_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1));

inside_grid(grid, (r, c)) = (1 <= r <= size(grid, 1)) && (1 <= c <= size(grid, 2));

# the label of the connected component of each obstacle cell
function obstacle_components(grid::AbstractMatrix{Bool})
    local labels, k = Dict{Tuple{Int64, Int64}, Int64}(), 0;
    for cell in [(r, c) for r in 1:size(grid, 1) for c in 1:size(grid, 2) if grid[r, c]]
        haskey(labels, cell) && continue;
        k = k + 1;
        labels[cell] = k;
        local frontier = [cell];
        while (!isempty(frontier))
            local (r, c) = pop!(frontier);
            for (dr, dc) in GRID_STEPS
                local n = (r + dr, c + dc);
                if (!haskey(labels, n) && inside_grid(grid, n) && grid[n...])
                    labels[n] = k;
                    push!(frontier, n);
                end
            end
        end
    end
    return labels;
end

# the free cells as far (in grid steps) from two different obstacles as from the nearest one:
# a wavefront from every obstacle cell, labelled by its obstacle
function voronoi_cells(grid::AbstractMatrix{Bool})
    local labels = obstacle_components(grid);
    local dist, owner = Dict{Tuple{Int64, Int64}, Int64}(), Dict{Tuple{Int64, Int64}, Set{Int64}}();
    local frontier = Tuple{Int64, Int64}[];
    for (cell, k) in labels
        dist[cell], owner[cell] = 0, Set([k]);
        push!(frontier, cell);
    end
    while (!isempty(frontier))
        local (r, c) = popfirst!(frontier);
        for (dr, dc) in GRID_STEPS
            local n = (r + dr, c + dc);
            inside_grid(grid, n) || continue;
            if (!haskey(dist, n))
                dist[n], owner[n] = dist[(r, c)] + 1, copy(owner[(r, c)]);
                push!(frontier, n);
            elseif (dist[n] == dist[(r, c)] + 1)
                union!(owner[n], owner[(r, c)]);
            end
        end
    end
    return Set(cell for cell in keys(dist) if (!grid[cell...] && length(owner[cell]) > 1));
end

# 25-Robotics/ex_7
@testset "ch25_ex7" begin
    local rng = MersenneTwister(7);
    local tested = 0;
    for _ in 1:10
        local grid = rand(rng, 9, 9) .< 0.15;
        local labels = obstacle_components(grid);
        length(Set(values(labels))) < 2 && continue;
        tested = tested + 1;
        local cells = voronoi_cells(grid);
        for r in 1:9, c in 1:9
            grid[r, c] && continue;
            local nearest = Dict{Int64, Int64}();
            for ((orow, ocol), k) in labels
                local d = abs(orow - r) + abs(ocol - c);
                nearest[k] = min(get(nearest, k, d), d);
            end
            local best = sort(collect(values(nearest)));
            @test ((r, c) in cells) == (length(best) > 1 && best[1] == best[2]);
        end
    end
    @test tested > 0;
end

# an unknown grid maze for the online DFS agent: a state is the string "r,c" and at each cell
# the robot senses which neighbours are free
struct Maze <: aima.utils.AbstractProblem
    grid::AbstractMatrix{Bool}
    initial::String
    goal::String
end

maze_cell(s::String) = Tuple(parse.(Int64, split(s, ",")));

const MAZE_MOVES = Dict("Down"=>(1, 0), "Up"=>(-1, 0), "Right"=>(0, 1), "Left"=>(0, -1));

function aima.actions(m::Maze, s::String)
    local (r, c) = maze_cell(s);
    return [a for a in ["Down", "Up", "Right", "Left"]
            if (inside_grid(m.grid, (r + MAZE_MOVES[a][1], c + MAZE_MOVES[a][2])) && !m.grid[r + MAZE_MOVES[a][1], c + MAZE_MOVES[a][2]])];
end

aima.goal_test(m::Maze, s::String) = (s == m.goal);

function reachable(grid::AbstractMatrix{Bool}, start::Tuple{Int64, Int64})
    local seen, frontier = Set([start]), [start];
    while (!isempty(frontier))
        local (r, c) = pop!(frontier);
        for (dr, dc) in GRID_STEPS
            local n = (r + dr, c + dc);
            if (inside_grid(grid, n) && !grid[n...] && !(n in seen))
                push!(seen, n);
                push!(frontier, n);
            end
        end
    end
    return seen;
end

# 25-Robotics/ex_10
@testset "ch25_ex10" begin
    local rng = MersenneTwister(10);
    local tested = 0;
    while (tested < 10)
        local grid = rand(rng, 8, 8) .< 0.3;
        grid[1, 1] = grid[8, 8] = false;
        local free = reachable(grid, (1, 1));
        (8, 8) in free || continue;
        tested = tested + 1;
        local maze = Maze(grid, "1,1", "8,8");
        local agent, state = OnlineDFSAgentProgram(maze), (1, 1);
        # each action is tried once and may be undone once by backtracking
        local bound = 2 * sum(length(aima.actions(maze, join(c, ","))) for c in free);
        for _ in 1:bound
            local action = execute(agent, join(state, ","));
            action === nothing && break;
            state = state .+ MAZE_MOVES[action];
        end
        @test state == (8, 8);
    end
end

@testset "ch25_ex4" begin
    # 25-Robotics/ex_4
    local start, goal = (-0.5, 7.0), (-0.5, -7.0);
    local plain = SlidingManipulatorsProblem(start, goal);
    # rewards A for leaving B's path (|x| >= 2.5) while B has not gone past A
    local out_of_the_way(state) = plain.potential(state) + ((state[2] > -2) ? 10 * max(0, 2.5 - abs(state[1])) : 0);
    local helped = SlidingManipulatorsProblem(start, goal, potential=out_of_the_way);
    for seed in 0:19   # hill_climbing breaks ties at random
        local stuck = hill_climbing(plain, rng=MersenneTwister(seed));
        @test stuck != goal && stuck[2] > 2;   # B stops above A
        @test all(value(plain, get_result(plain, stuck, a)) < value(plain, stuck) for a in actions(plain, stuck));
        @test hill_climbing(helped, rng=MersenneTwister(seed)) == goal;
    end
end
