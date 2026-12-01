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
