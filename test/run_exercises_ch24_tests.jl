using Test;

using aima;

# Tests of the exercises of chapter 24 (Perception), 3rd edition.

# 24-Perception/ex_5
@testset "ch24_ex5" begin
    # a pixel of 0.1 m / 512, the focal length 0.16 m and the baseline 1 m
    local pixel, f, b = 0.1 / 512, 0.16, 1.0;
    local disparity_pixels(Z) = f * b / Z / pixel;
    local depth(d_pixels) = f * b / (d_pixels * pixel);
    @test round(disparity_pixels(16), digits=1) == 51.2;              # as in the community answer
    @test round(16^2 * pixel / (f * b), digits=2) == 0.31;            # as in the community answer
    @test round(depth(51.2 - 1), digits=2) == 16.32;                  # as in the community answer
    @test round(depth(1), digits=1) == 819.2;                         # as in the community answer
end

# 24-Perception/ex_8
@testset "ch24_ex8" begin
    # the positions measured on the top view of the figure (bottle-stereo.svg)
    local cameras = Dict('X'=>(50.8, 895.6), 'Y'=>(50.8, 520.8));
    local points = [('A', (1024.8, 862.2)), ('B', (945.5, 704.5)), ('C', (1026.9, 539.6)),
                    ('D', (2356.9, 1020.8)), ('E', (2356.9, 367.3))];
    local where = Dict(points);
    local center, radius = (1149.5, 699.8), 204;
    # the image coordinate with f = 1, positive toward the top of the figure
    local u(camera, point) = (point[2] - cameras[camera][2]) / (point[1] - cameras[camera][1]);
    local bottle_interval = function(camera)
        local cx, cy = cameras[camera];
        local a, h = atan(center[2] - cy, center[1] - cx), asin(radius / hypot(center[1] - cx, center[2] - cy));
        return tan(a - h), tan(a + h);
    end
    local hidden(camera, name) = (name in "DE") && (bottle_interval(camera)[1] < u(camera, where[name]) < bottle_interval(camera)[2]);
    @test [n for (n, _) in points if hidden('X', n)] == ['E'];                                   # as in the community answer
    @test [n for (n, _) in points if hidden('Y', n)] == ['D'];                                   # as in the community answer
    @test [round(u('X', where[n]), digits=2) for n in "DABC"] == [0.05, -0.03, -0.21, -0.36];     # as in the community answer
    @test [round(u('Y', where[n]), digits=2) for n in "ABCE"] == [0.35, 0.21, 0.02, -0.07];       # as in the community answer
    local disparity = Dict(n=>u('Y', where[n]) - u('X', where[n]) for n in "ABC");
    @test round(disparity['A'], digits=3) == 0.385 && round(disparity['C'], digits=3) == 0.384;  # as in the community answer
    @test round(disparity['B'], digits=2) == 0.42 && argmax(n -> disparity[n], collect("ABC")) == 'B';    # as in the community answer
    @test round(disparity['B'] / disparity['A'] - 1, digits=2) == 0.09;    # as in the community answer: 9% farther
    local baseline = cameras['X'][2] - cameras['Y'][2];
    @test round(baseline / (center[1] - cameras['X'][1]), digits=2) == 0.34;    # as in the community answer
end
