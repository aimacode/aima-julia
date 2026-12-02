using Test;

using Random;

using LinearAlgebra;

using aima;

# The following perception tests are ported from the aima-python tests of perception.py

@test array_normalization([1, 2, 3, 4, 5], 0, 1) == [0, 0.25, 0.5, 0.75, 1];

@test array_normalization([1, 2, 3, 4, 5], 1, 2) == [1, 1.25, 1.5, 1.75, 2];

# [Equation 21.8] the kernel is not flipped, and the extra column of [1 -1] lies to the right
@test convolve2d([1 2 3; 4 5 6], [1 -1]) == [-1 -1 3; -1 -1 6];
@test convolve2d([1 2 3; 4 5 6], reshape([1, -1], 2, 1)) == [-3 -3 -3; 4 5 6];
@test convolve2d([1 2], ones(3, 3)) == [3 3];

@test sum(gaussian_kernel_2d()) ≈ 1 && argmax(gaussian_kernel_2d()) == CartesianIndex(2, 2);

# [Section 25.3.1] the edge detectors respond to a vertical step between the columns 3 and 4
step_image = hcat(zeros(5, 3), fill(255.0, 5, 3));

let edges = gradient_edge_detector(step_image)
    # the kernel [1 -1], not flipped (equation 21.8), gives x[r, 3] - x[r, 4] = -255 at column 3
    @test all(argmin(edges[r, :]) == 3 for r in 1:5);
    @test minimum(edges) == 0 && maximum(edges) == 255;
end

let edges = gaussian_derivative_edge_detector(step_image)
    @test all(argmax(edges[r, :]) in (3, 4) for r in 2:4);
end

let edges = laplacian_edge_detector(step_image)
    # inside the image the Laplacian is 0 on both sides of the step, negative before it and positive after it
    @test all(edges[r, 3] < edges[r, 1] == edges[r, 5] < edges[r, 4] for r in 2:4);
end

# [Section 25.3.3] the optical flow of a random patch shifted by (2, -3) pixels
let pic1 = rand(MersenneTwister(1), 0:255, 20, 20)
    @test sum_squared_difference(pic1, pic1, max_shift=5) == ((0, 0), 0.0);
    local (dxy, ssd) = sum_squared_difference(pic1, circshift(pic1, (-2, 3)), max_shift=5);
    @test dxy == (2, -3) && ssd == 0.0;
    @test sum_squared_difference(pic1, rand(MersenneTwister(2), 0:255, 20, 20), max_shift=2)[2] > 0;
end

@test gen_gray_scale_picture(3, 3) == [0 125 250; 125 125 250; 250 250 250];

@test gen_gray_scale_picture(2, 2) == [0 250; 250 250];

# [Section 25.3.4] segmentation: the contours of a vertical step found by pairs of half discs
let discs = gen_discs(3, 2)
    @test length(discs) == 2 && length(discs[1]) == length(discs[2]) == 8;
    @test size(discs[2][1]) == (6, 6);
end

let image = hcat(zeros(9, 4), fill(255.0, 9, 5)), contours = probability_contour_detection(image, gen_discs(3)[1])
    @test Set(c[2] for c in findall(contours .== 255)) == Set([4, 5]);
    @test all(any(contours[r, 4:5] .== 255) for r in 2:8);
end

# k-means on the brightness separates the two regions, even with some noise
let image = hcat(fill(10.0, 6, 3), fill(240.0, 6, 3)) .+ rand(MersenneTwister(3), 6, 6)
    local segmented = group_contour_detection(image, 2);
    @test length(Set(segmented)) == 2;
    @test all(segmented[:, 1:3] .< 20) && all(segmented[:, 4:6] .> 230);
end

let graph = image_to_graph(gen_gray_scale_picture(2, 2))
    @test graph[(1, 1)] == [(2, 1), (1, 2)] && graph[(2, 2)] == [nothing, nothing];
    @test generate_edge_weight(gen_gray_scale_picture(3), (1, 1), (3, 3)) == 5;
    @test generate_edge_weight(gen_gray_scale_picture(3), (2, 1), (1, 2)) == 255;
end

# [Section 25.5] ROI pooling (Faster R-CNN): the maximum of each area of the regions of interest
let feature_map = ones(Float32, 200, 100, 1)
    feature_map[200, 98, 1] = 50;
    local pooled = pool_rois(feature_map, [[0.5, 0.2, 0.7, 0.4], [0.0, 0.0, 1.0, 1.0]], 3, 7);
    @test pooled[1] == ones(3, 7);
    @test pooled[2] == [ones(2, 7); 1 1 1 1 1 1 50];
end

# the HOG descriptor of a 16x16 image split by a vertical edge: the horizontal
# gradients fall in the first bin of each of the 4 cells, which make one normalized block
let image = hcat(zeros(16, 8), fill(255.0, 16, 8)), features = hog(image, cell_size=8, bins=9, block_size=2)
    @test length(features) == 2 * 2 * 9 && all(isfinite, features);
    @test abs(norm(features) - 1) < 1e-3;
    @test features[[1, 10, 19, 28]] ≈ fill(0.5, 4) && count(!iszero, features) == 4;
end

# edge cases

# a constant array is normalized to the minimum of the range, and a flat image has no edges, also
# along its border, and neither has an image of a single pixel
@test array_normalization([3, 3, 3], 0, 1) == [0, 0, 0];
for detector in (gradient_edge_detector, gaussian_derivative_edge_detector, laplacian_edge_detector)
    @test all(iszero, detector(fill(7.0, 4, 4))) && all(iszero, detector(fill(7.0, 1, 1)));
end

# a 1 x 1 kernel equal to 1 is the identity
@test convolve2d([1 2; 3 4], ones(1, 1)) == [1 2; 3 4];

# the optical flow with no shift allowed
let pic = rand(MersenneTwister(4), 0:255, 6, 6)
    @test sum_squared_difference(pic, pic, max_shift=0) == ((0, 0), 0.0);
    @test sum_squared_difference(pic, circshift(pic, (1, 0)), max_shift=0)[1] == (0, 0);
end

@test gen_gray_scale_picture(3, 1) == zeros(3, 3);

# a single area pools the maximum of the whole region
let feature_map = reshape(collect(Float64, 1:24), 4, 6, 1)
    @test pool_rois(feature_map, [[0.0, 0.0, 1.0, 1.0]], 1, 1) == [fill(24.0, 1, 1)];
end

# a constant image has no gradient, so its HOG descriptor is 0
@test all(iszero, hog(fill(7.0, 16, 16), cell_size=8, bins=9, block_size=2));

# segmentation into a single region gives every pixel the mean intensity, and a constant image stays
# one region whatever the number of clusters
@test group_contour_detection([1.0 5.0; 3.0 7.0], 1) == fill(4.0, 2, 2);
@test group_contour_detection(fill(9.0, 3, 3), 2) == fill(9.0, 3, 3);

# ROI pooling of no regions gives no pooled maps
@test isempty(pool_rois(reshape(collect(Float64, 1:24), 4, 6, 1), [], 1, 1));

# an image of a single cell has no full block, so its HOG descriptor is the histogram of the cell:
# a horizontal gradient of 1 in each of the 64 pixels, all in the first bin
@test hog(repeat(collect(0.0:7.0)', 8, 1), cell_size=8, bins=9, block_size=2) == vcat([64.0], zeros(8));
