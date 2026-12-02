export array_normalization, convolve2d, gaussian_kernel_2d,
        gradient_edge_detector, gaussian_derivative_edge_detector, laplacian_edge_detector,
        sum_squared_difference, gen_gray_scale_picture, gen_discs, probability_contour_detection,
        group_contour_detection, image_to_graph, generate_edge_weight,
        pool_roi, pool_rois, hog;

#=

    Perception (Chapter 25 of the 4th edition): early image processing operators on gray-scale

    images, given as matrices of numbers indexed by [row, column]. The operators are written

    directly on arrays, without image processing libraries.

=#

"""
    array_normalization(array, range_min, range_max)

Return the array scaled linearly so that its minimum is 'range_min' and its maximum 'range_max'.
"""
function array_normalization(array::AbstractArray, range_min::Real, range_max::Real)
    local shifted = array .- minimum(array);
    # a constant array has no range to scale, and is mapped to 'range_min'
    iszero(maximum(shifted)) && return shifted .+ range_min;
    return shifted .* ((range_max - range_min) / maximum(shifted)) .+ range_min;
end

"""
    convolve2d(image, kernel)

Return the 2D convolution of the image with the kernel of equation (21.8) along both dimensions,
i.e., z_{i,j} = sum_{a,b} k_{a,b} x_{a+i-(m1+1)/2, b+j-(m2+1)/2} for a kernel of m1 rows and m2
columns, with the conventions of conv1D: the kernel is not flipped, the image is padded with
zeros, the result has the size of the image, and the extra element of an even side of the kernel
lies below and to the right.
"""
function convolve2d(image::AbstractMatrix, kernel::AbstractMatrix)
    local (n1, n2), (m1, m2) = size(image), size(kernel);
    local r, c = div(m1 + 1, 2), div(m2 + 1, 2);
    local result = zeros(n1, n2);
    for j in 1:n2, i in 1:n1, b in 1:m2, a in 1:m1
        if 1 <= a + i - r <= n1 && 1 <= b + j - c <= n2
            result[i, j] += kernel[a, b] * image[a + i - r, b + j - c];
        end
    end
    return result;
end

# the convolution of the image padded by replicating its border pixels, so that the frame of the
# image does not show up as an edge (zero padding makes a step at the border of a bright image)
function convolve2d_replicated(image::AbstractMatrix, kernel::AbstractMatrix)
    local (n1, n2), r = size(image), maximum(size(kernel));
    local padded = image[clamp.((1 - r):(n1 + r), 1, n1), clamp.((1 - r):(n2 + r), 1, n2)];
    return convolve2d(padded, kernel)[(r + 1):(r + n1), (r + 1):(r + n2)];
end

"""
    gaussian_kernel_2d(size=3, sigma=0.5)

Return a 'size' x 'size' Gaussian kernel with standard deviation 'sigma', normalized to sum to 1.
"""
function gaussian_kernel_2d(size::Int64=3, sigma::Real=0.5)
    local offsets = (fld(-size, 2) + 1):div(size, 2);
    local g = [exp(-(x^2 + y^2) / (2 * sigma^2)) for x in offsets, y in offsets];
    return g ./ sum(g);
end

"""
    gradient_edge_detector(image)

Return the edges of the image (section 25.3.1), found by the differences of the neighboring pixels
in the two directions and normalized in [0, 255].
"""
function gradient_edge_detector(image::AbstractMatrix)
    local y_edges = convolve2d_replicated(image, [1 -1]);
    local x_edges = convolve2d_replicated(image, reshape([1, -1], 2, 1));
    return array_normalization(x_edges .+ y_edges, 0, 255);
end

"""
    gaussian_derivative_edge_detector(image)

Return the edges of the image found by convolving it with the derivatives of a Gaussian kernel,
which smooth the noise while differentiating (section 25.3.1), normalized in [0, 255].
"""
function gaussian_derivative_edge_detector(image::AbstractMatrix)
    local g = gaussian_kernel_2d();
    local x_filter = convolve2d(g, [1 -1]);
    local y_filter = convolve2d(g, reshape([1, -1], 2, 1));
    return array_normalization(convolve2d_replicated(image, x_filter) .+ convolve2d_replicated(image, y_filter), 0, 255);
end

"""
    laplacian_edge_detector(image)

Return the edges of the image found by the Laplacian filter, normalized in [0, 255].
"""
function laplacian_edge_detector(image::AbstractMatrix)
    return array_normalization(convolve2d_replicated(image, [0 -1 0; -1 4 -1; 0 -1 0]), 0, 255);
end

"""
    sum_squared_difference(pic1, pic2; max_shift=30)

Return the displacement (dx, dy), within 'max_shift' pixels in each direction, that minimizes the
sum of the squared differences (SSD) between 'pic1' and 'pic2' shifted (cyclically) by it, and the
minimum SSD: the optical flow of a patch between two frames (section 25.3.3).
"""
function sum_squared_difference(pic1::AbstractMatrix, pic2::AbstractMatrix; max_shift::Int64=30)
    size(pic1) == size(pic2) || error("sum_squared_difference(): the pictures have different sizes!");
    local min_ssd, min_dxy = Inf, (0, 0);
    for dx in -max_shift:max_shift, dy in -max_shift:max_shift
        local ssd = sum((Float64.(pic1) .- circshift(pic2, (dx, dy))).^2);
        if (ssd < min_ssd)
            min_ssd, min_dxy = ssd, (dx, dy);
        end
    end
    return min_dxy, min_ssd;
end

"""
    gen_gray_scale_picture(size, level=3)

Return a 'size' x 'size' picture with 'level' gray levels, equally spaced in [0, 250], in nested
squares from the upper left corner.
"""
function gen_gray_scale_picture(size::Int64, level::Int64=3)
    level > 0 || error("gen_gray_scale_picture(): the level must be positive!");
    level == 1 && return zeros(size, size);
    return [Float64(div(250, level - 1) * div(max(x, y) * level, size)) for x in 0:(size - 1), y in 0:(size - 1)];
end

"""
    gen_discs(init_scale, scales=1)

Return, for each of the 'scales' scales (the size doubling each time from 'init_scale'), the 8 half
discs of a disc split at 4 angles, in pairs of opposite halves: lower and upper, right and left,
and the two pairs of opposite halves along the diagonals.
"""
function gen_discs(init_scale::Int64, scales::Int64=1)
    local discs = Vector{Vector{Matrix{Float64}}}();
    for m in 1:scales
        local scale = init_scale * m;
        local center = (scale - 1) / 2;
        local white = [((i - center)^2 + (j - center)^2 <= center^2) ? 255.0 : 0.0 for i in 0:(scale - 1), j in 0:(scale - 1)];
        local lower_half = copy(white);
        lower_half[1:div(scale - 1, 2), :] .= 0;
        local upper_half = lower_half[end:-1:1, end:-1:1];
        local tril = [(j <= i) ? white[i, j] : 0.0 for i in 1:scale, j in 1:scale];
        local triu = [(j >= i) ? white[i, j] : 0.0 for i in 1:scale, j in 1:scale];
        push!(discs, [lower_half, upper_half, permutedims(lower_half), permutedims(upper_half),
                    tril, triu, tril[end:-1:1, :], triu[end:-1:1, :]]);
    end
    return discs;
end

"""
    probability_contour_detection(image, discs; threshold=0)

Return the image of the contours (section 25.3.4) found by applying the pairs of half discs to
each region of the image: the center of a region is on a contour (255) when the difference of
the brightness under two opposite half discs exceeds 'threshold'.
"""
function probability_contour_detection(image::AbstractMatrix, discs::AbstractVector; threshold::Real=0)
    local res = zeros(size(image));
    local step = size(discs[1], 1);
    for x in 1:(size(image, 1) - step + 1), y in 1:(size(image, 2) - step + 1)
        local region = image[x:(x + step - 1), y:(y + step - 1)];
        local diff = [sum(region .* discs[d]) - sum(region .* discs[d + 1]) for d in 1:2:length(discs)];
        if (maximum(diff) > threshold)
            res[x + div(step, 2), y + div(step, 2)] = 255;
        end
    end
    return res;
end

"""
    group_contour_detection(image, cluster_num=2; iterations=10)

Segment the image (section 25.3.4) by k-means clustering of the brightness of its pixels into
'cluster_num' clusters, and return the image with each pixel replaced by the (rounded) center
of its cluster. The centers start equally spaced between the darkest and the brightest pixel.
"""
function group_contour_detection(image::AbstractMatrix, cluster_num::Int64=2; iterations::Int64=10)
    local pixels = vec(Float64.(image));
    # the centers start evenly spaced over the intensities (a single one at the darkest)
    local centers = (cluster_num == 1) ? [minimum(pixels)] : collect(range(minimum(pixels), stop=maximum(pixels), length=cluster_num));
    local labels = ones(Int64, length(pixels));
    for k in 1:iterations
        labels = [argmin(abs.(centers .- p)) for p in pixels];
        for c in 1:cluster_num
            local members = pixels[labels .== c];
            isempty(members) || (centers[c] = sum(members) / length(members));
        end
    end
    return reshape(round.(centers[labels]), size(image));
end

"""
    image_to_graph(image)

Return the graph of the pixels of the image, as a dictionary from each pixel (x, y) to its
neighbors below and to the right ('nothing' at the border), to segment the image by minimum cut.
"""
function image_to_graph(image::AbstractMatrix)
    local graph = Dict{Tuple{Int64, Int64}, Vector{Union{Nothing, Tuple{Int64, Int64}}}}();
    for x in 1:size(image, 1), y in 1:size(image, 2)
        graph[(x, y)] = [(x < size(image, 1)) ? (x + 1, y) : nothing, (y < size(image, 2)) ? (x, y + 1) : nothing];
    end
    return graph;
end

"""
    generate_edge_weight(image, v1, v2)

Return the weight of the edge between the pixels v1 and v2, which is large when they are similar.
"""
generate_edge_weight(image::AbstractMatrix, v1::Tuple, v2::Tuple) = 255 - abs(image[v1...] - image[v2...]);

"""
    pool_roi(feature_map, roi, pooled_height, pooled_width)

Return the max pooling (section 25.5, Faster R-CNN) of the region of interest of the feature map
(of size height x width x channels): 'roi' is [y_min, x_min, y_max, x_max] in fractions of the
height and of the width, and the region is divided in 'pooled_height' x 'pooled_width' areas.
"""
function pool_roi(feature_map::AbstractArray{T, 3}, roi::AbstractVector, pooled_height::Int64, pooled_width::Int64) where {T}
    local h, w = size(feature_map, 1), size(feature_map, 2);
    local h_start, w_start = floor(Int64, h * roi[1]), floor(Int64, w * roi[2]);
    local h_end, w_end = floor(Int64, h * roi[3]), floor(Int64, w * roi[4]);
    local region = feature_map[(h_start + 1):h_end, (w_start + 1):w_end, :];
    local h_step, w_step = div(h_end - h_start, pooled_height), div(w_end - w_start, pooled_width);
    local pooled = zeros(T, pooled_height, pooled_width);
    for i in 1:pooled_height, j in 1:pooled_width
        local rows = ((i - 1) * h_step + 1):((i < pooled_height) ? i * h_step : size(region, 1));
        local cols = ((j - 1) * w_step + 1):((j < pooled_width) ? j * w_step : size(region, 2));
        pooled[i, j] = maximum(region[rows, cols, :]);
    end
    return pooled;
end

"""
    pool_rois(feature_map, rois, pooled_height, pooled_width)

Return the ROI pooling of each region of interest of the feature map (see pool_roi()).
"""
pool_rois(feature_map::AbstractArray, rois::AbstractVector, pooled_height::Int64, pooled_width::Int64) =
    [pool_roi(feature_map, roi, pooled_height, pooled_width) for roi in rois];

# the gradient by central differences inside and one-sided differences at the border (numpy.gradient)
function image_gradient(image::AbstractMatrix, dim::Int64)
    local g = zeros(size(image));
    local n = size(image, dim);
    for k in 1:n
        local lo, hi = max(k - 1, 1), min(k + 1, n);
        local d = (selectdim(image, dim, hi) .- selectdim(image, dim, lo)) ./ (hi - lo);
        selectdim(g, dim, k) .= d;
    end
    return g;
end

"""
    hog(image; cell_size=8, bins=9, block_size=2)

Return the histogram of oriented gradients (HOG) descriptor of the image (Dalal and Triggs, 2005),
a feature for object recognition: the histograms of the unsigned orientations (in [0, 180) degrees)
of the gradients of each 'cell_size' x 'cell_size' cell, weighted by their magnitudes, normalized
over each block of 'block_size' x 'block_size' cells and concatenated.
"""
function hog(image::AbstractMatrix; cell_size::Int64=8, bins::Int64=9, block_size::Int64=2)
    local gy, gx = image_gradient(Float64.(image), 1), image_gradient(Float64.(image), 2);
    local magnitude = hypot.(gx, gy);
    local orientation = mod.(rad2deg.(atan.(gy, gx)), 180);
    local cells_y, cells_x = div(size(image, 1), cell_size), div(size(image, 2), cell_size);
    local bin_width = 180 / bins;
    local histograms = zeros(cells_y, cells_x, bins);
    for cy in 1:cells_y, cx in 1:cells_x
        local rows = ((cy - 1) * cell_size + 1):(cy * cell_size);
        local cols = ((cx - 1) * cell_size + 1):(cx * cell_size);
        for r in rows, c in cols
            local k = mod(floor(Int64, orientation[r, c] / bin_width), bins) + 1;
            histograms[cy, cx, k] += magnitude[r, c];
        end
    end
    local eps = 1e-5;
    local features = Float64[];
    for by in 1:(cells_y - block_size + 1), bx in 1:(cells_x - block_size + 1)
        local block = [histograms[y, x, k] for y in by:(by + block_size - 1) for x in bx:(bx + block_size - 1) for k in 1:bins];
        append!(features, block ./ sqrt(sum(block.^2) + eps^2));
    end
    return isempty(features) ? vec(permutedims(histograms, (3, 2, 1))) : features;
end
