using Random
using LinearAlgebra

export om, poisson_sample, laplace_sample, multivariate_normal_sample,
        Researcher, Paper, Citation, generate_citation_world, random_name, random_title, noisy_text,
        SeismicEvent, SeismicDetection, great_circle_distance, uniform_earth, generate_seismic_world,
        Aircraft, Blip, generate_radar_world,
        FONT, generate_letters, render, render_noisy_image, generate_image,
        letter_bigram_model, generate_markov_letters;

#=

    The figures of chapter 15 are generative programs: each function below samples one possible

    world of the model with the given random number generator, so that a run can be repeated.

    Where the book leaves a part of the model unspecified (the grammar of citations, the physics

    of seismic waves, the font of a rendered letter), the functions use the simplest version that

    keeps the structure of the figure, and say so.

=#

"""
    poisson_sample(rng::AbstractRNG, lambda::Real)

Return a sample of the Poisson distribution of mean 'lambda', by Knuth's multiplication method
applied to chunks of the mean that do not underflow.
"""
function poisson_sample(rng::AbstractRNG, lambda::Real)
    local n::Int64 = 0;
    local remaining::Float64 = Float64(lambda);
    while (remaining > 0)
        local chunk::Float64 = min(remaining, 30.0);
        remaining = remaining - chunk;
        local limit::Float64 = exp(-chunk);
        local p::Float64 = rand(rng);
        while (p > limit)
            n = n + 1;
            p = p * rand(rng);
        end
    end
    return n;
end

"""
    laplace_sample(rng::AbstractRNG, mu::Real, b::Real)

Return a sample of the Laplace distribution of location 'mu' and scale 'b'.
"""
function laplace_sample(rng::AbstractRNG, mu::Real, b::Real)
    local u::Float64 = rand(rng) - 0.5;
    return mu - (b * sign(u) * log(1 - 2 * abs(u)));
end

"""
    multivariate_normal_sample(rng::AbstractRNG, mean::AbstractVector, covariance::AbstractMatrix)

Return a sample of the multivariate normal distribution N(mean, covariance).
"""
function multivariate_normal_sample(rng::AbstractRNG, mean::AbstractVector, covariance::AbstractMatrix)
    return mean .+ (cholesky(Symmetric(Array{Float64, 2}(covariance))).L * randn(rng, length(mean)));
end

"""
    om(rng::AbstractRNG, a::Real, b::Real)

Return a sample of the order-of-magnitude distribution OM(a, b) (Section 15.2), a discrete
log-normal whose values are about 10^a, give or take b orders of magnitude.
"""
function om(rng::AbstractRNG, a::Real, b::Real)
    return Int64(round(10^(a + (b * randn(rng)))));
end

const LOWERCASE_LETTERS = collect('a':'z');

#=

    Researcher, Paper, and Citation are the objects of the citation model (Fig. 15.5).

=#
struct Researcher
    name::String
    professor::Bool
end

struct Paper
    author::Researcher
    title::String
end

struct Citation
    cited_paper::Paper
    text::String
end

"""
    random_name(rng::AbstractRNG)

NamePrior(): return a capitalized surname of 4 to 9 letters.
"""
function random_name(rng::AbstractRNG)
    return uppercasefirst(String(rand(rng, LOWERCASE_LETTERS, rand(rng, 4:9))));
end

"""
    random_title(rng::AbstractRNG)

PaperTitlePrior(): return a title of 2 to 6 words of 3 to 8 letters.
"""
function random_title(rng::AbstractRNG)
    return uppercasefirst(join((String(rand(rng, LOWERCASE_LETTERS, rand(rng, 3:8))) for i in 1:rand(rng, 2:6)), " "));
end

"""
    noisy_text(rng::AbstractRNG, text::String; p_typo::Float64=0.02)

Return the given text with each letter replaced by a random one with probability 'p_typo'.
"""
function noisy_text(rng::AbstractRNG, text::String; p_typo::Float64=0.02)
    return String(collect((isletter(c) && (rand(rng) < p_typo)) ? rand(rng, LOWERCASE_LETTERS) : c for c in text));
end

"""
    generate_citation_world(rng::AbstractRNG; n_citations::Int64=10)

Sample a world of the open-universe probability model for citation information extraction
(Fig. 15.5) and return its researchers, papers, and citations: #Researcher ~ OM(3, 1), each
researcher is a professor with probability 0.2 and has #Paper ~ OM(1.5, 0.5) papers if a
professor and OM(1, 0.5) otherwise, and each citation cites a paper chosen uniformly. The text
of a citation stands in for the HMM grammar of the figure: the author's name and the title,
with a typo now and then.
"""
function generate_citation_world(rng::AbstractRNG; n_citations::Int64=10)
    local researchers::Array{Researcher, 1} = [Researcher(random_name(rng), rand(rng) < 0.2) for i in 1:max(1, om(rng, 3, 1))];
    local papers::Array{Paper, 1} = Array{Paper, 1}();
    for r in researchers
        for i in 1:max(0, (r.professor ? om(rng, 1.5, 0.5) : om(rng, 1, 0.5)))
            push!(papers, Paper(r, random_title(rng)));
        end
    end
    local citations::Array{Citation, 1} = Array{Citation, 1}();
    for i in 1:(isempty(papers) ? 0 : n_citations)
        local p::Paper = rand(rng, papers);
        push!(citations, Citation(p, noisy_text(rng, p.author.name * ". " * p.title * ".")));
    end
    return researchers, papers, citations;
end

#=

    SeismicEvent and SeismicDetection are the objects of the simplified NET-VISA model (Fig. 15.6);

    the event of a noise detection is 'nothing'.

=#
struct SeismicEvent
    time::Float64
    earthquake::Bool
    location::Tuple{Float64, Float64}       # (latitude, longitude) in degrees
    depth::Float64
    magnitude::Float64
end

struct SeismicDetection
    station::Int64
    event::Union{Nothing, SeismicEvent}
    onset_time::Float64
    amplitude::Float64
end

const EARTH_RADIUS = 6371.0;    # km
const P_WAVE_SPEED = 8.0;       # km/s, a single constant speed stands in for the travel-time model GeoTT

"""
    great_circle_distance(location_1::Tuple, location_2::Tuple)

Return the distance in km between two (latitude, longitude) points given in degrees.
"""
function great_circle_distance(location_1::Tuple, location_2::Tuple)
    local lat_1::Float64, lon_1::Float64 = deg2rad(location_1[1]), deg2rad(location_1[2]);
    local lat_2::Float64, lon_2::Float64 = deg2rad(location_2[1]), deg2rad(location_2[2]);
    local c::Float64 = (sin(lat_1) * sin(lat_2)) + (cos(lat_1) * cos(lat_2) * cos(lon_1 - lon_2));
    return EARTH_RADIUS * acos(clamp(c, -1.0, 1.0));
end

"""
    uniform_earth(rng::AbstractRNG)

Return a point (latitude, longitude) uniformly distributed on the surface of the earth.
"""
function uniform_earth(rng::AbstractRNG)
    return (rad2deg(asin((2 * rand(rng)) - 1)), (360 * rand(rng)) - 180);
end

"""
    generate_seismic_world(rng::AbstractRNG, stations::AbstractVector; T::Float64=3600.0, event_rate::Float64=1/1800, noise_rate::Float64=1/600, spatial_prior::Function=uniform_earth)

Sample a world of the simplified NET-VISA model (Fig. 15.6) over T seconds and return its
seismic events and detections: #SeismicEvents ~ Poisson(T * event_rate), each an earthquake
with probability 0.999, located by spatial_prior(rng) if so (uniform on earth by default) and
anywhere otherwise, with an Exponential(log 10) magnitude; each station (a (latitude, longitude)
point) detects an event with a logistic probability in magnitude, depth, and distance, and
records #Detections ~ Poisson(T * noise_rate) noise detections. A detection has an onset time
(the event time plus the travel time plus Laplace noise) and an amplitude; the simplifications
are one phase, a constant wave speed, and no azimuth or slowness.
"""
function generate_seismic_world(rng::AbstractRNG, stations::AbstractVector; T::Float64=3600.0, event_rate::Float64=1/1800,
                                noise_rate::Float64=1/600, spatial_prior::Function=uniform_earth)
    local events::Array{SeismicEvent, 1} = Array{SeismicEvent, 1}();
    for i in 1:poisson_sample(rng, T * event_rate)
        local earthquake::Bool = rand(rng) < 0.999;
        push!(events, SeismicEvent(T * rand(rng), earthquake,
                                    earthquake ? spatial_prior(rng) : uniform_earth(rng),
                                    earthquake ? 700 * rand(rng) : 0.0,
                                    randexp(rng) / log(10)));
    end
    local detections::Array{SeismicDetection, 1} = Array{SeismicDetection, 1}();
    for (s, site) in enumerate(stations)
        for e in events
            local d::Float64 = great_circle_distance(e.location, site);
            local p_detect::Float64 = 1 / (1 + exp(-((2.0 * e.magnitude) - (0.001 * e.depth) - (0.0005 * d))));
            if (rand(rng) < p_detect)
                push!(detections, SeismicDetection(s, e, e.time + (d / P_WAVE_SPEED) + laplace_sample(rng, 0, 1),
                                                    exp(e.magnitude - (d / 5000) + (0.5 * randn(rng)))));
            end
        end
        for i in 1:poisson_sample(rng, T * noise_rate)
            push!(detections, SeismicDetection(s, nothing, T * rand(rng), exp(-1 + (0.5 * randn(rng)))));
        end
    end
    return events, detections;
end

#=

    Aircraft and Blip are the objects of the radar tracking model (Fig. 15.9): an aircraft keeps

    its state (x, y, vx, vy) at each time step of its flight, and the source of a false alarm is

    'nothing'.

=#
struct Aircraft
    entry_time::Int64
    track::Dict{Int64, Array{Float64, 1}}
end

struct Blip
    time::Int64
    source::Union{Nothing, Aircraft}
    z::Array{Float64, 1}
end

"""
    generate_radar_world(rng::AbstractRNG, T::Int64; aircraft_rate=0.3, exit_prob=0.1, false_alarm_rate=1.0, F=nothing, sigma_x=nothing, H=nothing, sigma_z=nothing, region=((0, 100), (0, 100)), detection_prob=(x -> 0.9))

Sample the time steps 1 to T of the open-universe model for radar tracking (Fig. 15.9) and
return the aircraft and the blips: at each step #Aircraft ~ Poisson(aircraft_rate) aircraft
enter at a uniform position with zero velocity, every aircraft in flight exits with
probability exit_prob, moves by the linear-Gaussian model X_t ~ N(F X_{t-1}, sigma_x), and
produces a blip with probability detection_prob(X), observed as Z ~ N(H X, sigma_z); and
#Blip ~ Poisson(false_alarm_rate) false alarms per step appear uniformly in the region.
"""
function generate_radar_world(rng::AbstractRNG, T::Int64; aircraft_rate::Float64=0.3, exit_prob::Float64=0.1, false_alarm_rate::Float64=1.0,
                            F::Union{Nothing, AbstractMatrix}=nothing, sigma_x::Union{Nothing, AbstractMatrix}=nothing,
                            H::Union{Nothing, AbstractMatrix}=nothing, sigma_z::Union{Nothing, AbstractMatrix}=nothing,
                            region::Tuple=((0, 100), (0, 100)), detection_prob::Function=(x -> 0.9))
    F = (F === nothing) ? [1.0 0.0 1.0 0.0; 0.0 1.0 0.0 1.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0] : F;
    sigma_x = (sigma_x === nothing) ? Array{Float64, 2}(Diagonal([0.1, 0.1, 0.5, 0.5])) : sigma_x;
    H = (H === nothing) ? [1.0 0.0 0.0 0.0; 0.0 1.0 0.0 0.0] : H;
    sigma_z = (sigma_z === nothing) ? Array{Float64, 2}(I, 2, 2) : sigma_z;
    local x_0, x_1 = region[1];
    local y_0, y_1 = region[2];
    local aircraft::Array{Aircraft, 1} = Array{Aircraft, 1}();
    local in_flight::Array{Aircraft, 1} = Array{Aircraft, 1}();
    local blips::Array{Blip, 1} = Array{Blip, 1}();
    for t in 1:T
        for a in copy(in_flight)
            if (rand(rng) < exit_prob)
                filter!(x -> !(x === a), in_flight);
            else
                a.track[t] = multivariate_normal_sample(rng, F * a.track[t - 1], sigma_x);
            end
        end
        for i in 1:poisson_sample(rng, aircraft_rate)
            local a::Aircraft = Aircraft(t, Dict(t=>[x_0 + ((x_1 - x_0) * rand(rng)), y_0 + ((y_1 - y_0) * rand(rng)), 0.0, 0.0]));
            push!(aircraft, a);
            push!(in_flight, a);
        end
        for a in in_flight
            if (rand(rng) < detection_prob(a.track[t]))
                push!(blips, Blip(t, a, multivariate_normal_sample(rng, H * a.track[t], sigma_z)));
            end
        end
        for i in 1:poisson_sample(rng, false_alarm_rate)
            push!(blips, Blip(t, nothing, [x_0 + ((x_1 - x_0) * rand(rng)), y_0 + ((y_1 - y_0) * rand(rng))]));
        end
    end
    return aircraft, blips;
end

# A 3 x 5 pixel font for the lowercase letters, one string of 15 bits per letter, row by row
const FONT = Dict{Char, String}(zip('a':'z', [
    "010101111101101", "110101110101110", "011100100100011", "110101101101110", "111100110100111",
    "111100110100100", "011100101101011", "101101111101101", "111010010010111", "001001001101010",
    "101101110101101", "100100100100111", "101111111101101", "110101101101101", "010101101101010",
    "110101110100100", "010101101011001", "110101110101101", "011100010001110", "111010010010010",
    "101101101101111", "101101101101010", "101101111111101", "101101010101101", "101101010010010",
    "111001010100111"]));

"""
    generate_letters(rng::AbstractRNG, lambda::Real; alphabet::AbstractVector=LOWERCASE_LETTERS)

GENERATE-LETTERS (Fig. 15.11): return n ~ Poisson(lambda) letters, each chosen uniformly.
"""
function generate_letters(rng::AbstractRNG, lambda::Real; alphabet::AbstractVector=LOWERCASE_LETTERS)
    return [rand(rng, alphabet) for i in 1:poisson_sample(rng, lambda)];
end

"""
    render(letters::AbstractVector, width::Int64, height::Int64; text_top::Int64=10, text_left::Int64=10)

RENDER: return a clean image with 'width' rows and 'height' columns (the book's names), 1.0
where a letter of the 3 x 5 font is drawn and 0.0 elsewhere; the text starts below the first
'text_top' rows and right of the first 'text_left' columns, and the letters that do not fit
are cut.
"""
function render(letters::AbstractVector, width::Int64, height::Int64; text_top::Int64=10, text_left::Int64=10)
    local image::Array{Float64, 2} = zeros(width, height);
    for (k, letter) in enumerate(letters)
        local glyph::Array{Float64, 2} = permutedims(reshape([parse(Float64, string(b)) for b in FONT[letter]], 3, 5));
        local left::Int64 = text_left + (4 * (k - 1));
        for i in 1:5, j in 1:3
            if ((text_top + i <= width) && (left + j <= height))
                image[text_top + i, left + j] = glyph[i, j];
            end
        end
    end
    return image;
end

"""
    render_noisy_image(rng::AbstractRNG, letters::AbstractVector, width::Int64, height::Int64)

RENDER-NOISY-IMAGE: return the clean rendering plus Gaussian noise at every pixel, with a
variance drawn uniformly from 0.1 to 1.
"""
function render_noisy_image(rng::AbstractRNG, letters::AbstractVector, width::Int64, height::Int64)
    local clean_image::Array{Float64, 2} = render(letters, width, height, text_top=10, text_left=10);
    local noise_variance::Float64 = 0.1 + (0.9 * rand(rng));
    return clean_image .+ (sqrt(noise_variance) .* randn(rng, width, height));
end

"""
    generate_image(rng::AbstractRNG)

GENERATE-IMAGE (Fig. 15.11): return about 10 letters and their rendering as a noisy 32 x 128
image; the letters are returned too, so that inference can be checked against them.
"""
function generate_image(rng::AbstractRNG)
    local letters::AbstractVector = generate_letters(rng, 10);
    return letters, render_noisy_image(rng, letters, 32, 128);
end

"""
    letter_bigram_model(words::AbstractVector)

Return MARKOV-INITIAL and MARKOV-TRANSITION estimated from the given words: the distribution
of the first letters, and for each letter the distribution of the letter that follows it.
"""
function letter_bigram_model(words::AbstractVector)
    local lowercase_words::Array{String, 1} = [lowercase(w) for w in words if (!isempty(w) && all(c -> isascii(c) && isletter(c), w))];
    local normalize_counts::Function = (function(counts::Dict{Char, Int64})
                                            local total::Int64 = sum(values(counts));
                                            return Dict{Char, Float64}(c=>(n / total) for (c, n) in counts);
                                        end);
    local initial::Dict{Char, Int64} = Dict{Char, Int64}();
    local transition::Dict{Char, Dict{Char, Int64}} = Dict{Char, Dict{Char, Int64}}();
    for w in lowercase_words
        local letters::Array{Char, 1} = collect(w);
        initial[letters[1]] = get(initial, letters[1], 0) + 1;
        for (a, b) in zip(letters[1:(end - 1)], letters[2:end])
            local counts::Dict{Char, Int64} = get!(transition, a, Dict{Char, Int64}());
            counts[b] = get(counts, b, 0) + 1;
        end
    end
    return normalize_counts(initial), Dict{Char, Dict{Char, Float64}}(a=>normalize_counts(c) for (a, c) in transition);
end

function sample_letter(rng::AbstractRNG, distribution::Dict{Char, Float64})
    local letters::Array{Char, 1} = sort(collect(keys(distribution)));
    local u::Float64 = rand(rng) * sum(values(distribution));
    for c in letters
        u = u - distribution[c];
        if (u < 0)
            return c;
        end
    end
    return last(letters);
end

"""
    generate_markov_letters(rng::AbstractRNG, lambda::Real, initial::Dict{Char, Float64}, transition::Dict{Char, Dict{Char, Float64}})

GENERATE-MARKOV-LETTERS (Fig. 15.15): return n ~ Poisson(lambda) letters, the first drawn from
'initial' and each next one from the transition distribution of the letter before it (from
'initial' again after a letter with no recorded successor).
"""
function generate_markov_letters(rng::AbstractRNG, lambda::Real, initial::Dict{Char, Float64}, transition::Dict{Char, Dict{Char, Float64}})
    local letters::Array{Char, 1} = Array{Char, 1}();
    local letter_probs::Dict{Char, Float64} = initial;
    for i in 1:poisson_sample(rng, lambda)
        push!(letters, sample_letter(rng, letter_probs));
        letter_probs = get(transition, last(letters), initial);
    end
    return letters;
end
