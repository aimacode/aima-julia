using Test;

using Random;

using aima;

# Exercises of chapter 2 (Intelligent Agents) of the 3rd edition, on the two-square vacuum world.

Random.seed!(2);

const squares = (aima.loc_A, aima.loc_B);

# Run the agent made by 'make_agent' for T steps from the given dirt and location, and return the
# agent with the history of (action, location, status) after each step.
function vacuum_history(make_agent::Function, status_A::String, status_B::String, location, T::Int64)
    local env = TrivialVacuumEnvironment();
    env.status[aima.loc_A] = status_A;
    env.status[aima.loc_B] = status_B;
    local agent = make_agent();
    add_object(env, agent, location=location);
    local history = [];
    for _ in 1:T
        local action = execute(agent.program, percept(env, agent));
        execute_action(env, agent, action);
        push!(history, (action, agent.location, copy(env.status)));
    end
    return agent, history;
end

# The performance measure of section 2.2.1: one point for each clean square at each time step,
# minus 'move_cost' for each movement.
book_score(history; move_cost::Int64=0) =
    sum(count(==("Clean"), values(status)) - ((action in ("Left", "Right")) ? move_cost : 0)
        for (action, location, status) in history);

# the same world as a pure model, the state being (location, dirt in A, dirt in B)
function model_step(state::Tuple, action::String)
    local loc, dA, dB = state;
    action == "Left" && return (1, dA, dB);
    action == "Right" && return (2, dA, dB);
    action == "Suck" && return (loc == 1) ? (1, false, dB) : (2, dA, false);
    return state;
end

const all_configurations = [(location, sA, sB) for location in squares for sA in ("Clean", "Dirty") for sB in ("Clean", "Dirty")];

@testset "ch02_ex2" begin
    # 2-Intelligent-Agent/ex_2
    # the reflex agent scores as the best of all the action sequences of the same length
    local T = 5;
    for (location, sA, sB) in all_configurations
        local agent, history = vacuum_history(ReflexVacuumAgent, sA, sB, location, T);
        local best = -Inf;
        for sequence in Iterators.product(fill(("Left", "Right", "Suck", "NoOp"), T)...)
            local state = ((location == aima.loc_A) ? 1 : 2, sA == "Dirty", sB == "Dirty");
            local score = 0;
            for action in sequence
                state = model_step(state, action);
                score = score + !state[2] + !state[3];
            end
            best = max(best, score);
        end
        @test book_score(history) == best;
    end
    # over 1000 steps, starting in A, as in the community answer
    for (sA, sB, expected) in [("Clean", "Clean", 2000), ("Dirty", "Clean", 2000), ("Clean", "Dirty", 1999), ("Dirty", "Dirty", 1998)]
        @test book_score(last(vacuum_history(ReflexVacuumAgent, sA, sB, aima.loc_A, 1000))) == expected;
    end
    # going to B first when both are dirty scores 1996, as in the community answer
    local plan = vcat(["Right", "Suck", "Left", "Suck"], fill("NoOp", 996));
    local state, score = (1, true, true), 0;
    for action in plan
        state = model_step(state, action);
        score = score + !state[2] + !state[3];
    end
    @test score == 1996;
end

@testset "ch02_ex11" begin
    # 2-Intelligent-Agent/ex_11
    local T = 7;
    for (location, sA, sB) in all_configurations
        local agent, history = vacuum_history(ReflexVacuumAgent, sA, sB, location, T);
        # the environment scores 10 for each square sucked clean and -1 for each move
        local previous = Dict(aima.loc_A => sA, aima.loc_B => sB);
        local recomputed = 0;
        for (action, loc, status) in history
            recomputed = recomputed + 10 * count(s -> previous[s] == "Dirty" && status[s] == "Clean", squares) -
                            ((action in ("Left", "Right")) ? 1 : 0);
            previous = status;
        end
        @test agent.performance == recomputed;
        @test length(history) == T;
    end
    # both dirty, starting in A: Suck, Right, Suck, Left, ... sees 1, 1, 2, 2, 2, 2, 2 clean squares
    local agent, history = vacuum_history(ReflexVacuumAgent, "Dirty", "Dirty", aima.loc_A, T);
    @test [h[1] for h in history[1:4]] == ["Suck", "Right", "Suck", "Left"];
    @test book_score(history) == 1 + 1 + 2 * (T - 2);
    # the reflex agent averages 1999.25 over the 8 configurations, as in the community answer
    @test sum(book_score(last(vacuum_history(ReflexVacuumAgent, sA, sB, location, 1000)))
                for (location, sA, sB) in all_configurations) / 8 == 1999.25;
end

@testset "ch02_ex12" begin
    # 2-Intelligent-Agent/ex_12
    local T = 1000;
    local scores = Float64[];
    for (location, sA, sB) in all_configurations
        local agent, history = vacuum_history(ReflexVacuumAgent, sA, sB, location, T);
        @test all(==("Clean"), values(last(history)[3]));
        push!(scores, book_score(history));
    end
    @test length(scores) == 8;
    # a dirty square under the agent costs nothing, a dirty square elsewhere costs 2 steps (1 if
    # the agent's own square is clean): the losses are 0, 0, 1 and 2 for each location
    @test sum(scores) / length(scores) == 2 * T - 3 / 4;
    @test sort(scores) == sort(repeat([2.0 * T, 2.0 * T, 2.0 * T - 1, 2.0 * T - 2], 2));
    # in the order (A, B, location) of the answer, with A before B and Clean before Dirty, as in
    # the community answer
    local ordered = [book_score(last(vacuum_history(ReflexVacuumAgent, sA, sB, location, T)))
                    for sA in ("Clean", "Dirty") for sB in ("Clean", "Dirty") for location in squares];
    @test ordered == [2000, 2000, 1999, 2000, 2000, 1999, 1998, 1998];
    @test sum(ordered) / 8 == 1999.25;
end

@testset "ch02_ex13" begin
    # 2-Intelligent-Agent/ex_13
    # with a penalty of one point for each move, the agent with state stops once both squares are clean
    local T = 10;
    for (location, sA, sB) in all_configurations
        local _, model_history = vacuum_history(ModelBasedVacuumAgent, sA, sB, location, T);
        local _, reflex_history = vacuum_history(ReflexVacuumAgent, sA, sB, location, T);
        local clean_at = findfirst(h -> all(==("Clean"), values(h[3])), model_history);
        # after both squares are known clean, it never moves again
        local known = findfirst(h -> h[1] == "NoOp", model_history);
        @test !(known === nothing) && known >= clean_at;
        @test all(h[1] == "NoOp" for h in model_history[known:end]);
        @test book_score(model_history, move_cost=1) >= book_score(reflex_history, move_cost=1);
    end
    # the reflex agent keeps moving, so it loses about one point per step
    local _, reflex_history = vacuum_history(ReflexVacuumAgent, "Clean", "Clean", aima.loc_A, T);
    @test book_score(reflex_history, move_cost=1) == 2 * T - T;
end

# The two-dimensional vacuum world of unknown geography: a room of the given size inside a border
# of walls, with inner walls and dirt.
function walled_room(width::Int64, height::Int64, inner_walls, dirt)
    local env = VacuumEnvironment();
    empty!(env.objects);
    empty!(env.agents);
    env.width, env.height = width, height;
    add_walls(env);
    for loc in inner_walls
        add_object(env, Wall(), location=loc);
    end
    for loc in dirt
        add_object(env, Dirt(), location=loc);
    end
    return env;
end

# the squares reachable from 'start' without crossing a wall
function reachable(env, start)
    local seen, frontier = Set([start]), [start];
    while (!isempty(frontier))
        local x, y = pop!(frontier);
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
            if (!(n in seen) && !some_objects_at(env, n, Wall))
                push!(seen, n);
                push!(frontier, n);
            end
        end
    end
    return seen;
end

# an agent program given by a function of the percept (status, bump)
struct PerceptFunctionProgram <: AgentProgram
    f::Function
end

aima.execute(p::PerceptFunctionProgram, percept::Tuple{Any, Any}) = p.f(percept);

# Place an agent facing east at 'loc', run the environment for 'steps' steps and return the
# set of the squares it visited.
function run_and_track(env, agent, loc, steps::Int64)
    agent.heading = (1, 0);
    add_object(env, agent, location=loc);
    local visited = Set([loc]);
    for _ in 1:steps
        aima.step(env);
        push!(visited, agent.location);
    end
    return visited;
end

deterministic_reflex(percept) = (percept[1] == "Dirty") ? "Suck" : ((percept[2] == "Bump") ? "TurnRight" : "Forward");

randomized_reflex(rng::AbstractRNG) =
    percept -> (percept[1] == "Dirty") ? "Suck" : rand(rng, ["Forward", "Forward", "TurnLeft", "TurnRight"]);

const room_layouts = [(6, 6, [], [(2, 2), (3, 3), (1, 4)]),
                    (7, 5, [(3, 1), (3, 2)], [(4, 1), (2, 3), (5, 3)]),
                    (8, 6, [(2, 2), (3, 2), (5, 3), (5, 4)], [(4, 3), (6, 1), (1, 4)])];

@testset "ch02_ex14" begin
    # 2-Intelligent-Agent/ex_14
    local rng = MersenneTwister(14);
    for (width, height, walls, dirt) in room_layouts
        local env = walled_room(width, height, walls, dirt);
        run_and_track(env, Agent(PerceptFunctionProgram(randomized_reflex(rng))), (1, 1), 3000);
        @test !any(some_objects_at(env, d, Dirt) for d in dirt);
    end
    # the deterministic reflex agent only follows the walls of an empty room, so it never
    # cleans the dirt in the middle
    local env = walled_room(6, 6, [], [(2, 2)]);
    local visited = run_and_track(env, Agent(PerceptFunctionProgram(deterministic_reflex)), (1, 1), 1000);
    @test some_objects_at(env, (2, 2), Dirt);
    @test !((2, 2) in visited);
end

# A reflex agent with state that uses only the dirt and bump percepts: it keeps its position
# relative to the start by dead reckoning and explores depth first, backtracking along its path.
function bump_only_explorer()
    # the turns go through the headings in this order, and the neighbors are tried east, west,
    # (0, -1), (0, 1), as in the answer
    local headings = [(1, 0), (0, 1), (-1, 0), (0, -1)];
    local tried = [(1, 0), (-1, 0), (0, -1), (0, 1)];
    local pos, heading = (0, 0), (1, 0);
    local visited, blocked = Set([(0, 0)]), Set{Tuple{Int64, Int64}}();
    local path, plan = Tuple{Int64, Int64}[], String[];
    local pending = nothing;
    local go = function(direction, backtracking)
        # the left turns (TurnLeft turns by +1 in the list of headings) to face the direction
        local d = mod(findfirst(==(direction), headings) - findfirst(==(heading), headings), 4);
        plan = vcat((d == 3) ? ["TurnRight"] : fill("TurnLeft", d), ["Forward"]);
        pending = (direction, backtracking);
    end
    local program;
    program = function(percept)
        local status, bump = percept;
        (status == "Dirty") && return "Suck";
        if (!isempty(plan))
            local action = popfirst!(plan);
            if (action == "TurnLeft")
                heading = aima.utils.turn_heading(heading, 1);
            elseif (action == "TurnRight")
                heading = aima.utils.turn_heading(heading, -1);
            end
            return action;
        end
        if (pending !== nothing)
            local direction, backtracking = pending;
            pending = nothing;
            local target = (pos[1] + direction[1], pos[2] + direction[2]);
            if (bump == "Bump")
                push!(blocked, target);
            else
                backtracking || push!(path, pos);
                pos = target;
                push!(visited, target);
            end
        end
        for direction in tried
            local n = (pos[1] + direction[1], pos[2] + direction[2]);
            if (!(n in visited) && !(n in blocked))
                go(direction, false);
                return program(percept);
            end
        end
        isempty(path) && return "NoOp";
        local back = pop!(path);
        go((back[1] - pos[1], back[2] - pos[2]), true);
        return program(percept);
    end
    return program;
end

@testset "ch02_ex15" begin
    # 2-Intelligent-Agent/ex_15
    local finished = [];
    for (width, height, walls, dirt) in room_layouts
        local env = walled_room(width, height, walls, dirt);
        local cells = reachable(env, (1, 1));
        # every reachable square is entered, every wall bumped and every square left at most a
        # few times, each move needing at most 3 turns
        local agent = Agent(PerceptFunctionProgram(bump_only_explorer()));
        agent.heading = (1, 0);
        add_object(env, agent, location=(1, 1));
        local visited, done = Set([(1, 1)]), nothing;
        for t in 1:(16 * length(cells))
            aima.step(env);
            push!(visited, agent.location);
            if (done === nothing && visited == cells && !any(some_objects_at(env, d, Dirt) for d in dirt))
                done = t;
            end
        end
        @test visited == cells;
        @test !any(some_objects_at(env, d, Dirt) for d in dirt);
        push!(finished, (length(cells), done));
    end
    # as in the community answer
    @test finished == [(16, 36), (13, 35), (20, 79)];
end
