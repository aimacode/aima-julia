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
