using Test;

using aima;

#The following Agent tests are from the aima-python doctest

RVA = ReflexVacuumAgent();

@test execute(RVA.program, (aima.loc_A, "Clean")) == "Right";

@test execute(RVA.program, (aima.loc_B, "Clean")) == "Left";

@test execute(RVA.program, (aima.loc_A, "Dirty")) == "Suck";

@test execute(RVA.program, (aima.loc_B, "Dirty")) == "Suck";

TVE = TrivialVacuumEnvironment();

@test add_object(TVE, ModelBasedVacuumAgent()) == nothing;

@test run(TVE, steps=5) == nothing;

#=

    The following tests may fail sometimes because the tests check for the expected bounds.

    However, the results of tests that lie outside of expected bounds does not imply something is wrong.

=#

function colorize_testv_doctest_results(result::Bool)
    if (result)
        printstyled("Test Passed\n", color=:green, bold=true);
    else
        printstyled("Test Failed\n", color=:red, bold=true);
    end
end

envs = [TrivialVacuumEnvironment() for i in range(0, stop=(100 - 1))];

mbva_result = test_agent(ModelBasedVacuumAgent, 4, deepcopy(envs));
colorize_testv_doctest_results(7 < mbva_result < 11);
println("Expression: 7 < test_agent(ModelBasedVacuumAgent, 4, deepcopy(envs)) < 11");
println("Evaluated: 7 < ", mbva_result, " < 11");

refva_result = test_agent(ReflexVacuumAgent, 4, deepcopy(envs));
colorize_testv_doctest_results(5 < refva_result < 9);
println("Expression: 5 < test_agent(ReflexVacuumAgent, 4, deepcopy(envs)) < 9");
println("Evaluated: 5 < ", refva_result, " < 9");

tdva_result = test_agent(TableDrivenVacuumAgent, 4, deepcopy(envs));
colorize_testv_doctest_results(2 < tdva_result < 6);
println("Expression: 2 < test_agent(TableDrivenVacuumAgent, 4, deepcopy(envs)) < 6");
println("Evaluated: 2 < ", tdva_result, " < 6");

randva_result = test_agent(RandomVacuumAgent, 4, deepcopy(envs));
colorize_testv_doctest_results(0.5 < randva_result < 3);
println("Expression: 0.5 < test_agent(RandomVacuumAgent, 4, deepcopy(envs)) < 3");
println("Evaluated: 0.5 < ", randva_result, " < 3");

# A continuous world with a polygonal obstacle, as in aima-python
let world = ContinuousWorld(width=20, height=15)
    add_obstacle(world, [(1, 1), (4, 1), (2, 3)]);
    @test (world.width, world.height) == (20.0, 15.0);
    @test length(world.objects) == 1 && world.objects[1] isa PolygonObstacle;
    @test world.objects[1].coordinates == [(1.0, 1.0), (4.0, 1.0), (2.0, 3.0)];
end

# [Figure 2.1] an Agent runs its program on its percepts, it is alive and scores 0 when created
let agent = Agent(ReflexVacuumAgentProgram())
    @test isAlive(agent) && agent.performance == 0.0;
    @test execute(agent.program, (aima.loc_A, "Dirty")) == "Suck";
    setAlive(agent, false);
    @test !isAlive(agent);
end

# [Figure 2.7] the table-driven agent looks up its whole percept sequence (from the aima-python tests)
let table = Dict{Any, Any}(((aima.loc_A, "Clean"),) => "Right",
                            ((aima.loc_A, "Dirty"),) => "Suck",
                            ((aima.loc_B, "Clean"),) => "Left",
                            ((aima.loc_B, "Dirty"),) => "Suck",
                            ((aima.loc_B, "Dirty"), (aima.loc_B, "Clean")) => "Left",
                            ((aima.loc_B, "Dirty"), (aima.loc_B, "Clean"), (aima.loc_A, "Dirty")) => "Suck"),
    agent = Agent(TableDrivenAgentProgram(table_dict=table)),
    env = TrivialVacuumEnvironment()
    env.status[aima.loc_A] = "Dirty";
    env.status[aima.loc_B] = "Dirty";
    add_object(env, agent, location=aima.loc_B);
    run(env, steps=1);
    @test env.status == Dict(aima.loc_A => "Dirty", aima.loc_B => "Clean") && agent.location == aima.loc_B;
    run(env, steps=1);
    @test agent.location == aima.loc_A;
    run(env, steps=1);
    @test env.status == Dict(aima.loc_A => "Clean", aima.loc_B => "Clean");
    @test agent.program.percepts == [(aima.loc_B, "Dirty"), (aima.loc_B, "Clean"), (aima.loc_A, "Dirty")];
end

vacuum_rules = [Rule((aima.loc_A, "Dirty"), "Suck"), Rule((aima.loc_A, "Clean"), "Right"),
                Rule((aima.loc_B, "Dirty"), "Suck"), Rule((aima.loc_B, "Clean"), "Left")];

# [Figure 2.10] the simple reflex agent matches the state given by its percept against the rules
let program = SimpleReflexAgentProgram(vacuum_rules)
    @test execute(program, (aima.loc_A, "Clean")) == "Right";
    @test execute(program, (aima.loc_B, "Dirty")) == "Suck";
    local env = TrivialVacuumEnvironment();
    add_object(env, Agent(program));
    run(env, steps=4);
    @test env.status == Dict(aima.loc_A => "Clean", aima.loc_B => "Clean");
end

# [Figure 2.12] the model-based reflex agent updates its state from the last action and the percept
let program = ModelBasedReflexAgentProgram(nothing, nothing, vacuum_rules,
                                            (state, action, percept, model) -> percept)
    @test execute(program, (aima.loc_B, "Clean")) == "Left";
    @test program.state == (aima.loc_B, "Clean") && program.action == "Left";
    local env = TrivialVacuumEnvironment();
    add_object(env, Agent(program));
    run(env, steps=4);
    @test env.status == Dict(aima.loc_A => "Clean", aima.loc_B => "Clean");
end

# the random agent program chooses one of its actions
let program = RandomAgentProgram(["Right", "Left"])
    @test all(execute(program, (aima.loc_A, "Clean")) in ("Right", "Left") for i in 1:20);
    @test Set(execute(program, (aima.loc_A, "Clean")) for i in 1:100) == Set(["Right", "Left"]);
end

# Environment: an agent is added, acts on each step and is removed
let env = TrivialVacuumEnvironment(), agent = ReflexVacuumAgent()
    @test env isa Environment;
    add_object(env, agent, location=aima.loc_A);
    @test env.agents == [agent] && !is_done(env);
    env.status[aima.loc_A] = "Dirty";
    aima.step(env);
    @test env.status[aima.loc_A] == "Clean" && agent.performance == 10.0;
    delete_object(env, agent);
    @test isempty(env.agents) && is_done(env);
end

# XYEnvironment: a 10x10 grid with walls on its border, where an agent bumps into the walls
let env = XYEnvironment(), agent = Agent(RandomAgentProgram(["Forward"]))
    @test length(get_objects_at(env, (0, 0), Wall)) == 1 && some_objects_at(env, (9, 5), Wall);
    @test count(o -> o isa Wall, env.objects) == 36 && !some_objects_at(env, (5, 5), Wall);
    add_object(env, agent, location=(1, 1));
    agent.heading = (1, 0);
    execute_action(env, agent, "Forward");
    @test agent.location == (2, 1) && !agent.bump;
    execute_action(env, agent, "TurnRight");
    @test agent.heading == (0, -1);
    execute_action(env, agent, "Forward");
    @test agent.location == (2, 1) && agent.bump;
    @test any(occursin("Wall", p) for p in percept(env, agent)) && length(objects_near(env, (2, 1))) == 2;
end

# [Figure 7.2] the wumpus world: the percepts in the squares of the book and the effects of the actions
let env = WumpusEnvironment(), explorer = Explorer(RandomAgentProgram(["Forward"]))
    add_object(env, explorer);
    @test explorer.location == (1, 1) && explorer.heading == (1, 0) && percept(env, explorer) == String[];
    explorer.location = (2, 1);
    @test percept(env, explorer) == ["Breeze"];
    explorer.location = (1, 2);
    @test percept(env, explorer) == ["Stench"];
    explorer.location = (2, 3);
    @test Set(percept(env, explorer)) == Set(["Stench", "Breeze", "Glitter"]);
    execute_action(env, explorer, "Grab");
    @test any(x -> x isa Gold, explorer.holding) && !("Glitter" in percept(env, explorer));
    # facing west from [2, 3], the arrow kills the wumpus in [1, 3]
    explorer.heading = (-1, 0);
    execute_action(env, explorer, "Shoot");
    @test "Scream" in percept(env, explorer) && !any(w.alive for w in get_objects_at(env, (1, 3), Wumpus));
    execute_action(env, explorer, "Forward");
    @test explorer.alive && explorer.location == (1, 3);
    execute_action(env, explorer, "Forward");
    @test explorer.bump && explorer.location == (1, 3);
    explorer.location = (1, 1);
    execute_action(env, explorer, "Climb");
    @test is_done(env) && explorer.performance == 1000 - 5 - 9;
end

# walking into the pit of [3, 1] is fatal
let env = WumpusEnvironment(), explorer = Explorer(RandomAgentProgram(["Forward"]))
    add_object(env, explorer);
    run(env, steps=5);
    @test !explorer.alive && explorer.location == (3, 1) && explorer.performance == -1002;
end
