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

using Random;

Random.seed!(1);

envs = [TrivialVacuumEnvironment() for i in range(0, stop=(100 - 1))];

mbva_result = test_agent(ModelBasedVacuumAgent, 4, deepcopy(envs));
@test 7 < mbva_result < 11;

refva_result = test_agent(ReflexVacuumAgent, 4, deepcopy(envs));
@test 5 < refva_result < 9;

@test mbva_result >= refva_result;

tdva_result = test_agent(TableDrivenVacuumAgent, 4, deepcopy(envs));
# the table covers every percept sequence that can occur before both squares are
# clean, so the table-driven agent scores as the model-based one
@test tdva_result == mbva_result;

# the score of the random agent on 100 environments spreads from about 0.3 to 3.1, so it is averaged
# over 1000 environments with a seeded generator, where it stays within 1.3 and 2.0 on many seeds
let rng = MersenneTwister(1)
    local randva_result = test_agent(() -> RandomVacuumAgent(rng=rng), 4, [TrivialVacuumEnvironment() for i in 1:1000]);
    @test 1.0 < randva_result < 2.3;
end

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

# Edge cases

# a table without the percept sequence, or an empty table, gives no action
let program = TableDrivenAgentProgram()
    @test execute(program, (aima.loc_A, "Dirty")) == "NoOp";
end
let agent = TableDrivenVacuumAgent()
    for p in [(aima.loc_A, "Clean"), (aima.loc_B, "Clean"), (aima.loc_A, "Clean"), (aima.loc_B, "Clean")]
        execute(agent.program, p);
    end
    # a sequence longer than any in the table
    @test execute(agent.program, (aima.loc_A, "Clean")) == "NoOp";
end

# a random agent with a single action always takes it
let program = RandomAgentProgram(["Suck"])
    @test all(execute(program, (aima.loc_A, "Clean")) == "Suck" for _ in 1:10);
end

# in a world already clean the model-based agent looks at the other square, then stops
let env = TrivialVacuumEnvironment(), agent = ModelBasedVacuumAgent()
    env.status[aima.loc_A] = "Clean";
    env.status[aima.loc_B] = "Clean";
    add_object(env, agent, location=aima.loc_A);
    run(env, steps=5);
    @test agent.location == aima.loc_B && agent.performance == -1.0;
    # while the reflex agent keeps moving
    local reflex = ReflexVacuumAgent();
    delete_object(env, agent);
    add_object(env, reflex, location=aima.loc_A);
    run(env, steps=5);
    @test reflex.performance == -5.0;
end

# sucking a clean square scores nothing, and running 0 steps changes nothing
let env = TrivialVacuumEnvironment(), agent = Agent(RandomAgentProgram(["Suck"]))
    env.status[aima.loc_A] = "Clean";
    add_object(env, agent, location=aima.loc_A);
    run(env, steps=0);
    @test agent.performance == 0.0;
    run(env, steps=3);
    @test agent.performance == 0.0 && env.status[aima.loc_A] == "Clean";
end

# an environment without agents is done
@test is_done(TrivialVacuumEnvironment()) && is_done(XYEnvironment());

# the wumpus world: climbing out away from [1, 1] does nothing, and with no arrow left shooting costs only the step
let env = WumpusEnvironment(), explorer = Explorer(RandomAgentProgram(["Forward"]))
    add_object(env, explorer);
    explorer.location = (2, 1);
    execute_action(env, explorer, "Climb");
    @test !is_done(env) && explorer.performance == -1;
    execute_action(env, explorer, "Shoot");
    @test explorer.performance == -1 - 1 - 9;
    execute_action(env, explorer, "Shoot");
    @test explorer.performance == -1 - 1 - 9 - 1 && !env.scream;
end

# an agent program that does nothing, to move an agent by hand
struct IdleAgentProgram <: AgentProgram end

aima.execute(::IdleAgentProgram, percept) = nothing;

# [Exercise 4.12] a PolygonObstacle clips segments, and the PolygonWorld moves an agent along a
# vector until the first obstacle, rewards it at the goal and teleports it outside the obstacles
let square = PolygonObstacle([(1, 1), (3, 1), (3, 3), (1, 3)])
    @test polygon_contains(square, (2, 2)) && !polygon_contains(square, (1, 2)) && !polygon_contains(square, (4, 2));
    @test isapprox(polygon_entry(square, (0, 2), (4, 2)), 0.25);
    @test polygon_entry(square, (1, 1), (3, 1)) === nothing && polygon_entry(square, (0, 0), (1, 1)) === nothing;
    local world = PolygonWorld([[(1, 1), (3, 1), (3, 3), (1, 3)]], (4, 2), rng=MersenneTwister(1));
    local agent = Agent(IdleAgentProgram());
    add_object(world, agent, location=(0.0, 2.0));
    @test sort(percept(world, agent)) == [(1.0, -1.0), (1.0, 1.0)];
    execute_action(world, agent, (4, 0));   # stopped by the square
    @test all(isapprox.(agent.location, (1.0, 2.0))) && isapprox(agent.performance, -1.0);
    agent.location = (4.0, 2.0);
    execute_action(world, agent, (0, 0));   # at the goal: reward and teleport
    @test world.goals_reached == 1 && isapprox(agent.performance, 999.0);
    @test agent.location != (4.0, 2.0) && !polygon_contains(square, agent.location);
end

# [Figures 2.10 and 2.12] when no rule matches the state, or there are no rules, the reflex agents do
# nothing, and when two rules match the first one is applied
let program = SimpleReflexAgentProgram(vacuum_rules)
    @test execute(program, ((5, 5), "Dirty")) == "NoOp";
    @test execute(SimpleReflexAgentProgram(Rule[]), (aima.loc_A, "Dirty")) == "NoOp";
    local tied = SimpleReflexAgentProgram([Rule((aima.loc_A, "Dirty"), "Right"), Rule((aima.loc_A, "Dirty"), "Suck")]);
    @test execute(tied, (aima.loc_A, "Dirty")) == "Right";
end
let program = ModelBasedReflexAgentProgram(nothing, nothing, vacuum_rules, (state, action, percept, model) -> percept)
    @test execute(program, ((5, 5), "Dirty")) == "NoOp" && program.action == "NoOp";
    local tied = ModelBasedReflexAgentProgram(nothing, nothing,
                                                [Rule((aima.loc_B, "Clean"), "Suck"), Rule((aima.loc_B, "Clean"), "Left")],
                                                (state, action, percept, model) -> percept);
    @test execute(tied, (aima.loc_B, "Clean")) == "Suck";
end

# a random agent program without actions, and an agent created without a program, do nothing
@test execute(RandomAgentProgram(String[]), (aima.loc_A, "Dirty")) == "NoOp";
let env = TrivialVacuumEnvironment(), agent = Agent()
    env.status[aima.loc_A] = "Dirty";
    add_object(env, agent, location=aima.loc_A);
    run(env, steps=3);
    @test agent.performance == 0.0 && agent.location == aima.loc_A && env.status[aima.loc_A] == "Dirty";
end

# [Figure 2.3] in a world already clean the table-driven agent moves once, then finds no entry for
# its percept sequence and does nothing
let env = TrivialVacuumEnvironment(), agent = TableDrivenVacuumAgent()
    env.status[aima.loc_A] = "Clean";
    env.status[aima.loc_B] = "Clean";
    add_object(env, agent, location=aima.loc_A);
    run(env, steps=4);
    @test agent.location == aima.loc_B && agent.performance == -1.0;
    @test env.status == Dict(aima.loc_A => "Clean", aima.loc_B => "Clean");
end

# the environment simulator does not step an environment that is done: a dead agent never acts
let env = TrivialVacuumEnvironment(), agent = ReflexVacuumAgent()
    env.status[aima.loc_A] = "Dirty";
    add_object(env, agent, location=aima.loc_A);
    setAlive(agent, false);
    @test is_done(env);
    run(env, steps=5);
    @test agent.performance == 0.0 && env.status[aima.loc_A] == "Dirty";
end
