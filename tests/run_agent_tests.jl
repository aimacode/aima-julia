include("../aima.jl");

using Test;

using Main.aima;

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
