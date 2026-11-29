include("../aimajulia.jl");

using Test;

using Main.aimajulia;

#The following mdp tests are from the aima-python doctests

tm = Dict([Pair("A", Dict([Pair("a1", (0.3, "B")), Pair("a2", (0.7, "C"))])),
            Pair("B", Dict([Pair("a1", (0.5, "B")), Pair("a2", (0.5, "A"))])),
            Pair("C", Dict([Pair("a1", (0.9, "A")), Pair("a2", (0.1, "B"))]))]);

mdp = MarkovDecisionProcess("A", Set(["a1", "a2"]), Set(["C"]), tm, states=Set(["A","B","C"]));

@test (transition_model(mdp, "A", "a1") == (0.3, "B"));

@test (transition_model(mdp, "B", "a2") == (0.5, "A"));

@test (transition_model(mdp, "C", "a1") == (0.9, "A"));

let U = value_iteration(aimajulia.sequential_decision_environment, epsilon=0.01),
    expected = Dict((2, 3)=>0.486437, (2, 1)=>0.398102, (3, 1)=>0.509285, (1, 4)=>0.129589, (3, 3)=>0.795361, (1, 3)=>0.344613,
                    (3, 2)=>0.649581, (2, 4)=>-1.0, (1, 1)=>0.295435, (1, 2)=>0.253487, (3, 4)=>1.0)
    @test (Set(keys(U)) == Set(keys(expected)) && all(isapprox(U[s], expected[s], atol=1e-6) for s in keys(expected)));
end

pi = optimal_policy(aimajulia.sequential_decision_environment, value_iteration(aimajulia.sequential_decision_environment, epsilon=0.01));

@test (pi == Dict((2, 3)=>(1, 0), (2, 1)=>(1, 0), (3, 1)=>(0, 1), (1, 4)=>(0, -1), (3, 3)=>(0, 1), (1, 3)=>(1, 0), (3, 2)=>(0, 1), (2, 4)=>nothing, (1, 1)=>(1, 0), (1, 2)=>(0, 1), (3, 4)=>nothing));

@test isequal(to_arrows(aimajulia.sequential_decision_environment, pi), Union{Nothing, String}["v" ">" "v" "<"; "v" nothing "v" "."; ">" ">" ">" "."]);

@test (policy_iteration(aimajulia.sequential_decision_environment) == 
        Dict([Pair((2,3),(1,0)),
            Pair((2,1),(1,0)),
            Pair((3,1),(0,1)),
            Pair((1,4),(0,-1)),
            Pair((3,3),(0,1)),
            Pair((1,3),(1,0)),
            Pair((3,2),(0,1)),
            Pair((2,4),nothing),
            Pair((1,1),(1,0)),
            Pair((1,2),(0,1)),
            Pair((3,4),nothing)]));

