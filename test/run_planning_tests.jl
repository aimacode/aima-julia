using Test;

using aima;

#The following planning tests are from the aima-python doctests

precondition = (map(expr, ["P(x)", "Q(y, z)"]), [expr("Q(x)")]);

effect = ([expr("Q(x)")], [expr("P(x)")]);

plan_action = PlanningAction(expr("A(x, y, z)"), precondition, effect);

arguments = map(expr, ["A", "B", "C"]);

@test (substitute(plan_action, expr("P(x, z, y)"), (arguments...,)) == expr("P(A, C, B)"));

test_planning_kb = FirstOrderLogicKnowledgeBase(map(expr, ["P(A)", "Q(B, C)", "R(D)"]));

@test check_precondition(plan_action, test_planning_kb, (arguments...,));

execute_action(plan_action, test_planning_kb, (arguments...,));

# Found no valid substitutions!
@test (length(ask(test_planning_kb, expr("P(A)"))) == 0);

# Found valid substitutions!
@test (length(ask(test_planning_kb, expr("Q(A)"))) != 0);

# Found valid substitutions!
@test (length(ask(test_planning_kb, expr("Q(A)"))) != 0);

@test (!check_precondition(plan_action, test_planning_kb, (arguments...,)));

air_cargo = air_cargo_pddl();

@test (goal_test(air_cargo) == false);

for action in map(expr, ("Load(C1, P1, SFO)", "Fly(P1, SFO, JFK)", "Unload(C1, P1, JFK)",
                        "Load(C2, P2, JFK)", "Fly(P2, JFK, SFO)", "Unload(C2, P2, SFO)"))
    execute_action(air_cargo, action);
end

@test goal_test(air_cargo);

air_cargo = air_cargo_pddl();

@test (goal_test(air_cargo) == false);

for action in map(expr, ("Load(C2, P2, JFK)", "Fly(P2, JFK, SFO)", "Unload(C2, P2, SFO)",
                        "Load(C1, P1, SFO)", "Fly(P1, SFO, JFK)", "Unload(C1, P1, JFK)"))
	execute_action(air_cargo, action);
end

@test goal_test(air_cargo);

spare_tire = spare_tire_pddl();

@test (goal_test(spare_tire) == false);

for action in map(expr, ("Remove(Flat, Axle)", "Remove(Spare, Trunk)", "PutOn(Spare, Axle)"))
    execute_action(spare_tire, action);
end

@test goal_test(spare_tire);

three_block_tower = three_block_tower_pddl();

@test (goal_test(three_block_tower) == false);

for action in map(expr, ("MoveToTable(C, A)", "Move(B, Table, C)", "Move(A, Table, B)"))
    execute_action(three_block_tower, action);
end

@test goal_test(three_block_tower);

have_cake_and_eat_cake_too = have_cake_and_eat_cake_too_pddl();

@test (goal_test(have_cake_and_eat_cake_too) == false);

for action in map(expr, ("Eat(Cake)", "Bake(Cake)"))
    execute_action(have_cake_and_eat_cake_too, action);
end

@test goal_test(have_cake_and_eat_cake_too);

spare_tire = spare_tire_pddl();

negated_kb = FirstOrderLogicKnowledgeBase([expr("At(Flat, Trunk)")]);

spare_tire_graph = PlanningGraph(spare_tire, negated_kb);

untouched_graph_levels_count = length(spare_tire_graph.levels);

expand_graph(spare_tire_graph);

@test (untouched_graph_levels_count == (length(spare_tire_graph.levels) - 1));

# Apply graphplan() to spare tire planning problem.

spare_tire = spare_tire_pddl();

negated_kb = FirstOrderLogicKnowledgeBase([expr("At(Flat, Trunk)")]);

spare_tire_gp = GraphPlanProblem(spare_tire, negated_kb);

@test (!(typeof(graphplan(spare_tire_gp, ([expr("At(Spare, Axle)"), expr("At(Flat, Ground)")], []))) <: Nothing));

doubles_tennis = doubles_tennis_pddl();

@test (goal_test(doubles_tennis) == false);

for action in map(expr, ["Go(A, LeftBaseLine, RightBaseLine)", "Hit(A, RightBaseLine, Ball)", "Go(A, RightBaseLine, LeftNet)"])
    execute_action(doubles_tennis, action);
end

@test goal_test(doubles_tennis);

# Create dictionary representation of possible refinements for "going to San Francisco airport HLA" (Fig. 11.4).
go_to_sfo_refinements_dict = Dict([Pair("HLA", ["Go(Home,SFO)", "Go(Home,SFO)", "Drive(Home, SFOLongTermParking)", "Shuttle(SFOLongTermParking, SFO)", "Taxi(Home, SFO)"]),
                                    Pair("steps", [["Drive(Home, SFOLongTermParking)", "Shuttle(SFOLongTermParking, SFO)"], ["Taxi(Home, SFO)"], [], [], []]),
                                    Pair("precondition_positive", [["At(Home), Have(Car)"], ["At(Home)"], ["At(Home)", "Have(Car)"], ["At(SFOLongTermParking)"], ["At(Home)"]]),
                                    Pair("precondition_negated", [[], [], [], [], []]),
                                    Pair("effect_add_list", [["At(SFO)"], ["At(SFO)"], ["At(SFOLongTermParking)"], ["At(SFO)"], ["At(SFO)"]]),
                                    Pair("effect_delete_list", [["At(Home)"], ["At(Home)"], ["At(Home)"], ["At(SFOLongTermParking)"], ["At(Home)"]])
                                    ]);

# Base.Test tests for refinements().
function test_refinement_goal_test(kb::FirstOrderLogicKnowledgeBase)
    return ask(kb, expr("At(SFO)"));
end

refinement_lib = Dict([Pair("HLA", ["Go(Home, SFO)", "Taxi(Home, SFO)"]),
                        Pair("steps", [["Taxi(Home, SFO)"], []]),
                        Pair("precondition_positive", [["At(Home)"], ["At(Home)"]]),
                        Pair("precondition_negated", [[],[]]),
                        Pair("effect_add_list", [["At(SFO)"],["At(SFO)"]]),
                        Pair("effect_delete_list", [["At(Home)"], ["At(Home)"]])]);
# Go to San Francisco airport high-level action schema
precondition_positive = Array{Expression, 1}([expr("At(Home)")]);
precondition_negated = Array{Expression, 1}([]);
effect_add_list = Array{Expression, 1}([expr("At(SFO)")]);
effect_delete_list = Array{Expression, 1}([expr("At(Home)")]);
go_sfo = PlanningHighLevelAction(expr("Go(Home, SFO)"),
                                (precondition_positive, precondition_negated),
                                (effect_add_list, effect_delete_list));
# Take Taxi to San Francisco airport high-level action schema
precondition_positive = Array{Expression, 1}([expr("At(Home)")]);
precondition_negated = Array{Expression, 1}([]);
effect_add_list = Array{Expression, 1}([expr("At(SFO)")]);
effect_delete_list = Array{Expression, 1}([expr("At(Home)")]);
taxi_sfo = PlanningHighLevelAction(expr("Go(Home, SFO)"),
                                    (precondition_positive, precondition_negated),
                                    (effect_add_list, effect_delete_list));
go_sfo_pddl = HighLevelPDDL(Array{Expression, 1}([expr("At(Home)")]), [go_sfo, taxi_sfo], test_refinement_goal_test);
result = refinements(go_sfo, go_sfo_pddl, refinement_lib);
@test (length(result) == 1);
@test (result[1].name == "Taxi");
@test (result[1].arguments == (expr("Home"), expr("SFO")));

job_shop_scheduling = job_shop_scheduling_pddl();

@test (goal_test(job_shop_scheduling) == false);

for i in reverse(1:2)
    for j in 1:3
        execute_action(job_shop_scheduling, job_shop_scheduling.jobs[i][j]);
    end
end

@test goal_test(job_shop_scheduling);


# [Figure 11.11] angelic search: an angelic action stands for all the actions its description allows
let h_1 = AngelicHighLevelAction(expr("h1"), (Array{Expression, 1}([expr("B")]), Array{Expression, 1}()), ["A", "\$-B"], ["A", "~B"]),
    h_2 = AngelicHighLevelAction(expr("h2"), (Array{Expression, 1}([expr("A")]), Array{Expression, 1}()), ["\$\$A", "\$\$C"], ["A"])
    @test Set((Set(a.effect_add_list), Set(a.effect_delete_list)) for a in angelic_action(h_1)) ==
            Set([(Set([expr("A")]), Set([expr("B")])), (Set([expr("A")]), Set{Expression}())]);
    @test length(angelic_action(h_1, optimistic=false)) == 1;
    @test length(angelic_action(h_2)) == 9;
    @test length(Set((Set(a.effect_add_list), Set(a.effect_delete_list)) for a in angelic_action(h_2))) == 9;
    # the reachable sets: h1 surely adds A and deletes B, maybe it keeps B
    @test angelic_reach(Set([expr("B")]), [h_1]) == Set([Set([expr("A")]), Set([expr("A"), expr("B")])]);
    @test angelic_reach(Set([expr("B")]), [h_1], optimistic=false) == Set([Set([expr("A")])]);
    @test angelic_reach(Set([expr("C")]), [h_1]) == Set{Set{Expression}}();
end

# Going to Honolulu (Section 11.4.3): Act is Go(Home, SFO) and then Fly(SFO, Honolulu); the taxi
# costs the cash that the flight needs, so only the drive and the shuttle reach the goal.
function angelic_primitive_action(action::String, precondition_positive::Array{String, 1}, add::Array{String, 1}, delete::Array{String, 1})
    return PlanningHighLevelAction(expr(action), (map(expr, precondition_positive), Array{Expression, 1}()),
                                    (map(expr, add), map(expr, delete)));
end

let drive = angelic_primitive_action("Drive(Home, SFOLongTermParking)", ["At(Home)", "Have(Car)"], ["At(SFOLongTermParking)"], ["At(Home)"]),
    shuttle = angelic_primitive_action("Shuttle(SFOLongTermParking, SFO)", ["At(SFOLongTermParking)"], ["At(SFO)"], ["At(SFOLongTermParking)"]),
    taxi = angelic_primitive_action("Taxi(Home, SFO)", ["At(Home)", "Have(Cash)"], ["At(SFO)"], ["At(Home)", "Have(Cash)"]),
    fly = angelic_primitive_action("Fly(SFO, Honolulu)", ["At(SFO)", "Have(Cash)"], ["At(Honolulu)"], ["At(SFO)"]),
    go = AngelicHighLevelAction(expr("Go(Home, SFO)"), (Array{Expression, 1}([expr("At(Home)")]), Array{Expression, 1}()),
                                ["At(SFO)", "~At(Home)", "\$-Have(Cash)"], ["At(SFO)", "~At(Home)"]),
    act = AngelicHighLevelAction(expr("Act"), (Array{Expression, 1}(), Array{Expression, 1}()),
                                ["\$+At(Honolulu)", "\$-At(Home)", "\$-Have(Cash)"], Array{String, 1}()),
    hierarchy = Dict(expr("Act")=>[[go, fly]], expr("Go(Home, SFO)")=>[[drive, shuttle], [taxi]])
    local problem = AngelicPlanningProblem(map(expr, ["At(Home)", "Have(Car)", "Have(Cash)"]), [expr("At(Honolulu)")]);
    local plan = angelic_search(problem, hierarchy, [act]);
    @test plan == [drive, shuttle, fly];
    @test is_primitive(plan, hierarchy) && !is_primitive([go, fly], hierarchy);
    # the plan reaches the goal
    @test all(problem.goal_test(s) for s in angelic_reach(problem.initial, plan));
    # without the car the only way to SFO is the taxi, which leaves no cash for the flight
    @test angelic_search(AngelicPlanningProblem(map(expr, ["At(Home)", "Have(Cash)"]), [expr("At(Honolulu)")]), hierarchy, [act]) === nothing;
    # to reach SFO only, the taxi does it as well as the car
    @test length(angelic_search(AngelicPlanningProblem(map(expr, ["At(Home)", "Have(Cash)"]), [expr("At(SFO)")]), hierarchy, [go])) == 1;
end

# State-space, CSP and SAT planners (from the aima-python tests of ForwardPlan, BackwardPlan, CSPlan and SATPlan)

# a plan is valid if its actions can be executed in order from the initial state and reach the goals
function valid_plan(problem::PDDL, plan)
    if (plan === nothing)
        return false;
    end
    local actions = Dict(Expression(a.name, a.arguments) => a for a in expand_actions(problem));
    local state = Set{Expression}(problem.kb.clauses);
    for step in plan
        local action = actions[step];
        if (!(all(p in state for p in action.precondition_positive) && !any(p in state for p in action.precondition_negated)))
            return false;
        end
        state = union(setdiff(state, action.effect_delete_list), action.effect_add_list);
    end
    return all((g.operator == "~") ? !(g.arguments[1] in state) : (g in state) for g in problem.goals);
end

@test length(expand_actions(have_cake_and_eat_cake_too_pddl())) == 2;

@test Set(expand_fluents(have_cake_and_eat_cake_too_pddl())) == Set(map(expr, ["Have(Cake)", "Eaten(Cake)"]));

for (planning_problem, length_of_plan, steps) in ((spare_tire_pddl, 3, ["Remove(Flat, Axle)", "Remove(Spare, Trunk)", "PutOn(Spare, Axle)"]),
                                                (have_cake_and_eat_cake_too_pddl, 2, ["Eat(Cake)", "Bake(Cake)"]),
                                                (three_block_tower_pddl, 3, ["MoveToTable(C, A)", "Move(B, Table, C)", "Move(A, Table, B)"]),
                                                (air_cargo_pddl, 6, nothing))
    local problem = planning_problem();
    local forward_plan = solution(astar_search(ForwardPlan(problem), h=ignore_delete_lists_heuristic));
    # the solution of the backward search lists the actions from the last one to execute
    local backward_plan = reverse(solution(astar_search(BackwardPlan(problem), h=ignore_delete_lists_heuristic)));
    local plans = [forward_plan, backward_plan];
    if (planning_problem != air_cargo_pddl)
        # CSPlan takes minutes on the air cargo problem
        push!(plans, CSPlan(problem, length_of_plan), SATPlan(problem, length_of_plan));
    end
    for plan in plans
        @test valid_plan(problem, plan) && length(plan) == length_of_plan;
        if (steps !== nothing)
            @test Set(plan) == Set(map(expr, steps));
        end
    end
end

# no plan of the cake problem has a single step
@test CSPlan(have_cake_and_eat_cake_too_pddl(), 1) === nothing;

@test SATPlan(have_cake_and_eat_cake_too_pddl(), 1) === nothing;

@test SATPlan(have_cake_and_eat_cake_too_pddl(), 2, sat_solver=dpll_satisfiable) == map(expr, ["Eat(Cake)", "Bake(Cake)"]);

# The following tests are ported from the aima-python tests of planning.py

let sbw = simple_blocks_world_pddl()
    @test !goal_test(sbw);
    for action in map(expr, ["ToTable(A, B)", "FromTable(B, A)"])
        execute_action(sbw, action);
    end
    @test !goal_test(sbw);
    execute_action(sbw, expr("FromTable(C, B)"));
    @test goal_test(sbw);
    @test length(expand_actions(simple_blocks_world_pddl())) == 12;
end

let sp = shopping_pddl()
    for action in map(expr, ["Go(Home, HW)", "Buy(Drill, HW)", "Go(HW, SM)", "Buy(Banana, SM)"])
        execute_action(sp, action);
    end
    @test !goal_test(sp);
    execute_action(sp, expr("Buy(Milk, SM)"));
    @test goal_test(sp);
end

let ss = socks_and_shoes_pddl()
    for action in map(expr, ["RightSock", "RightShoe", "LeftSock"])
        execute_action(ss, action);
    end
    @test !goal_test(ss);
    execute_action(ss, expr("LeftShoe"));
    @test goal_test(ss);
    @test length(expand_actions(socks_and_shoes_pddl())) == 4;
end

let lp = logistics_pddl()
    for action in map(expr, ["PutDown(R1, C1, D1)", "PickUp(R1, C2, D1)", "Move(R1, D1, D3)", "PutDown(R1, C2, D3)",
                            "Move(R1, D3, D2)", "PickUp(R1, C3, D2)", "Move(R1, D2, D3)"])
        execute_action(lp, action);
    end
    @test !goal_test(lp);
    execute_action(lp, expr("PutDown(R1, C3, D3)"));
    @test goal_test(lp);
end

let sussman = blocks_world_pddl(["On(C, A)", "On(A, Table)", "On(B, Table)", "Clear(C)", "Clear(B)"],
                                ["On(A, B)", "On(B, C)"], ["A", "B", "C"])
    @test !goal_test(sussman);
    for action in map(expr, ["MoveToTable(C, A)", "Move(B, Table, C)", "Move(A, Table, B)"])
        execute_action(sussman, action);
    end
    @test goal_test(sussman);
end

# [Section 10.4.4] the partial-order planner returns a valid plan of every standard problem
for planning_problem in (spare_tire_pddl, socks_and_shoes_pddl, have_cake_and_eat_cake_too_pddl, three_block_tower_pddl,
                        air_cargo_pddl, shopping_pddl, simple_blocks_world_pddl)
    local plan = partial_order_planner(planning_problem());
    @test !(plan === nothing) && valid_plan(planning_problem(), linearize(plan));
end

# the feet of the socks and shoes problem are not ordered between them
let levels = toposort(partial_order_planner(socks_and_shoes_pddl())), plan = partial_order_planner(socks_and_shoes_pddl())
    local names = [[(s <= 2) ? ((s == 1) ? "Start" : "Finish") : plan.steps[s].name for s in level] for level in levels];
    @test names[1] == ["Start"] && names[end] == ["Finish"];
    @test Set(names[2]) == Set(["LeftSock", "RightSock"]) && Set(names[3]) == Set(["LeftShoe", "RightShoe"]);
end

# a partially ordered plan given by levels is linearized by trying the orders of each level
@test linearize(spare_tire_pddl(), [map(expr, ["PutOn(Spare, Axle)", "Remove(Flat, Axle)", "Remove(Spare, Trunk)"])]) in
    ([expr("Remove(Flat, Axle)"), expr("Remove(Spare, Trunk)"), expr("PutOn(Spare, Axle)")],
    [expr("Remove(Spare, Trunk)"), expr("Remove(Flat, Axle)"), expr("PutOn(Spare, Axle)")]);
@test linearize(socks_and_shoes_pddl(), [map(expr, ["LeftShoe", "LeftSock"]), map(expr, ["RightSock", "RightShoe"])]) ==
    map(expr, ["LeftSock", "LeftShoe", "RightSock", "RightShoe"]);
@test linearize(socks_and_shoes_pddl(), [map(expr, ["LeftShoe"])]) === nothing;

# [Figure 11.5] hierarchical search refines Go(Home, SFO) breadth-first into a primitive plan that reaches SFO
let drive = angelic_primitive_action("Drive(Home, SFOLongTermParking)", ["At(Home)", "Have(Car)"], ["At(SFOLongTermParking)"], ["At(Home)"]),
    shuttle = angelic_primitive_action("Shuttle(SFOLongTermParking, SFO)", ["At(SFOLongTermParking)"], ["At(SFO)"], ["At(SFOLongTermParking)"]),
    taxi = angelic_primitive_action("Taxi(Home, SFO)", ["At(Home)", "Have(Cash)"], ["At(SFO)"], ["At(Home)", "Have(Cash)"]),
    go = angelic_primitive_action("Go(Home, SFO)", ["At(Home)"], ["At(SFO)"], ["At(Home)"]),
    hierarchy = Dict(expr("Go(Home, SFO)")=>[[drive, shuttle], [taxi]]),
    at_sfo(kb) = (expr("At(SFO)") in kb.clauses)
    @test hierarchical_search(HighLevelPDDL(map(expr, ["At(Home)", "Have(Car)", "Have(Cash)"]), [go], at_sfo), hierarchy) == [drive, shuttle];
    # without the car only the taxi is left, and without the cash too there is no plan
    @test hierarchical_search(HighLevelPDDL(map(expr, ["At(Home)", "Have(Cash)"]), [go], at_sfo), hierarchy) == [taxi];
    @test hierarchical_search(HighLevelPDDL(map(expr, ["At(Home)"]), [go], at_sfo), hierarchy) === nothing;
end

# [Section 11.2.3] the partial-order plan of the socks and shoes: Start (1) and Finish (2), each shoe after its sock
let plan = partial_order_planner(socks_and_shoes_pddl())
    @test plan isa PartialOrderPlan && plan.steps[1] === nothing && plan.steps[2] === nothing;
    @test isempty(plan.agenda) && all((a, b) != (b, a) for (a, b) in plan.orderings);
    local step(name) = findfirst(a -> !(a === nothing) && a.name == name, plan.steps);
    @test all(aima.pop_reachable(plan.orderings, step(sock), step(shoe)) for (sock, shoe) in (("LeftSock", "LeftShoe"), ("RightSock", "RightShoe")));
    # every causal link goes from an earlier step to a later one
    @test all(aima.pop_reachable(plan.orderings, a, b) for (a, p, b) in plan.causal_links);
end

# Edge cases

# goals that already hold: the plan is empty for every planner
let solved() = blocks_world_pddl(["On(A, B)", "On(B, Table)", "Clear(A)"], ["On(A, B)"], ["A", "B"])
    @test solution(astar_search(ForwardPlan(solved()), h=ignore_delete_lists_heuristic)) == [];
    @test solution(astar_search(BackwardPlan(solved()), h=ignore_delete_lists_heuristic)) == [];
    @test SATPlan(solved(), 0) == [];
    @test linearize(partial_order_planner(solved())) == [];
    @test ignore_delete_lists_heuristic(ForwardPlan(solved()), Node{Set{Expression}}(ForwardPlan(solved()).initial)) == 0;
end

# a goal that no action achieves: the relaxed heuristic is infinite and the search fails
let unreachable() = blocks_world_pddl(["On(A, Table)", "On(B, Table)", "Clear(A)", "Clear(B)"], ["On(A, C)"], ["A", "B"])
    local problem = ForwardPlan(unreachable());
    @test ignore_delete_lists_heuristic(problem, Node{Set{Expression}}(problem.initial)) == Inf;
    @test breadth_first_search(problem) === nothing;
    @test SATPlan(unreachable(), 2) === nothing;
end

# an empty plan reaches only the initial state
@test angelic_reach(Set([expr("A")]), []) == Set([Set([expr("A")])]);

# the standard problems with their goals added to the initial state are solved by the empty plan,
# and without the actions that achieve their goals they have no plan
solved_pddl(p::PDDL) = PDDL(vcat(p.kb.clauses, p.goals), p.actions, p.goal_test, goals=p.goals);
without_actions(p::PDDL, names) = PDDL(p.kb.clauses, [a for a in p.actions if !(a.name in names)], p.goal_test, goals=p.goals);

for planning_problem in (air_cargo_pddl, spare_tire_pddl, three_block_tower_pddl, have_cake_and_eat_cake_too_pddl)
    local problem = solved_pddl(planning_problem());
    @test goal_test(problem);
    @test solution(astar_search(ForwardPlan(problem), h=ignore_delete_lists_heuristic)) == [];
    @test solution(astar_search(BackwardPlan(problem), h=ignore_delete_lists_heuristic)) == [];
    @test CSPlan(problem, 0) == [] && CSPlan(problem, 2) == [];
    @test linearize(partial_order_planner(problem)) == [];
end
# SATPlan takes more than a minute on the solved air cargo problem
@test SATPlan(solved_pddl(spare_tire_pddl()), 0) == [] && SATPlan(solved_pddl(have_cake_and_eat_cake_too_pddl()), 0) == [];

for (planning_problem, names) in ((air_cargo_pddl, ["Unload"]), (spare_tire_pddl, ["PutOn"]),
                                (three_block_tower_pddl, ["Move"]), (have_cake_and_eat_cake_too_pddl, ["Bake"]))
    local problem = without_actions(planning_problem(), names);
    @test astar_search(ForwardPlan(problem), h=ignore_delete_lists_heuristic) === nothing;
    @test astar_search(BackwardPlan(problem), h=ignore_delete_lists_heuristic) === nothing;
    @test partial_order_planner(problem) === nothing;
end
@test CSPlan(without_actions(spare_tire_pddl(), ["PutOn"]), 3) === nothing;
@test SATPlan(without_actions(spare_tire_pddl(), ["PutOn"]), 3) === nothing;

# CSPlan with 0 steps: only the empty plan, which fails when the goals do not hold initially
@test CSPlan(have_cake_and_eat_cake_too_pddl(), 0) === nothing;

# [Figure 10.9] GRAPHPLAN: a goal that holds in the initial state needs the empty plan, an
# unreachable one fails when the graph levels off
@test graphplan(GraphPlanProblem(spare_tire_pddl(), FirstOrderLogicKnowledgeBase([expr("At(Flat, Trunk)")])),
                ([expr("At(Spare, Trunk)")], [])) == [];
@test graphplan(GraphPlanProblem(spare_tire_pddl(), FirstOrderLogicKnowledgeBase([expr("At(Flat, Trunk)")])),
                ([expr("At(Spare, Moon)")], [])) === nothing;

# [Figure 11.10] doubles tennis: the goal already holds, or a player that is not on the court can't act
let tennis = doubles_tennis_pddl()
    local solved = PDDL(vcat(tennis.kb.clauses, map(expr, ["Returned(Ball)", "At(A, RightNet)", "At(A, LeftNet)"])),
                        tennis.actions, tennis.goal_test);
    @test goal_test(solved);
    @test_throws ErrorException execute_action(tennis, expr("Go(C, LeftBaseLine, RightBaseLine)"));
    @test !goal_test(tennis);
end

# Planning-Problem: an unknown action, and an action whose preconditions do not hold, are errors
@test_throws ErrorException execute_action(doubles_tennis_pddl(), expr("Fly(A, B, C)"));
@test_throws ErrorException execute_action(air_cargo_pddl(), expr("Unload(C1, P1, JFK)"));

# [Figure 11.1] job-shop scheduling: without an engine hoist no engine can be added, with 30 lug nuts
# only one car gets its wheels, a job group of a single action runs it, and no job order constrains
# an action that is in no job group
let shop = job_shop_scheduling_pddl()
    shop.resources["EngineHoists"] = 0;
    @test_throws ErrorException execute_action(shop, shop.jobs[1][1]);
    local nuts = job_shop_scheduling_pddl();
    nuts.resources["LugNuts"] = 30;
    for j in 1:3
        execute_action(nuts, nuts.jobs[1][j]);
    end
    execute_action(nuts, nuts.jobs[2][1]);
    @test_throws ErrorException execute_action(nuts, nuts.jobs[2][2]);
    @test !goal_test(nuts);
    local engine = job_shop_scheduling_pddl().jobs[1][1];
    local single = HighLevelPDDL(Expression[], [engine], (kb -> !isempty(ask(kb, expr("Has(C1, E1)")))), jobs=[[engine]],
                                resources=Dict("EngineHoists"=>1));
    execute_action(single, engine);
    @test goal_test(single) && engine.completed;
    @test check_job_order(job_shop_scheduling_pddl().jobs[1][2], Array{Array{PlanningHighLevelAction, 1}, 1}());
    @test goal_test(HighLevelPDDL(Expression[], PlanningHighLevelAction[], (kb -> true)));
end

# [Figure 11.5] hierarchical search: a goal that holds initially needs the empty plan; an HLA without
# refinements in the library, or with refinements of another name, has none
let drive = angelic_primitive_action("Drive(Home, SFOLongTermParking)", ["At(Home)", "Have(Car)"], ["At(SFOLongTermParking)"], ["At(Home)"]),
    shuttle = angelic_primitive_action("Shuttle(SFOLongTermParking, SFO)", ["At(SFOLongTermParking)"], ["At(SFO)"], ["At(SFOLongTermParking)"]),
    go = angelic_primitive_action("Go(Home, SFO)", ["At(Home)"], ["At(SFO)"], ["At(Home)"]),
    hierarchy = Dict(expr("Go(Home, SFO)")=>[[drive, shuttle]]),
    at_sfo(kb) = (expr("At(SFO)") in kb.clauses)
    @test hierarchical_search(HighLevelPDDL(map(expr, ["At(SFO)", "Have(Car)"]), [go], at_sfo), hierarchy) == [];
    @test hierarchical_search(HighLevelPDDL(map(expr, ["At(SFO)", "At(Home)", "Have(Car)"]), [go], at_sfo), hierarchy) == [];
    local problem = HighLevelPDDL(map(expr, ["At(Home)"]), [go], at_sfo);
    local empty_library = Dict("HLA"=>String[], "steps"=>[], "precondition_positive"=>[], "precondition_negated"=>[],
                                "effect_add_list"=>[], "effect_delete_list"=>[]);
    @test isempty(refinements(go, problem, empty_library));
    local other = Dict("HLA"=>["Fly(SFO, Honolulu)"], "steps"=>[["Fly(SFO, Honolulu)"]], "precondition_positive"=>[["At(SFO)"]],
                        "precondition_negated"=>[[]], "effect_add_list"=>[["At(Honolulu)"]], "effect_delete_list"=>[["At(SFO)"]]);
    @test isempty(refinements(go, problem, other));
end

# [Figure 11.11] angelic search: a goal that holds initially needs the empty plan
let go = AngelicHighLevelAction(expr("Go(Home, SFO)"), (Array{Expression, 1}([expr("At(Home)")]), Array{Expression, 1}()),
                                ["At(SFO)", "~At(Home)"], ["At(SFO)", "~At(Home)"])
    @test angelic_search(AngelicPlanningProblem(map(expr, ["At(SFO)"]), [expr("At(SFO)")]), Dict(), [go]) == [];
end

# [Figure 11.10] doubles tennis: the goal is a returned ball with a player at either net, so with B
# at the right net the plan of the book is A going to the right baseline and hitting the ball; a
# goal that already holds needs the empty plan, and without Hit no plan returns the ball
let tennis = doubles_tennis_pddl(), goals = map(expr, ["Returned(Ball)", "At(B, RightNet)"])
    @test goal_test(PDDL(vcat(tennis.kb.clauses, [expr("Returned(Ball)")]), tennis.actions, tennis.goal_test));
    local problem = PDDL(tennis.kb.clauses, tennis.actions, tennis.goal_test, goals=goals);
    @test solution(astar_search(ForwardPlan(problem), h=ignore_delete_lists_heuristic)) ==
            [expr("Go(A, LeftBaseLine, RightBaseLine)"), expr("Hit(A, RightBaseLine, Ball)")];
    local solved = PDDL(vcat(tennis.kb.clauses, goals), tennis.actions, tennis.goal_test, goals=goals);
    @test goal_test(solved) && solution(astar_search(ForwardPlan(solved), h=ignore_delete_lists_heuristic)) == [];
    local without_hit = PDDL(tennis.kb.clauses, [a for a in tennis.actions if a.name != "Hit"], tennis.goal_test, goals=goals);
    @test astar_search(ForwardPlan(without_hit), h=ignore_delete_lists_heuristic) === nothing;
    @test partial_order_planner(without_hit) === nothing;
end
