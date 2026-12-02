using Test;

using aima;

# Exercises of chapter 10 (Classical Planning), by the ids of aima-exercises

schema(name, positive, negated, add, delete) =
    PlanningAction(expr(name), (Expression[map(expr, positive)...], Expression[map(expr, negated)...]),
                    (Expression[map(expr, add)...], Expression[map(expr, delete)...]));

function goals_pddl(initial::AbstractVector, actions::AbstractVector, goals::AbstractVector)
    local goal_literals = Expression[map(expr, goals)...];
    local initial_literals = Expression[(i isa Expression ? i : expr(i)) for i in initial];
    return PDDL(initial_literals, PlanningAction[actions...],
                kb -> all(g in kb.clauses for g in goal_literals), goals=goal_literals);
end

# the states that the plan goes through from the initial state, or nothing if some action of
# the plan is not applicable when it is executed
function plan_states(problem::PDDL, plan)
    local ground = Dict(Expression(a.name, a.arguments) => a for a in expand_actions(problem));
    local state = Set{Expression}(problem.kb.clauses);
    local states = [state];
    for step in plan
        local action = ground[step];
        if (!(all(p in state for p in action.precondition_positive) && !any(p in state for p in action.precondition_negated)))
            return nothing;
        end
        state = union(setdiff(state, action.effect_delete_list), action.effect_add_list);
        push!(states, state);
    end
    return states;
end

reaches_goals(problem::PDDL, plan) =
    ((states = plan_states(problem, plan)) !== nothing) && all(g in states[end] for g in problem.goals);

forward_plan(problem::PDDL) = solution(astar_search(ForwardPlan(problem), h=ignore_delete_lists_heuristic));

@testset "ch10_ex1" begin
    # 10-Classical-Planning/ex_1
    # a robot with one hand carries the objects O1 and O2 from the room R1 to the room R2
    local problem = goals_pddl(["RobotAt(R1)", "At(O1, R1)", "At(O2, R1)", "EmptyHand",
                                "Object(O1)", "Object(O2)", "Room(R1)", "Room(R2)"],
                                [schema("Go(x, y)", ["RobotAt(x)", "Room(x)", "Room(y)"], [], ["RobotAt(y)"], ["RobotAt(x)"]),
                                schema("Pick(o, r)", ["At(o, r)", "RobotAt(r)", "EmptyHand", "Object(o)", "Room(r)"], [],
                                        ["Holding(o)"], ["At(o, r)", "EmptyHand"]),
                                schema("Drop(o, r)", ["Holding(o)", "RobotAt(r)", "Object(o)", "Room(r)"], [],
                                        ["At(o, r)", "EmptyHand"], ["Holding(o)"])],
                                ["At(O1, R2)", "At(O2, R2)"]);
    local plan = forward_plan(problem);
    @test reaches_goals(problem, plan) && length(plan) == 7;
    # the robot never holds two objects
    @test all(count(e -> e.operator == "Holding", s) <= 1 for s in plan_states(problem, plan));
    # as in the community answer: one object at a time, so three trips
    @test sort([a.operator for a in plan]) == ["Drop", "Drop", "Go", "Go", "Go", "Pick", "Pick"];
end

@testset "ch10_ex3" begin
    # 10-Classical-Planning/ex_3
    local problem = air_cargo_pddl();
    local facts = problem.kb.clauses;
    local has(e) = (e in facts);
    local objects = unique(a for c in facts for a in c.arguments);
    local expected = Set(Expression("Fly", (p, from, to)) for p in objects for from in objects for to in objects
                        if (from != to && has(Expression("Plane", (p,))) && has(Expression("At", (p, from))) &&
                            has(Expression("Airport", (from,))) && has(Expression("Airport", (to,)))));
    local fly = Set(a for a in aima.actions(ForwardPlan(problem), Set{Expression}(facts)) if a.operator == "Fly");
    @test fly == expected;
    @test fly == Set(map(expr, ["Fly(P1, SFO, JFK)", "Fly(P2, JFK, SFO)"]));
    # as in the community answer: the schema of Fly applies to two flights, and to two more with
    # from = to; the ground actions of the library bind distinct objects to distinct variables, so
    # the applicable instances are enumerated here from the preconditions of the schema
    local schema_fly = first(a for a in problem.actions if a.name == "Fly");
    local applicable = Set((p, from, to) for p in objects for from in objects for to in objects
                            if all(has(aima.substitute(schema_fly, c, (p, from, to))) for c in schema_fly.precondition_positive));
    @test Set(map(t -> string.(t), collect(applicable))) ==
            Set([("P1", "SFO", "JFK"), ("P2", "JFK", "SFO"), ("P1", "SFO", "SFO"), ("P2", "JFK", "JFK")]);
end

@testset "ch10_ex4" begin
    # 10-Classical-Planning/ex_4
    # the monkey at A, the box at B and the bananas hanging high at C
    local problem = goals_pddl(["At(Monkey, A)", "At(Box, B)", "At(Bananas, C)", "Height(Monkey, Low)", "Height(Box, Low)",
                                "Height(Bananas, High)", "Pushable(Box)", "Climbable(Box)", "Location(A)", "Location(B)", "Location(C)"],
                                [schema("Go(x, y)", ["At(Monkey, x)", "Height(Monkey, Low)", "Location(x)", "Location(y)"], [],
                                        ["At(Monkey, y)"], ["At(Monkey, x)"]),
                                schema("Push(b, x, y)", ["At(Monkey, x)", "At(b, x)", "Pushable(b)", "Height(Monkey, Low)", "Location(y)"], [],
                                        ["At(b, y)", "At(Monkey, y)"], ["At(b, x)", "At(Monkey, x)"]),
                                schema("ClimbUp(b, x)", ["At(Monkey, x)", "At(b, x)", "Climbable(b)", "Height(Monkey, Low)"], [],
                                        ["On(Monkey, b)", "Height(Monkey, High)"], ["Height(Monkey, Low)"]),
                                schema("Grasp(b, x, h)", ["At(Monkey, x)", "At(b, x)", "Height(Monkey, h)", "Height(b, h)"], [],
                                        ["Have(Monkey, b)"], [])],
                                ["Have(Monkey, Bananas)"]);
    local plan = forward_plan(problem);
    @test reaches_goals(problem, plan);
    @test map(a -> a.operator, plan) == ["Go", "Push", "ClimbUp", "Grasp"];
    # as in the community answer: grab the bananas and leave the box where it was
    local climb_down = schema("ClimbDown(b)", ["On(Monkey, b)", "Height(Monkey, High)"], [], ["Height(Monkey, Low)"], ["On(Monkey, b)", "Height(Monkey, High)"]);
    local tidy = goals_pddl(problem.kb.clauses, vcat(problem.actions, [climb_down]), ["Have(Monkey, Bananas)", "At(Box, B)"]);
    local tidy_plan = forward_plan(tidy);
    @test reaches_goals(tidy, tidy_plan);
    @test map(a -> a.operator, tidy_plan) == ["Go", "Push", "ClimbUp", "Grasp", "ClimbDown", "Push"];
end

@testset "ch10_ex5" begin
    # 10-Classical-Planning/ex_5
    # Shakey in a corridor C joined to the rooms R1, R2 and R3, the light switch of R1 off,
    # and the boxes Box1 and Box2 in R1, which Shakey can push only from a lit place
    local rooms = ["R1", "R2", "R3"];
    local initial = vcat(["At(Shakey, R3)", "At(Box1, R1)", "At(Box2, R1)", "Box(Box1)", "Box(Box2)", "Switch(S1, R1)", "Off(S1)",
                        "On(Shakey, Floor)", "Lit(C)", "Lit(R2)", "Lit(R3)"],
                        [string("Door(", r, ", C)") for r in rooms], [string("Door(C, ", r, ")") for r in rooms]);
    local problem = goals_pddl(initial,
                                [schema("Go(x, y)", ["At(Shakey, x)", "Door(x, y)", "On(Shakey, Floor)"], [], ["At(Shakey, y)"], ["At(Shakey, x)"]),
                                schema("Push(b, x, y)", ["At(Shakey, x)", "At(b, x)", "Box(b)", "Door(x, y)", "On(Shakey, Floor)", "Lit(x)"], [],
                                        ["At(Shakey, y)", "At(b, y)"], ["At(Shakey, x)", "At(b, x)"]),
                                schema("TurnOn(s, r)", ["Switch(s, r)", "At(Shakey, r)", "Off(s)"], [], ["Lit(r)"], ["Off(s)"])],
                                ["At(Box2, R2)"]);
    local plan = forward_plan(problem);
    # every action is applicable when it is executed, and Box2 ends in R2
    @test plan_states(problem, plan) !== nothing && reaches_goals(problem, plan);
    @test expr("TurnOn(S1, R1)") in plan;
end

@testset "ch10_ex8" begin
    # 10-Classical-Planning/ex_8
    local blocks = ["A", "B", "C"];
    local initial = ["On(C, A)", "On(A, Table)", "On(B, Table)", "Clear(C)", "Clear(B)"];
    local goals = ["On(A, B)", "On(B, C)"];
    local sussman() = blocks_world_pddl(initial, goals, blocks);
    local plans = [forward_plan(sussman()),
                    reverse(solution(astar_search(BackwardPlan(sussman()), h=ignore_delete_lists_heuristic))),
                    linearize(partial_order_planner(sussman())),
                    SATPlan(sussman(), 3)];
    for plan in plans
        @test reaches_goals(sussman(), plan) && length(plan) == 3;
    end
    # the plans of the two subgoals, each found from the state the other one leaves, undo the
    # first subgoal in either order
    for (first_goal, second_goal) in ((goals[1], goals[2]), (goals[2], goals[1]))
        local problem = blocks_world_pddl(initial, [first_goal], blocks);
        local state = plan_states(problem, forward_plan(problem))[end];
        @test expr(first_goal) in state;
        local literals = [e for e in state if e.operator != "Block"];
        local second = blocks_world_pddl(literals, [second_goal], blocks);
        local final = plan_states(second, forward_plan(second))[end];
        @test expr(second_goal) in final && !(expr(first_goal) in final);
    end
    # as in the community answer: the three-step plan
    @test forward_plan(sussman()) == map(expr, ["MoveToTable(C, A)", "Move(B, Table, C)", "Move(A, Table, B)"]);
end

@testset "ch10_ex10" begin
    # 10-Classical-Planning/ex_10
    local problem = air_cargo_pddl();
    local graph = PlanningGraph(problem, FirstOrderLogicKnowledgeBase(Expression[]));
    for i in 1:2
        expand_graph(graph);
    end
    @test Set(graph.levels[1].current_state_positive) == Set(problem.kb.clauses);
    for i in 1:(length(graph.levels) - 1)
        @test issubset(Set(graph.levels[i].current_state_positive), Set(graph.levels[i + 1].current_state_positive));
        # a mutex relation is an unordered pair
        @test all(length(m) <= 2 for m in graph.levels[i].mutex_links);
    end
    # Fly(P1, SFO, JFK) deletes At(P1, SFO), a precondition of Load(C1, P1, SFO): they interfere
    @test Set([expr("Load(C1, P1, SFO)"), expr("Fly(P1, SFO, JFK)")]) in graph.levels[1].mutex_links;
    # and it deletes At(P1, SFO), which the persistence action keeps: inconsistent effects
    @test Set([Expression("Persistence", expr("At(P1, SFO)")), expr("Fly(P1, SFO, JFK)")]) in graph.levels[1].mutex_links;
    # the two planes fly independently
    @test !(Set([expr("Fly(P1, SFO, JFK)"), expr("Fly(P2, JFK, SFO)")]) in graph.levels[1].mutex_links);
end

@testset "ch10_ex11" begin
    # 10-Classical-Planning/ex_11
    for make in (spare_tire_pddl, have_cake_and_eat_cake_too_pddl)
        local problem = make();
        local graph = PlanningGraph(problem, FirstOrderLogicKnowledgeBase(Expression[]));
        expand_graph(graph);
        while (Set(graph.levels[end].current_state_positive) != Set(graph.levels[end - 1].current_state_positive))
            expand_graph(graph);
        end
        local graph_level(atom) = findfirst(l -> atom in l.current_state_positive, graph.levels) - 1;
        # the depth at which breadth-first search first reaches a state with the atom
        local fp = ForwardPlan(problem);
        local depth = Dict{Expression, Int64}(a=>0 for a in fp.initial);
        local frontier, seen, d = [fp.initial], Set([fp.initial]), 0;
        while (!isempty(frontier))
            d = d + 1;
            local next = [];
            for s in frontier, a in aima.actions(fp, s)
                local t = aima.get_result(fp, s, a);
                if (!(t in seen))
                    push!(seen, t);
                    push!(next, t);
                    for atom in t
                        haskey(depth, atom) || (depth[atom] = d);
                    end
                end
            end
            frontier = next;
        end
        local graph_atoms = Set(graph.levels[end].current_state_positive);
        # an atom missing from the levelled-off graph is never reached
        for atom in expand_fluents(problem)
            if (!(atom in graph_atoms))
                @test !haskey(depth, atom);
            end
        end
        # the level of an atom is at most the length of the shortest plan that achieves it
        for (atom, k) in depth
            @test atom in graph_atoms && graph_level(atom) <= k;
        end
        # as in the community answer, for the cake: the levelled-off graph holds Have(Cake) and
        # Eaten(Cake) (the answer also lists NotHave(Cake), a literal that this graph keeps among
        # the negated ones), and Eaten(Cake) is reached in 1 step
        if (make === have_cake_and_eat_cake_too_pddl)
            @test graph_atoms == Set(map(expr, ["Have(Cake)", "Eaten(Cake)"]));
            @test depth[expr("Eaten(Cake)")] == 1;
        end
    end
end

@testset "ch10_ex16" begin
    # 10-Classical-Planning/ex_16
    # the successor-state axioms of HaveArrow and WumpusAlive, and a shot without the arrow
    local axioms = "(HaveArrow1 <=> (HaveArrow0 & ~Shoot0)) & (WumpusAlive1 <=> (WumpusAlive0 & ~(Shoot0 & HaveArrow0)))";
    local illegal = expr(string(axioms, " & ~HaveArrow0 & Shoot0 & WumpusAlive0"));
    @test tt_entails(illegal, expr("~HaveArrow1 & WumpusAlive1"));
    @test !tt_entails(illegal, expr("~WumpusAlive1"));
    # as in the community answer: with the arrow the same axioms kill the wumpus
    @test tt_entails(expr(string(axioms, " & HaveArrow0 & Shoot0 & WumpusAlive0")), expr("~HaveArrow1 & ~WumpusAlive1"));
end

# one SAT call for a plan of 't_max' steps over the states S<x><t> and the actions A<x><t> of a
# deterministic transition table, with the goal holding at some step; the plan, or nothing
function sat_plan_disjunctive(transitions::Dict, init::String, goal::String, t_max::Int64)
    local states = sort(collect(keys(transitions)));
    local actions = sort(unique(a for d in values(transitions) for a in keys(d)));
    local s(x, t) = string("S", x, t);
    local a(x, t) = string("A", x, t);
    local clauses = vcat([s(init, 0)], [string("~", s(x, 0)) for x in states if x != init]);
    for t in 0:(t_max - 1)
        push!(clauses, string("(", join([a(x, t) for x in actions], " | "), ")"));
        append!(clauses, [string("(~", a(x, t), " | ~", a(y, t), ")") for (i, x) in enumerate(actions) for y in actions[(i + 1):end]]);
        for x in states, act in actions
            if (haskey(transitions[x], act))
                push!(clauses, string("(~", s(x, t), " | ~", a(act, t), " | ", s(transitions[x][act], t + 1), ")"));
            else
                push!(clauses, string("(~", s(x, t), " | ~", a(act, t), ")"));
            end
        end
        append!(clauses, [string("(~", s(x, t + 1), " | ~", s(y, t + 1), ")") for (i, x) in enumerate(states) for y in states[(i + 1):end]]);
    end
    push!(clauses, string("(", join([s(goal, t) for t in 0:t_max], " | "), ")"));
    local model = dpll_satisfiable(expr(join(clauses, " & ")));
    if (model == false)
        return nothing;
    end
    return [first(x for x in actions if get(model, expr(a(x, t)), false) == true) for t in 0:(t_max - 1)];
end

@testset "ch10_ex18" begin
    # 10-Classical-Planning/ex_18
    local transitions = Dict("A"=>Dict("Left"=>"A", "Right"=>"B"), "B"=>Dict("Left"=>"A", "Right"=>"C"),
                            "C"=>Dict("Left"=>"B", "Right"=>"C"));
    local plan = sat_plan_disjunctive(transitions, "A", "C", 4);
    @test plan !== nothing && length(plan) == 4;
    local visited = accumulate((state, action) -> transitions[state][action], plan; init="A");
    @test "C" in visited;
    # C is two moves away, so a single step cannot reach it
    @test sat_plan_disjunctive(transitions, "A", "C", 1) === nothing;
    # as in the community answer: the model may go on after the goal, and with T_max = 2 the plan
    # is Right, Right
    @test sat_plan_disjunctive(transitions, "A", "C", 2) == ["Right", "Right"];
end
