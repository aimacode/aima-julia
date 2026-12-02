using Test;

using aima;

# Exercises of chapter 11 (Planning and Acting in the Real World), by the ids of aima-exercises

primitive(action::String, positive::Vector{String}, add::Vector{String}, delete::Vector{String}) =
    PlanningHighLevelAction(expr(action), (Expression[map(expr, positive)...], Expression[]),
                            (Expression[map(expr, add)...], Expression[map(expr, delete)...]));

# the result of a sequence of actions, or nothing if one of them is not applicable
function run_sequence(state::Set{Expression}, plan::AbstractVector)
    for action in plan
        if (!aima.angelic_applicable(action, state))
            return nothing;
        end
        state = aima.angelic_result(action, state);
    end
    return state;
end

@testset "ch11_ex3" begin
    # 11-Planning-And-Acting-In-The-Real-World/ex_3
    # the preconditions of an HLA with one refinement are those of its steps not achieved by an
    # earlier step, its effects the literals added (deleted) and not deleted (added) later
    local function summarize(name::String, steps::AbstractVector)
        local pre, add, del = Set{Expression}(), Set{Expression}(), Set{Expression}();
        for s in steps
            union!(pre, setdiff(Set(s.precondition_positive), add));
            add = union(setdiff(add, s.effect_delete_list), s.effect_add_list);
            del = union(setdiff(del, s.effect_add_list), s.effect_delete_list);
        end
        return PlanningHighLevelAction(expr(name), (collect(pre), Expression[]), (collect(add), collect(del)));
    end
    local drive = primitive("Drive(Home, Parking)", ["At(Home)", "Have(Car)"], ["At(Parking)"], ["At(Home)"]);
    local shuttle = primitive("Shuttle(Parking, SFO)", ["At(Parking)"], ["At(SFO)"], ["At(Parking)"]);
    local hla = summarize("Go(Home, SFO)", [drive, shuttle]);
    @test Set(hla.precondition_positive) == Set(map(expr, ["At(Home)", "Have(Car)"]));
    local literals = map(expr, ["At(Home)", "Have(Car)", "At(Parking)", "At(SFO)", "Have(Cash)"]);
    # every state, i.e., every subset of the literals
    for bits in 0:(2^length(literals) - 1)
        local state = Set(l for (i, l) in enumerate(literals) if (bits >> (i - 1)) & 1 == 1);
        local expected = run_sequence(state, [drive, shuttle]);
        @test run_sequence(state, [hla]) == expected;
    end
    # the steps of the community answer: Pre collects the preconditions no earlier step supplies,
    # Eff the net effect, as in the community answer
    local steps = [primitive("Drive", ["AtHome", "HaveCar"], ["AtParking"], ["AtHome"]),
                    primitive("Shuttle", ["AtParking"], ["AtSFO"], ["AtParking"]),
                    primitive("Buy", ["AtSFO", "HaveCash"], ["HaveTicket"], ["HaveCash"])];
    local answer = summarize("Go", steps);
    @test (Set(answer.precondition_positive), Set(answer.effect_add_list), Set(answer.effect_delete_list)) ==
            (Set(map(expr, ["AtHome", "HaveCar", "HaveCash"])), Set(map(expr, ["AtSFO", "HaveTicket"])), Set(map(expr, ["AtHome", "AtParking", "HaveCash"])));
    local fluents = map(expr, ["AtHome", "HaveCar", "AtParking", "AtSFO", "HaveCash", "HaveTicket"]);
    for bits in 0:(2^length(fluents) - 1)
        local state = Set(l for (i, l) in enumerate(fluents) if (bits >> (i - 1)) & 1 == 1);
        @test run_sequence(state, [answer]) == run_sequence(state, steps);
    end
end

@testset "ch11_ex5" begin
    # 11-Planning-And-Acting-In-The-Real-World/ex_5
    local drive = primitive("Drive(Home, SFOLongTermParking)", ["At(Home)", "Have(Car)"], ["At(SFOLongTermParking)"], ["At(Home)"]);
    local shuttle = primitive("Shuttle(SFOLongTermParking, SFO)", ["At(SFOLongTermParking)"], ["At(SFO)"], ["At(SFOLongTermParking)"]);
    local fly = primitive("Fly(SFO, Honolulu)", ["At(SFO)", "Have(Cash)"], ["At(Honolulu)"], ["At(SFO)"]);
    local go = AngelicHighLevelAction(expr("Go(Home, SFO)"), (Expression[expr("At(Home)")], Expression[]),
                                    ["At(SFO)", "~At(Home)", "\$-Have(Cash)"], ["At(SFO)", "~At(Home)"]);
    local act = AngelicHighLevelAction(expr("Act"), (Expression[], Expression[]),
                                    ["\$+At(Honolulu)", "\$-At(Home)", "\$-Have(Cash)"], String[]);
    local h = AngelicHighLevelAction(expr("H"), (Expression[], Expression[]), ["\$\$A", "\$-B"], ["\$-B"]);
    for initial in (["At(Home)", "Have(Car)", "Have(Cash)"], ["At(Home)", "Have(Cash)"], ["At(Home)"], ["B"])
        local state = Set{Expression}(map(expr, initial));
        for plan in ([go], [go, fly], [act], [drive, shuttle, fly], [go, act], [h], [h, h], [go, h])
            @test issubset(angelic_reach(state, plan, optimistic=false), angelic_reach(state, plan));
        end
    end
end

@testset "ch11_ex7" begin
    # 11-Planning-And-Acting-In-The-Real-World/ex_7
    # swap the values of R1 and R2 with the third register R3
    local goals = map(expr, ["Value(R1, B)", "Value(R2, A)"]);
    local problem = PDDL(map(expr, ["Value(R1, A)", "Value(R2, B)", "Value(R3, C)", "Register(R1)", "Register(R2)", "Register(R3)"]),
                        [PlanningAction(expr("Assign(v, w, x, y)"), (map(expr, ["Value(v, x)", "Value(w, y)", "Register(v)", "Register(w)"]), Expression[]),
                                        (Expression[expr("Value(v, y)")], Expression[expr("Value(v, x)")]))],
                        kb -> all(g in kb.clauses for g in goals), goals=goals);
    local plan = solution(breadth_first_search(ForwardPlan(problem)));
    @test length(plan) == 3 && all(a.operator == "Assign" for a in plan);
    local state = Set{Expression}(problem.kb.clauses);
    local ground = Dict(Expression(a.name, a.arguments) => a for a in expand_actions(problem));
    for step in plan
        state = union(setdiff(state, ground[step].effect_delete_list), ground[step].effect_add_list);
    end
    @test all(g in state for g in goals);
    # as in the community answer: no plan with only the two variables, and T = X; X = Y; Y = T
    # (R3 = R1; R1 = R2; R2 = R3 here) works
    local two = PDDL(filter(c -> !occursin("R3", string(c)), problem.kb.clauses), problem.actions,
                    kb -> all(g in kb.clauses for g in goals), goals=goals);
    @test breadth_first_search(ForwardPlan(two)) === nothing;
    local swapped = Set{Expression}(problem.kb.clauses);
    for step in map(expr, ["Assign(R3, R1, C, A)", "Assign(R1, R2, A, B)", "Assign(R2, R3, B, A)"])
        swapped = union(setdiff(swapped, ground[step].effect_delete_list), ground[step].effect_add_list);
    end
    @test all(g in swapped for g in goals);
end

# the medication problem: the patient is either dehydrated or has the disease D; Drink cures
# the dehydration, Medicate cures D but gives a side effect to a dehydrated patient, and Test
# perceives whether D is present; a belief state is the sorted list of the possible worlds
const medication_worlds = Dict("Dehydrated"=>Dict("Drink"=>"Cured", "Medicate"=>"SideEffect"),
                                "Disease"=>Dict("Drink"=>"Disease", "Medicate"=>"Cured"),
                                "Cured"=>Dict("Drink"=>"Cured", "Medicate"=>"Cured"),
                                "SideEffect"=>Dict("Drink"=>"SideEffect", "Medicate"=>"SideEffect"));

belief(worlds) = join(sort(unique(worlds)), ",");

medication_step(world::String, action::String) = (action == "Test") ? world : medication_worlds[world][action];

struct MedicationProblem <: aima.utils.AbstractProblem
    initial::String
    sensing::Bool
end

aima.actions(p::MedicationProblem, s::String) = p.sensing ? ["Test", "Drink", "Medicate"] : ["Drink", "Medicate"];
aima.goal_test(p::MedicationProblem, s::String) = (s == "Cured");
function aima.get_result(p::MedicationProblem, s::String, a::String)
    local worlds = split(s, ",");
    if (!p.sensing)
        return belief([medication_step(String(w), a) for w in worlds]);
    end
    # the percept of Test splits the belief state into the worlds with and without D
    local groups = (a == "Test") ? [filter(w -> w == "Disease", worlds), filter(w -> w != "Disease", worlds)] : [worlds];
    return [belief([medication_step(String(w), a) for w in g]) for g in groups if !isempty(g)];
end

@testset "ch11_ex14" begin
    # 11-Planning-And-Acting-In-The-Real-World/ex_14
    local plan = solution(breadth_first_search(MedicationProblem(belief(["Dehydrated", "Disease"]), false)));
    @test plan == ["Drink", "Medicate"];
    # the sensorless plan cures the patient in both possible worlds, with no side effect
    for world in ("Dehydrated", "Disease")
        @test foldl(medication_step, plan; init=world) == "Cured";
    end
    # as in the community answer: Drink gives the two worlds of the cured patient and of the
    # disease, and neither action alone cures
    @test belief([medication_step(w, "Drink") for w in ("Dehydrated", "Disease")]) == "Cured,Disease";
    @test all(a -> belief([medication_step(w, a) for w in ("Dehydrated", "Disease")]) != "Cured", ("Drink", "Medicate"));
    @test foldl(medication_step, ["Medicate", "Drink"]; init="Dehydrated") == "SideEffect";
end

@testset "ch11_ex15" begin
    # 11-Planning-And-Acting-In-The-Real-World/ex_15
    local plan = and_or_graph_search(MedicationProblem(belief(["Dehydrated", "Disease"]), true));
    @test plan !== nothing && plan[1] == "Test";
    # execute the conditional plan in each world, following the branch of the belief state that
    # holds the world, and count the Medicate actions
    for world in ("Dehydrated", "Disease")
        local state, medicate, step = world, 0, plan;
        while (!isempty(step))
            local action, branches = step[1], step[2];
            state = medication_step(state, action);
            medicate = medicate + (action == "Medicate");
            step = only(v for (k, v) in branches if state in split(k, ","));
        end
        @test state == "Cured";
        @test medicate == ((world == "Disease") ? 1 : 0);
    end
    # as in the community answer: Test, then Medicate or Drink
    for (world, expected) in (("Disease", ["Test", "Medicate"]), ("Dehydrated", ["Test", "Drink"]))
        local state, actions_taken, step = world, String[], plan;
        while (!isempty(step))
            push!(actions_taken, step[1]);
            state = medication_step(state, step[1]);
            step = only(v for (k, v) in step[2] if state in split(k, ","));
        end
        @test actions_taken == expected;
    end
end

# the successors of a blocks-world state, a set of ("On", b, x) and ("Clear", b) tuples, under the
# single schema Move(b, x, y) whose effect Clear(x) holds when x is not the table and ~Clear(y)
# when y is not
function move_with_conditional_effects(state::Set, blocks::Vector{String})
    local successors = Set[];
    for b in blocks, x in vcat(blocks, ["Table"]), y in vcat(blocks, ["Table"])
        if (length(Set([b, x, y])) == 3 && ("On", b, x) in state && ("Clear", b) in state && (y == "Table" || ("Clear", y) in state))
            local new = union(setdiff(state, Set([("On", b, x)])), Set([("On", b, y)]));
            (x != "Table") && push!(new, ("Clear", x));
            (y != "Table") && delete!(new, ("Clear", y));
            push!(successors, new);
        end
    end
    return successors;
end

# the length of the shortest plan with the conditional-effect schema, by breadth-first search
function conditional_plan_length(initial::Set, goal::Set, blocks::Vector{String})
    local frontier, seen = [(initial, 0)], Set([initial]);
    while (!isempty(frontier))
        local state, depth = popfirst!(frontier);
        if (issubset(goal, state))
            return depth;
        end
        for child in move_with_conditional_effects(state, blocks)
            if (!(child in seen))
                push!(seen, child);
                push!(frontier, (child, depth + 1));
            end
        end
    end
    return nothing;
end

# the On and Clear literals of a list as tuples
literal_tuples(literals) = Set(Tuple(vcat([e.operator], [a.operator for a in e.arguments])) for e in map(expr, literals)
                                if e.operator in ("On", "Clear"));

@testset "ch11_ex10" begin
    # 11-Planning-And-Acting-In-The-Real-World/ex_10
    local problems = [(["On(C, A)", "On(A, Table)", "On(B, Table)", "Clear(C)", "Clear(B)"], ["On(A, B)", "On(B, C)"], ["A", "B", "C"]),
                    (["On(A, B)", "On(B, Table)", "Clear(A)"], ["On(B, A)"], ["A", "B"])];
    for (initial, goals, blocks) in problems
        local two_schemas = solution(breadth_first_search(ForwardPlan(blocks_world_pddl(initial, goals, blocks))));
        # the single schema with conditional effects needs as many steps as Move and MoveToTable
        @test conditional_plan_length(literal_tuples(initial), literal_tuples(goals), blocks) == length(two_schemas);
    end
    @test [length(solution(breadth_first_search(ForwardPlan(blocks_world_pddl(i, g, b))))) for (i, g, b) in problems] == [3, 2];   # as in the community answer
end

@testset "ch11_ex9" begin
    # 11-Planning-And-Acting-In-The-Real-World/ex_9
    # as in the community answer: Flip (when L: ~L, when ~L: L) maps a 1-CNF belief state to a 1-CNF
    # one, with L negated if it is known and the belief state unchanged if it is not
    local flip = "(L1 <=> ~L0) & (M1 <=> M0)";
    # the assignments to L1, M1 consistent with the belief state at time 0 and the action
    possible_after(b) = Set((l, m) for l in (true, false) for m in (true, false)
                            if !tt_entails(expr(string(flip, " & ", b)), expr(string("~(", l ? "" : "~", "L1 & ", m ? "" : "~", "M1)"))));
    for (b, after) in (("L0 & M0", "~L1 & M1"), ("~L0 & M0", "L1 & M1"), ("M0", "M1"), ("~M0", "~M1"))
        @test possible_after(b) == Set((l, m) for l in (true, false) for m in (true, false)
                                        if pl_true(expr(after), model=Dict(expr("L1")=>l, expr("M1")=>m)));
    end
end
