
export AbstractPDDL,
        PDDL, goal_test, execute_action,
        AbstractPlanningAction, PlanningAction,
        substitute, check_precondition,
        air_cargo_pddl, air_cargo_pddl_goal_test,
        spare_tire_pddl, spare_tire_pddl_goal_test,
        three_block_tower_pddl, three_block_tower_pddl_goal_test,
        have_cake_and_eat_cake_too_pddl, have_cake_and_eat_cake_too_pddl_goal_test,
        PlanningLevel,
        find_mutex_links, build_level_links, build_level_links_permute_arguments, perform_actions,
        planning_combinations,
        PlanningGraph, expand_graph, non_mutex_goals,
        GraphPlanProblem, check_level_off, extract_solution,
        graphplan,
        doubles_tennis_pddl, doubles_tennis_pddl_goal_test,
        PlanningHighLevelAction, check_resource, check_job_order,
        HighLevelPDDL, refinements, hierarchical_search,
        AngelicHighLevelAction, angelic_action, AngelicPlanningProblem, angelic_reach,
        is_primitive, angelic_refinements, making_progress, angelic_search, decompose,
        job_shop_scheduling_pddl, job_shop_scheduling_pddl_goal_test,
        expand_actions, expand_fluents, ignore_delete_lists_heuristic,
        ForwardPlan, BackwardPlan, CSPlan, SATPlan,
        simple_blocks_world_pddl, shopping_pddl, socks_and_shoes_pddl, logistics_pddl, blocks_world_pddl,
        PartialOrderPlan, partial_order_planner, toposort, linearize;

abstract type AbstractPDDL end;

abstract type AbstractPlanningAction end;

#=

    PlanningAction is an action schema defined by the action's name, preconditions, and effects.

    Preconditions and effects consists of either positive and negated literals.

=#
struct PlanningAction <: AbstractPlanningAction
    name::String
    arguments::Tuple
    precondition_positive::Array{Expression, 1}
    precondition_negated::Array{Expression, 1}
    effect_add_list::Array{Expression, 1}
    effect_delete_list::Array{Expression, 1}

    function PlanningAction(action::Expression, precondition::Tuple{Vararg{Array, 2}}, effect::Tuple{Vararg{Array, 2}})
        return new(action.operator, action.arguments, precondition[1], precondition[2], effect[1], effect[2]);
    end
end

function substitute(action::T, e::Expression, arguments::Tuple{Vararg{Expression}}) where {T <: AbstractPlanningAction}
    local new_arguments::AbstractVector = collect(e.arguments);
    for (index_1, argument) in enumerate(e.arguments)
        for index_2 in 1:length(action.arguments)
            if (action.arguments[index_2] == argument)
                new_arguments[index_1] = arguments[index_2];
            end
        end
    end
    return Expression(e.operator, Tuple((new_arguments...,)));
end

function check_precondition(action::T1, kb::T2, arguments::Tuple) where {T1 <: AbstractPlanningAction, T2 <: AbstractKnowledgeBase}
    # Check for positive clauses.
    for clause in action.precondition_positive
        if (!(substitute(action, clause, arguments) in kb.clauses))
            return false;
        end
    end
    # Check for negated clauses.
    for clause in action.precondition_negated
        if (substitute(action, clause, arguments) in kb.clauses)
            return false;
        end
    end
    return true;
end

"""
    execute_action(action, kb, arguments)

Execute the given action 'action' on the knowledge base of the planning problem.
"""
function execute_action(action::T1, kb::T2, arguments::Tuple) where {T1 <: AbstractPlanningAction, T2 <: AbstractKnowledgeBase}
    if (!(check_precondition(action, kb, arguments)))
        error(@sprintf("execute_action(): Action \"%s\" preconditions are not satisfied!", action.name));
    end
    # Retract negated literals to knowledge base 'kb'.
    for clause in action.effect_delete_list
        retract(kb, substitute(action, clause, arguments));
    end
    # Add positive literals to knowledge base 'kb'.
    for clause in action.effect_add_list
        tell(kb, substitute(action, clause, arguments));
    end
    nothing;
end

#=

    The Planning Domain Definition Language (PDDL) is used to define a search problem.

    The states (starting from the initial state) are represented as the conjunction of

    the statements in 'kb' (a FirstOrderLogicKnowledgeBase). The actions are described

    by 'actions' (an array of action schemas). The 'goal_test' is a function that checks

    if the current state of the problem is at the goal state. The optional 'goals' are

    the goal literals (an atom or its negation '~'), which the state-space, CSP and SAT

    planners need.

=#
struct PDDL <: AbstractPDDL
    kb::FirstOrderLogicKnowledgeBase
    actions::Array{PlanningAction, 1}
    goal_test::Function
    goals::Array{Expression, 1}

    function PDDL(initial_state::Array{Expression, 1}, actions::Array{PlanningAction, 1}, goal_test::Function;
                goals::Array{Expression, 1}=Array{Expression, 1}())
        return new(FirstOrderLogicKnowledgeBase(initial_state), actions, goal_test, goals);
    end
end

function goal_test(plan::T) where {T <: AbstractPDDL}
    return plan.goal_test(plan.kb);
end

"""
    execute_action(plan, action)

Execute the first relevant PlanningAction associated with action 'action'
on the given planning problem's knowledgebase.
"""
function execute_action(plan::T, action::Expression) where {T <: AbstractPDDL}
    local action_name::String = action.operator;
    local arguments::Tuple = action.arguments;
    local relevant_actions::AbstractVector = collect(a for a in plan.actions if (a.name == action_name));
    if (length(relevant_actions) == 0)
        error(@sprintf("execute_action(): Action \"%s\" not found!", action_name));
    else
        local first_relevant_action::PlanningAction = relevant_actions[1];
        if (!check_precondition(first_relevant_action, plan.kb, arguments))
            error(@sprintf("execute_action(): Action \"%s\" preconditions are not satisfied!", repr(action)));
        else
            execute_action(first_relevant_action, plan.kb, arguments);
        end
    end
    nothing;
end

function air_cargo_pddl_goal_test(kb::FirstOrderLogicKnowledgeBase)
    return all((function(ans)
                    if (typeof(ans) <: Bool)
                        return ans;
                    else
                        if (length(ans) == 0)   # length of Tuple
                            return false;
                        else
                            return true;
                        end
                    end
                end),
                collect(ask(kb, q) for q in (expr("At(C1, JFK)"), expr("At(C2, SFO)"))));
end

"""
    air_cargo_pddl()

Return a PDDL representing the air cargo transportation planning problem (Fig. 10.1).
"""
function air_cargo_pddl()
    local initial::Array{Expression, 1} = map(expr, ["At(C1, SFO)",
                                                "At(C2, JFK)",
                                                "At(P1, SFO)",
                                                "At(P2, JFK)",
                                                "Cargo(C1)",
                                                "Cargo(C2)",
                                                "Plane(P1)",
                                                "Plane(P2)",
                                                "Airport(JFK)",
                                                "Airport(SFO)"]);
    # Load Action Schema
    local precondition_positive::Array{Expression, 1} = map(expr, ["At(c, a)",
                                                            "At(p, a)",
                                                            "Cargo(c)",
                                                            "Plane(p)",
                                                            "Airport(a)"]);
    local precondition_negated::Array{Expression, 1} = [];
    local effect_add_list::Array{Expression, 1} = [expr("In(c, p)")];
    local effect_delete_list::Array{Expression, 1} = [expr("At(c, a)")];
    local load::PlanningAction = PlanningAction(expr("Load(c, p, a)"),
                                                (precondition_positive, precondition_negated),
                                                (effect_add_list, effect_delete_list));
    # Unload Action Schema
    precondition_positive = map(expr, ["In(c, p)", "At(p, a)", "Cargo(c)", "Plane(p)", "Airport(a)"]);
    precondition_negated = [];
    effect_add_list = [expr("At(c, a)")];
    effect_delete_list = [expr("In(c, p)")];
    local unload::PlanningAction = PlanningAction(expr("Unload(c, p, a)"),
                                                (precondition_positive, precondition_negated),
                                                (effect_add_list, effect_delete_list));
    # Fly Action Schema
    precondition_positive = map(expr, ["At(p, f)", "Plane(p)", "Airport(f)", "Airport(to)"]);
    precondition_negated = [];
    effect_add_list = [expr("At(p, to)")];
    effect_delete_list = [expr("At(p, f)")];
    local fly::PlanningAction = PlanningAction(expr("Fly(p, f, to)"),
                                                (precondition_positive, precondition_negated),
                                                (effect_add_list, effect_delete_list));
    return PDDL(initial, [load, unload, fly], air_cargo_pddl_goal_test,
                goals=map(expr, ["At(C1, JFK)", "At(C2, SFO)"]));
end

function spare_tire_pddl_goal_test(kb::FirstOrderLogicKnowledgeBase)
    return all((function(ans)
                    if (typeof(ans) <: Bool)
                        return ans;
                    else
                        if (length(ans) == 0)   # length of Tuple
                            return false;
                        else
                            return true;
                        end
                    end
                end),
                collect(ask(kb, q) for q in (expr("At(Spare, Axle)"),)));
end

"""
    spare_tire_pddl()

Return a PDDL representing the spare tire planning problem (Fig. 10.2).
"""
function spare_tire_pddl()
    local initial::Array{Expression, 1} = map(expr, ["Tire(Flat)",
                                                    "Tire(Spare)",
                                                    "At(Flat, Axle)",
                                                    "At(Spare, Trunk)"]);
    # Remove Action Schema
    local precondition_positive::Array{Expression, 1} = [expr("At(obj, loc)")];
    local precondition_negated::Array{Expression, 1} = [];
    local effect_add_list::Array{Expression, 1} = [expr("At(obj, Ground)")];
    local effect_delete_list::Array{Expression, 1} = [expr("At(obj, loc)")];
    local remove::PlanningAction = PlanningAction(expr("Remove(obj, loc)"),
                                                (precondition_positive, precondition_negated),
                                                (effect_add_list, effect_delete_list));
    # PutOn Action Schema
    precondition_positive = map(expr, ["Tire(t)", "At(t, Ground)"]);
    precondition_negated = [expr("At(Flat, Axle)")];
    effect_add_list = [expr("At(t, Axle)")];
    effect_delete_list = [expr("At(t, Ground)")];
    local put_on::PlanningAction = PlanningAction(expr("PutOn(t, Axle)"),
                                                    (precondition_positive, precondition_negated),
                                                    (effect_add_list, effect_delete_list));
    # LeaveOvernight Action Schema
    precondition_positive = [];
    precondition_negated = [];
    effect_add_list = [];
    effect_delete_list = map(expr, ["At(Spare, Ground)", "At(Spare, Axle)", "At(Spare, Trunk)",
                                    "At(Flat, Ground)", "At(Flat, Axle)", "At(Flat, Trunk)"]);
    local leave_overnight::PlanningAction = PlanningAction(expr("LeaveOvernight"),
                                                            (precondition_positive, precondition_negated),
                                                            (effect_add_list, effect_delete_list));
    return PDDL(initial, [remove, put_on, leave_overnight], spare_tire_pddl_goal_test,
                goals=[expr("At(Spare, Axle)")]);
end

function three_block_tower_pddl_goal_test(kb::FirstOrderLogicKnowledgeBase)
    return all((function(ans)
                    if (typeof(ans) <: Bool)
                        return ans;
                    else
                        if (length(ans) == 0)   #length of Tuple
                            return false;
                        else
                            return true;
                        end
                    end
                end),
                collect(ask(kb, q) for q in (expr("On(A, B)"), expr("On(B, C)"))));
end

"""
    three_block_tower_pddl()

Return a PDDL representing the building of a three-block tower planning problem (Fig. 10.3).
"""
function three_block_tower_pddl()
    local initial::Array{Expression, 1} = map(expr, ["On(A, Table)",
                                                    "On(B, Table)",
                                                    "On(C, A)",
                                                    "Block(A)",
                                                    "Block(B)",
                                                    "Block(C)",
                                                    "Clear(B)",
                                                    "Clear(C)"]);
    # Move Action Schema
    local precondition_positive::Array{Expression, 1} = map(expr, ["On(b, x)", "Clear(b)", "Clear(y)", "Block(b)", "Block(y)"]);
    local precondition_negated::Array{Expression, 1} = [];
    local effect_add_list::Array{Expression, 1} = [expr("On(b, y)"), expr("Clear(x)")];
    local effect_delete_list::Array{Expression, 1} = [expr("On(b, x)"), expr("Clear(y)")];
    local move::PlanningAction = PlanningAction(expr("Move(b, x, y)"),
                                                (precondition_positive, precondition_negated),
                                                (effect_add_list, effect_delete_list));
    # MoveToTable Action Schema
    precondition_positive = map(expr, ["On(b, x)", "Clear(b)", "Block(b)"]);
    precondition_negated = [];
    effect_add_list = [expr("On(b, Table)"), expr("Clear(x)")];
    effect_delete_list = [expr("On(b, x)")];
    local move_to_table::PlanningAction = PlanningAction(expr("MoveToTable(b, x)"),
                                                        (precondition_positive, precondition_negated),
                                                        (effect_add_list, effect_delete_list));
    return PDDL(initial, [move, move_to_table], three_block_tower_pddl_goal_test,
                goals=map(expr, ["On(A, B)", "On(B, C)"]));
end

function have_cake_and_eat_cake_too_pddl_goal_test(kb::FirstOrderLogicKnowledgeBase)
    return all((function(ans)
                    if (typeof(ans) <: Bool)
                        return ans;
                    else
                        if (length(ans) == 0)   # length of Tuple
                            return false;
                        else
                            return true;
                        end
                    end
                end),
                collect(ask(kb, q) for q in (expr("Have(Cake)"), expr("Eaten(Cake)"))));
end

"""
    have_cake_and_eat_cake_too_pddl()

Return a PDDL representing the 'have cake and eat cake too' planning problem (Fig. 10.7).
"""
function have_cake_and_eat_cake_too_pddl()
    local initial::Array{Expression, 1} = [expr("Have(Cake)")];
    # Eat Cake Action Schema
    local precondition_positive::Array{Expression, 1} = [expr("Have(Cake)")];
    local precondition_negated::Array{Expression, 1} = [];
    local effect_add_list::Array{Expression, 1} = [expr("Eaten(Cake)")];
    local effect_delete_list::Array{Expression, 1} = [expr("Have(Cake)")];
    local eat_cake::PlanningAction = PlanningAction(expr("Eat(Cake)"),
                                                    (precondition_positive, precondition_negated),
                                                    (effect_add_list, effect_delete_list));
    # Bake Cake Action Schema
    precondition_positive = [];
    precondition_negated = [expr("Have(Cake)")];
    effect_add_list = [expr("Have(Cake)")];
    effect_delete_list = [];
    local bake_cake::PlanningAction = PlanningAction(expr("Bake(Cake)"),
                                                    (precondition_positive, precondition_negated),
                                                    (effect_add_list, effect_delete_list));
    return PDDL(initial, [eat_cake, bake_cake], have_cake_and_eat_cake_too_pddl_goal_test,
                goals=map(expr, ["Have(Cake)", "Eaten(Cake)"]));
end

mutable struct PlanningLevel
    positive_kb::FirstOrderLogicKnowledgeBase
    current_state_positive::Array{Expression, 1}    #current state of the planning problem
    current_state_negated::Array{Expression, 1}     #current state of the planning problem
    current_action_links_positive::Dict             #current actions to current state link
    current_action_links_negated::Dict              #current actions to current state link
    current_state_links_positive::Dict              #current state to action link
    current_state_links_negated::Dict               #current state to action link
    next_action_links::Dict                         #current action to next state link
    next_state_links_positive::Dict                 #next state to current action link
    next_state_links_negated::Dict                  #next state to current action link
    mutex_links::Array{Set, 1}                      #each mutex relation is a Set of 2 actions/literals

    function PlanningLevel(p_kb::FirstOrderLogicKnowledgeBase, n_kb::FirstOrderLogicKnowledgeBase)
        return new(p_kb, p_kb.clauses, n_kb.clauses, Dict(), Dict(), Dict(), Dict(), Dict(), Dict(), Dict(), []);
    end
end

function find_mutex_links(level::PlanningLevel)
    # Inconsistent effects condition between 2 action schemas at a given level
    for positive_effect in keys(level.next_state_links_positive)
        negated_effect = positive_effect;
        if (haskey(level.next_state_links_negated, negated_effect))
            for a in level.next_state_links_positive[positive_effect]
                for b in level.next_state_links_negated[negated_effect]
                    if (!(Set([a, b]) in level.mutex_links))
                        push!(level.mutex_links, Set([a, b]));
                    end
                end
            end
        end
    end
    # Inference condition between 2 action schemas at a given level
    for positive_precondition in keys(level.current_state_links_positive)
        negated_effect = positive_precondition;
        if (haskey(level.next_state_links_negated, negated_effect))
            for a in level.current_state_links_positive[positive_precondition]
                for b in level.next_state_links_negated[negated_effect]
                    if (!(Set([a, b]) in level.mutex_links))
                        push!(level.mutex_links, Set([a, b]));
                    end
                end
            end
        end
    end
    for negated_precondition in keys(level.current_state_links_negated)
        positive_effect = negated_precondition;
        if (haskey(level.next_state_links_positive, positive_effect))
            for a in level.next_state_links_positive[positive_effect]
                for b in level.current_state_links_negated[negated_precondition]
                    if (!(Set([a, b]) in level.mutex_links))
                        push!(level.mutex_links, Set([a, b]));
                    end
                end
            end
        end
    end
    # Competing needs condition between 2 action schemas
    for positive_precondition in keys(level.current_state_links_positive)
        negated_precondition = positive_precondition;
        if (haskey(level.current_state_links_negated, negated_precondition))
            for a in level.current_state_links_positive[positive_precondition]
                for b in level.current_state_links_negated[negated_precondition]
                    if (!(Set([a, b]) in level.mutex_links))
                        push!(level.mutex_links, Set([a, b]));
                    end
                end
            end
        end
    end
    # Inconsistent support condition
    local state_mutex_links::AbstractVector = [];
    for pair in level.mutex_links
        collected_pair::AbstractVector = collect(pair);
        next_state_1 = level.next_action_links[collected_pair[1]];
        if (length(collected_pair) == 2)
            next_state_2 = level.next_action_links[collected_pair[2]];
        else
            next_state_2 = level.next_action_links[collected_pair[1]];
        end
        if ((length(next_state_1) == 1) && (length(next_state_2) == 1))
            push!(state_mutex_links, Set([next_state_1[1], next_state_2[1]]));
        end
    end
    level.mutex_links = vcat(level.mutex_links, state_mutex_links);
    nothing;
end

function build_level_links_permute_arguments(depth::Int64, objects::AbstractVector, current_permutation::Tuple, permutations_array::AbstractVector)
    if (depth == 0)
        push!(permutations_array, current_permutation);
    elseif (depth < 0)
        error("build_level_links_permute_arguments(): Found negative depth!");
    else
        for (i, item) in enumerate(objects)
            build_level_links_permute_arguments((depth - 1),
                                                Tuple((objects[1:(i - 1)]..., objects[(i + 1):end]...,)),
                                                Tuple((current_permutation..., item)),
                                                permutations_array)
        end
    end
end

function build_level_links_permute_arguments(depth::Int64, objects::Tuple, current_permutation::Tuple, permutations_array::AbstractVector)
    if (depth == 0)
        push!(permutations_array, current_permutation);
    elseif (depth < 0)
        error("build_level_links_permute_arguments(): Found negative depth!");
    else
        for (i, item) in enumerate(objects)
            build_level_links_permute_arguments((depth - 1),
                                                Tuple((objects[1:(i - 1)]..., objects[(i + 1):end]...,)),
                                                Tuple((current_permutation..., item)),
                                                permutations_array)
        end
    end
end

function build_level_links(level::PlanningLevel, actions::AbstractVector, objects::Set)
    # Create persistence actions for positive states
    for clause in level.current_state_positive
        level.current_action_links_positive[Expression("Persistence", clause)] = [clause];
        level.next_action_links[Expression("Persistence", clause)] = [clause];
        level.current_state_links_positive[clause] = [Expression("Persistence", clause)];
        level.next_state_links_positive[clause] = [Expression("Persistence", clause)];
    end
    # Create persistence actions for negated states
    for clause in level.current_state_negated
        not_expression = Expression("not"*clause.operator, clause.arguments);
        level.current_action_links_negated[Expression("Persistence", not_expression)] = [clause];
        level.next_action_links[Expression("Persistence", not_expression)] = [clause];
        level.current_state_links_negated[clause] = [Expression("Persistence", not_expression)];
        level.next_state_links_negated[clause] = [Expression("Persistence", not_expression)];
    end
    # Recursively collect num_arg depth, collecting a Tuple of Tuples
    for action in actions
        local num_arguments::Int64 = length(action.arguments);
        local possible_arguments::AbstractVector = [];
        build_level_links_permute_arguments(num_arguments, collect(objects), (), possible_arguments);
        for argument in possible_arguments
            if (check_precondition(action, level.positive_kb, argument))
                for (number, symbol) in enumerate(action.arguments)
                    if (!all(islowercase, symbol.operator))
                        argument = Tuple((argument[1:(number - 1)]..., symbol, argument[(number + 1):end]...,));
                    end
                end
                local new_action::Expression = substitute(action, Expression(action.name, action.arguments), argument);
                level.current_action_links_positive[new_action] = [];
                level.current_action_links_negated[new_action] = [];
                local new_clause::Expression;
                for clause in action.precondition_positive
                    new_clause = substitute(action, clause, argument);
                    push!(level.current_action_links_positive[new_action], new_clause);
                    if (haskey(level.current_state_links_positive, new_clause))
                        push!(level.current_state_links_positive[new_clause], new_action);
                    else
                        level.current_state_links_positive[new_clause] = [new_action];
                    end
                end
                for clause in action.precondition_negated
                    new_clause = substitute(action, clause, argument);
                    push!(level.current_action_links_negated[new_action], new_clause);
                    if (haskey(level.current_state_links_negated, new_clause))
                        push!(level.current_state_links_negated[new_clause], new_action);
                    else
                        level.current_state_links_negated[new_clause] = [new_action];
                    end
                end
                level.next_action_links[new_action] = [];
                for clause in action.effect_add_list
                    new_clause = substitute(action, clause, argument);
                    push!(level.next_action_links[new_action], new_clause);
                    if (haskey(level.next_state_links_positive, new_clause))
                        push!(level.next_state_links_positive[new_clause], new_action);
                    else
                        level.next_state_links_positive[new_clause] = [new_action];
                    end
                end
                for clause in action.effect_delete_list
                    new_clause = substitute(action, clause, argument);
                    push!(level.next_action_links[new_action], new_clause);
                    if (haskey(level.next_state_links_negated, new_clause))
                        push!(level.next_state_links_negated[new_clause], new_action);
                    else
                        level.next_state_links_negated[new_clause] = [new_action];
                    end
                end
            end
        end
    end
    nothing;
end

function perform_actions(level::PlanningLevel)
    local new_kb_positive::FirstOrderLogicKnowledgeBase = FirstOrderLogicKnowledgeBase(Array{Expression, 1}(collect(Set(collect(keys(level.next_state_links_positive))))));
    local new_kb_negated::FirstOrderLogicKnowledgeBase = FirstOrderLogicKnowledgeBase(Array{Expression, 1}(collect(Set(collect(keys(level.next_state_links_negated))))));
    return PlanningLevel(new_kb_positive, new_kb_negated);
end

function planning_combinations(items::AbstractVector) #ordered permutations of length 2
    local combinations::AbstractVector = [];
    for (i, a) in enumerate(items)
        for b in items[(i + 1):end]
            push!(combinations, (a, b));
        end
    end
    return combinations;
end

#=

    PlanningGraph is an implementation of a planning graph data structure.

    The planning graph is organized into levels based on the given PDDL

    and negated knowledge base.

=#
struct PlanningGraph
    pddl::AbstractPDDL
    levels::Array{PlanningLevel, 1}
    objects::Set{Expression}

    function PlanningGraph(pddl::T, n_kb::FirstOrderLogicKnowledgeBase) where {T <: AbstractPDDL}
        return new(pddl, [PlanningLevel(pddl.kb, n_kb)], Set(collect(arg for clause in vcat(pddl.kb.clauses, n_kb.clauses) for arg in clause.arguments)));
    end
end

function expand_graph(pg::PlanningGraph)
    local last_level = pg.levels[length(pg.levels)];
    build_level_links(last_level, pg.pddl.actions, pg.objects);
    find_mutex_links(last_level);
    push!(pg.levels, perform_actions(last_level));
    nothing;
end

function non_mutex_goals(pg::PlanningGraph, goals::AbstractVector, index::Int64)
    local goal_combinations::AbstractVector = planning_combinations(goals);
    for goal in goal_combinations
        if (index < 0)
            if (Set(collect(goal)) in reverse(pg.levels)[abs(index)].mutex_links)
                return false;
            end
        else
            error("non_mutex_goals(): Expected negative index, got ", index, "!");
        end
    end
    return true;
end

#=

    GraphPlanProblem is a data structure that stores the 'graph', 'nogoods',

    and 'solution' variables of a given Graphplan planning problem.

=#
struct GraphPlanProblem
    graph::PlanningGraph
    nogoods::AbstractVector
    solution::AbstractVector

    function GraphPlanProblem(pddl::AbstractPDDL, n_kb::FirstOrderLogicKnowledgeBase)
        return new(PlanningGraph(pddl, n_kb), [], []);
    end
end

function check_level_off(gpp::GraphPlanProblem)
    local first_check::Bool = (Set(reverse(gpp.graph.levels)[1].current_state_positive) == Set(reverse(gpp.graph.levels)[2].current_state_positive));
    local second_check::Bool = (Set(reverse(gpp.graph.levels)[1].current_state_negated) == Set(reverse(gpp.graph.levels)[2].current_state_negated));
    return (first_check && second_check);
end

function extract_solution(gpp::GraphPlanProblem, goals_positive::AbstractVector, goals_negated::AbstractVector, index::Int64)
    local level::PlanningLevel;
    if (index < 0)
        level = reverse(gpp.graph.levels)[abs(index)];
    else
        error("extract_solution(): Expected negative index, got ", index, "!");
    end
    if (!non_mutex_goals(gpp.graph, vcat(goals_positive, goals_negated), index))
        push!(gpp.nogoods, (level, goals_positive, goals_negated));
        return nothing;
    end
    level = reverse(gpp.graph.levels)[abs(index - 1)];
    local actions::AbstractVector = [];
    for goal in goals_positive
        push!(actions, level.next_state_links_positive[goal]);
    end
    for goal in goals_negated
        push!(actions, level.next_state_links_negated[goal]);
    end

    # Create all possible combinations of actions by using finding the cartesian product.
    local action_combinations::AbstractVector = iterable_cartesian_product(actions);
    # Remove action combinations that contain mutexes.
    local non_mutex_actions::AbstractVector = [];
    for action_list in action_combinations
        action_pairs = planning_combinations(collect(Set(action_list)));
        push!(non_mutex_actions, collect(Set(action_list)));
        for pair in action_pairs
            if (Set(collect(pair)) in level.mutex_links)
                pop!(non_mutex_actions);
                break;
            end
        end
    end

    for action_list in non_mutex_actions
        if (!([action_list, index] in gpp.solution))
            push!(gpp.solution, [action_list, index]);
            local new_goals_positive::AbstractVector = [];
            local new_goals_negated::AbstractVector = [];
            for action in Set(action_list)
                if (haskey(level.current_action_links_positive, action))
                    new_goals_positive = vcat(new_goals_positive, level.current_action_links_positive[action]);
                end
                if (haskey(level.current_action_links_negated, action))
                    new_goals_negated = vcat(new_goals_negated, level.current_action_links_negated[action]);
                end
            end
            if ((abs(index) + 1) == length(gpp.graph.levels))
                return nothing;
            elseif ((level, new_goals_positive, new_goals_negated) in gpp.nogoods)
                return nothing;
            else
                extract_solution(gpp, new_goals_positive, new_goals_negated, (index - 1))
            end
        end
    end
    local solution::AbstractVector = [];
    for item in gpp.solution
        if (item[2] == -1)
            push!(solution, [item[1]]);
        else
            push!(reverse(solution)[1], item[1]);
        end
    end
    for (i, item) in enumerate(solution)
        solution[i] = reverse(item);
    end
    return solution;
end

function goal_test(gpp::GraphPlanProblem, goals::AbstractVector)    #goal_test() for graphplan()
    local positive_kb::FirstOrderLogicKnowledgeBase = reverse(gpp.graph.levels)[1].positive_kb;
    return all((function(ans)
                    if (typeof(ans) <: Bool)
                        return ans;
                    else
                        if (length(ans) == 0)   # length of Tuple
                            return false;
                        else
                            return true;
                        end
                    end
                end),
                collect(ask(positive_kb, goal) for goal in goals));
end

"""
    graphplan(gpp::GraphPlanProblem, goals::Tuple)


Apply the Graphplan algorithm (Fig. 10.9) to the given planning problem 'gpp' and goal state 'goals'.
Return the solution (the empty plan when the goals hold in the initial state) or 'nothing' on failure.
"""
function graphplan(gpp::GraphPlanProblem, goals::Tuple)
    local goals_positive::AbstractVector = goals[1];
    local goals_negated::AbstractVector = goals[2];
    while (true)
        if (goal_test(gpp, goals_positive) && non_mutex_goals(gpp.graph, vcat(goals_positive, goals_negated), -1))
            if (length(gpp.graph.levels) == 1)
                return [];      # the goals hold in the initial state: the empty plan
            end
            solution = extract_solution(gpp, goals_positive, goals_negated, -1);
            if (!(typeof(solution) <: Nothing))
                return solution;
            end
        end
        expand_graph(gpp.graph);
        if ((length(gpp.graph.levels) > 1) && check_level_off(gpp))
            return nothing;
        end
    end
    return nothing;
end

function doubles_tennis_pddl_goal_test(kb::FirstOrderLogicKnowledgeBase)
    return all((function(ans)
                    if (typeof(ans) <: Bool)
                        return ans;
                    else
                        if (length(ans) == 0)   #length of Tuple
                            return false;
                        else
                            return true;
                        end
                    end
                end),
                collect(ask(kb, q) for q in map(expr, ["Returned(Ball)", "At(a, RightNet)", "At(a, LeftNet)"])));
end

"""
    doubles_tennis_pddl()

Return a PDDL representing the doubles tennis planning problem (Fig. 11.10).

The PlanningActions 'hit' and 'go' both take 3 arguments because their
preconditions will not be satisfied without the 'loc' variable.
This occurs when substituting propositional logic variables within
the check_precondition() function.
"""
function doubles_tennis_pddl()
    local initial::Array{Expression, 1} = map(expr, ["At(A, LeftBaseLine)",
                                                    "At(B, RightNet)",
                                                    "Approaching(Ball, RightBaseLine)",
                                                    "Partner(A, B)",
                                                    "Partner(B, A)"]);
    # Hit Action Schema
    local precondition_positive::Array{Expression, 1} = map(expr, ["Approaching(Ball, loc)", "At(actor, loc)"]);
    local precondition_negated::Array{Expression, 1} = [];
    local effect_add_list::Array{Expression, 1} = [expr("Returned(Ball)")];
    local effect_delete_list::Array{Expression, 1} = [];
    local hit::PlanningAction = PlanningAction(expr("Hit(actor, loc, Ball)"),
                                                (precondition_positive, precondition_negated),
                                                (effect_add_list, effect_delete_list));
    # Go Action Schema
    precondition_positive = [expr("At(actor, loc)")];
    precondition_negated = [];
    effect_add_list = [expr("At(actor, to)")];
    effect_delete_list = [expr("At(actor, loc)")];
    local go::PlanningAction = PlanningAction(expr("Go(actor, loc, to)"),
                                            (precondition_positive, precondition_negated),
                                            (effect_add_list, effect_delete_list));
    return PDDL(initial, [hit, go], doubles_tennis_pddl_goal_test);
end

#=

    PlanningHighLevelAction (HLA) is an action schema with resource constraints and refinements.

=#
mutable struct PlanningHighLevelAction <: AbstractPlanningAction
    name::String
    arguments::Tuple
    precondition_positive::Array{Expression, 1}
    precondition_negated::Array{Expression, 1}
    effect_add_list::Array{Expression, 1}
    effect_delete_list::Array{Expression, 1}
    duration::Int64
    consumes::Dict
    uses::Dict
    completed::Bool
    priority::Int64     #undefined field used to schedule multiple HLAs
    job_group::Int64    #undefined field used to schedule multiple HLAs

    function PlanningHighLevelAction(action::Expression,
                                    precondition::Tuple{Vararg{Array{Expression, 1}, 2}},
                                    effect::Tuple{Vararg{Array{Expression, 1}, 2}};
                                    duration::Int64=0,
                                    consumes::Dict=Dict(),
                                    uses::Dict=Dict())
        return new(action.operator, action.arguments, precondition[1], precondition[2], effect[1], effect[2], duration, consumes, uses, false);
    end
end

"""
    execute_action(hla, job_order, available_resources, kb, arguments)

Execute the given action 'hla' on the knowledge base of the planning problem.
This function checks for resources and job order execution required for the action to be executed.
"""
function execute_action(hla::PlanningHighLevelAction, job_order::Array{Array{PlanningHighLevelAction, 1}, 1}, available_resources::Dict, kb::AbstractKnowledgeBase, arguments::Tuple)
    if (!check_consumes_resource(hla, available_resources))
        error(@sprintf("execute_action(): High-level action \"%s\"'s consumable constraint was not satisfied!", hla.name));
    elseif (!check_uses_resource(hla, available_resources))
        error(@sprintf("execute_action(): High-level action \"%s\"'s reusable constraint was not satisfied!", hla.name));
    elseif (!check_job_order(hla, job_order))
        error(@sprintf("execute_action(): High-level action \"%s\" is not scheduled to execute! All scheduled unexecuted actions should run first!", hla.name));
    end

    # Execute 'hla' like a primitive action within this method to avoid confusion of
    # calling execute_action() within execute_action().

    if (!(check_precondition(hla, kb, arguments)))
        error(@sprintf("execute_action(): High-level action \"%s\" preconditions are not satisfied!", hla.name));
    end
    # Retract negated literals to knowledge base 'kb'.
    for clause in hla.effect_delete_list
        retract(kb, substitute(hla, clause, arguments));
    end
    # Add positive literals to knowledge base 'kb'.
    for clause in hla.effect_add_list
        tell(kb, substitute(hla, clause, arguments));
    end

    for resource in keys(hla.consumes)
        available_resources[resource] = available_resources[resource] - hla.consumes[resource];
    end

    # Update current high-level action task as completed.
    hla.completed = true;
    nothing;
end

function check_consumes_resource(hla::PlanningHighLevelAction, available_resources::Dict)
    for resource in keys(hla.consumes)
        if (!haskey(available_resources, resource))
            return false;
        elseif (available_resources[resource] < (hla.consumes)[resource])
            return false;
        end
    end
    return true;
end

function check_uses_resource(hla::PlanningHighLevelAction, available_resources::Dict)
    for resource in keys(hla.uses)
        if (!haskey(available_resources, resource))
            return false;
        elseif (available_resources[resource] < (hla.uses)[resource])
            return false;
        end
    end
    return true;
end

function check_job_order(hla::PlanningHighLevelAction, job_order::Array{Array{PlanningHighLevelAction, 1}, 1})
    for jobs in job_order
        if (hla in jobs)
            for job in jobs
                if (job == hla)
                    return true;
                elseif (!job.completed)
                    return false;
                end
            end
        end
    end
    return true;
end

#=

    HighLevelPDDL is a high-level Planning Domain Definition Language (PDDL) and is used to

    define a search problem. The HighLevelPDDL includes job scheduling and resource constraints

    in addition to the states, action schemas, and the goal test found in the PDDL datatype.

=#
struct HighLevelPDDL <: AbstractPDDL 
    kb::FirstOrderLogicKnowledgeBase
    actions::Array{PlanningHighLevelAction, 1}
    goal_test::Function
    jobs::Array{Array{PlanningHighLevelAction, 1}, 1}
    resources::Dict

    function HighLevelPDDL(initial_state::Array{Expression, 1}, actions::Array{PlanningHighLevelAction, 1}, goal_test::Function; jobs::Array{Array{PlanningHighLevelAction, 1}, 1}=Array{Array{PlanningHighLevelAction, 1}, 1}(), resources::Dict=Dict())
        return new(FirstOrderLogicKnowledgeBase(initial_state), actions, goal_test, jobs, resources);
    end
end

"""
    execute_action(plan, action)

Execute the first relevant PlanningHighLevelAction associated with action 'action'
on the given planning problem's knowledge base.
"""
function execute_action(plan::HighLevelPDDL, action::PlanningHighLevelAction)
    local arguments::Tuple = action.arguments;
    local relevant_actions::AbstractVector = collect(a for a in plan.actions if (a.name == action.name));
    if (length(relevant_actions) == 0)
        error(@sprintf("execute_action(): High-level action \"%s\" not found!", action.name));
    else
        local first_relevant_action::PlanningHighLevelAction = relevant_actions[1];
        execute_action(first_relevant_action, plan.jobs, plan.resources, plan.kb, arguments);
    end
    nothing;
end

"""
    get_result(plan, action)

Return the planning problem after executing the given high-level action 'action'.
"""
function get_result(plan::HighLevelPDDL, action::PlanningHighLevelAction)
    execute_action(plan, action);
    return plan;
end

function get_result(plan::HighLevelPDDL, action::Nothing)
    return plan;
end

"""
    refinements(hla, state, dict)

Return a action sequence such that each refinement's preconditions of 'hla' are satisfied by
the given state of the planning problem 'state'.
"""
function refinements(hla::PlanningHighLevelAction, state::HighLevelPDDL, dict::Dict)
    local solution::Array{PlanningHighLevelAction, 1} = Array{PlanningHighLevelAction, 1}();
    local indices::AbstractVector = collect(i for (i, x) in enumerate(dict["HLA"]) if (expr(x).operator == hla.name));
    for i in indices
        local action::PlanningHighLevelAction = PlanningHighLevelAction(expr(dict["steps"][i][1]),
                                                                        (collect(expr(x) for x in dict["precondition_positive"][i]), collect(expr(x) for x in dict["precondition_negated"][i])),
                                                                        (collect(expr(x) for x in dict["effect_add_list"][i]), collect(expr(x) for x in dict["effect_delete_list"][i])));
        if (check_precondition(hla, state.kb, action.arguments))
            push!(solution, action);
        end
    end
    return solution;
end

"""
    hierarchical_search(problem::HighLevelPDDL, hierarchy::Dict)

Apply the breadth-first hierarchical search (Fig. 11.5) to the high-level planning problem,
starting from the plan made of its first action, and return a primitive plan (an array of
PlanningHighLevelActions) that reaches the goal from the initial state, or 'nothing' on failure.
'hierarchy' maps the Expression of each high-level action to the array of its refinements (each
an array of actions); the actions without refinements are primitive. A plan is refined at its
first high-level action, with the refinements whose first action is applicable in the outcome of
the primitive prefix of the plan. When the goal holds in the initial state the plan is empty, as
the refinement [] of Act in section 11.4. The knowledge base of the problem is not changed.
"""
function hierarchical_search(problem::HighLevelPDDL, hierarchy::Dict)
    local initial = Set{Expression}(problem.kb.clauses);
    if (problem.goal_test(FirstOrderLogicKnowledgeBase(collect(initial))))
        return PlanningHighLevelAction[];   # the goal holds initially: the empty plan
    end
    local frontier::FIFOQueue = FIFOQueue();
    push!(frontier, [first(problem.actions)]);
    while (length(frontier) != 0)
        local plan::AbstractVector = pop!(frontier);
        local index = findfirst(a -> is_high_level_action(a, hierarchy), plan);
        local prefix::AbstractVector = (index === nothing) ? plan : plan[1:(index - 1)];
        # the outcome of the primitive prefix, or nothing if it cannot be executed
        local outcome::Union{Nothing, Set{Expression}} = initial;
        for action in prefix
            if (!angelic_applicable(action, outcome))
                outcome = nothing;
                break;
            end
            outcome = angelic_result(action, outcome);
        end
        if (outcome === nothing)
            continue;
        elseif (index === nothing)
            if (problem.goal_test(FirstOrderLogicKnowledgeBase(collect(outcome))))
                return plan;
            end
        else
            for sequence in angelic_refinements(plan[index], outcome, hierarchy)
                push!(frontier, vcat(prefix, sequence, plan[(index + 1):end]));
            end
        end
    end
    return nothing;
end

#=

    AngelicHighLevelAction is a high-level action with angelic semantics: besides its

    preconditions, it has an optimistic and a pessimistic description of its effects, each an

    array of strings, where "X" adds the literal X, "~X" deletes it, "$+X" possibly adds it,

    "$-X" possibly deletes it, and "$$X" possibly adds or deletes it.

=#
struct AngelicHighLevelAction <: AbstractPlanningAction
    name::String
    arguments::Tuple
    precondition_positive::Array{Expression, 1}
    precondition_negated::Array{Expression, 1}
    optimistic::Array{String, 1}
    pessimistic::Array{String, 1}

    function AngelicHighLevelAction(action::Expression,
                                    precondition::Tuple{Vararg{Array{Expression, 1}, 2}},
                                    optimistic::Array{String, 1},
                                    pessimistic::Array{String, 1})
        return new(action.operator, action.arguments, precondition[1], precondition[2], optimistic, pessimistic);
    end
end

"""
    angelic_action(hla::AngelicHighLevelAction; optimistic::Bool=true)

Return the array of PlanningHighLevelActions that the optimistic (or the pessimistic)
description of the angelic action 'hla' stands for: a possibly added (or deleted) literal
gives two actions, one that adds (deletes) it and one that leaves it unchanged, and a literal
possibly added or deleted gives three.
"""
function angelic_action(hla::AngelicHighLevelAction; optimistic::Bool=true)
    local effects::AbstractVector = [(Array{Expression, 1}(), Array{Expression, 1}())];     # (add list, delete list)
    for description in if_(optimistic, hla.optimistic, hla.pessimistic)
        local new_effects::AbstractVector = [];
        for (add_list, delete_list) in effects
            if (startswith(description, "\$\$"))
                local literal::Expression = expr(description[3:end]);
                push!(new_effects, (vcat(add_list, [literal]), delete_list));
                push!(new_effects, (add_list, vcat(delete_list, [literal])));
                push!(new_effects, (add_list, delete_list));
            elseif (startswith(description, "\$+"))
                push!(new_effects, (vcat(add_list, [expr(description[3:end])]), delete_list));
                push!(new_effects, (add_list, delete_list));
            elseif (startswith(description, "\$-"))
                push!(new_effects, (add_list, vcat(delete_list, [expr(description[3:end])])));
                push!(new_effects, (add_list, delete_list));
            elseif (startswith(description, "~"))
                push!(new_effects, (add_list, vcat(delete_list, [expr(description[2:end])])));
            else
                push!(new_effects, (vcat(add_list, [expr(description)]), delete_list));
            end
        end
        effects = new_effects;
    end
    return collect(PlanningHighLevelAction(Expression(hla.name, hla.arguments...),
                                            (hla.precondition_positive, hla.precondition_negated),
                                            (add_list, delete_list))
                    for (add_list, delete_list) in effects);
end

#=

    AngelicPlanningProblem is a planning problem whose states are sets of the literals that

    hold, with a goal test on these sets.

=#
struct AngelicPlanningProblem
    initial::Set{Expression}
    goal_test::Function

    function AngelicPlanningProblem(initial::Set{Expression}, goal_test::Function)
        return new(initial, goal_test);
    end

    function AngelicPlanningProblem(initial::Array{Expression, 1}, goals::Array{Expression, 1})
        return new(Set{Expression}(initial), (function(state::Set{Expression})return all(g in state for g in goals);end));
    end
end

function angelic_applicable(action::T, state::Set{Expression}) where {T <: AbstractPlanningAction}
    return (all(p in state for p in action.precondition_positive) &&
            !any(p in state for p in action.precondition_negated));
end

function angelic_result(action::PlanningHighLevelAction, state::Set{Expression})
    return union(setdiff(state, Set{Expression}(action.effect_delete_list)), Set{Expression}(action.effect_add_list));
end

"""
    angelic_reach(state::Set{Expression}, plan::AbstractVector; optimistic::Bool=true)

Return the set of the states that the sequence of actions 'plan' can reach from 'state'
(REACH+ if 'optimistic', REACH- otherwise): a primitive action reaches one state if its
preconditions hold, and an angelic action reaches the states of every action its description
stands for.
"""
function angelic_reach(state::Set{Expression}, plan::AbstractVector; optimistic::Bool=true)
    local states::Set{Set{Expression}} = Set{Set{Expression}}([state]);
    for step in plan
        local next_states::Set{Set{Expression}} = Set{Set{Expression}}();
        local descriptions::AbstractVector = (typeof(step) <: AngelicHighLevelAction) ? angelic_action(step, optimistic=optimistic) : [step];
        for s in states
            for action in descriptions
                if (angelic_applicable(action, s))
                    push!(next_states, angelic_result(action, s));
                end
            end
        end
        states = next_states;
    end
    return states;
end

function is_high_level_action(action::T, hierarchy::Dict) where {T <: AbstractPlanningAction}
    return !isempty(get(hierarchy, Expression(action.name, action.arguments...), []));
end

"""
    is_primitive(plan::AbstractVector, hierarchy::Dict)

Return true if no action of 'plan' has a refinement in 'hierarchy'.
"""
function is_primitive(plan::AbstractVector, hierarchy::Dict)
    return !any(is_high_level_action(action, hierarchy) for action in plan);
end

"""
    angelic_refinements(hla, outcome::Set{Expression}, hierarchy::Dict)

Return the refinements of 'hla' in 'hierarchy' (a dictionary from the Expression of an
action to an array of action sequences) whose first action is applicable in 'outcome'.
"""
function angelic_refinements(hla::T, outcome::Set{Expression}, hierarchy::Dict) where {T <: AbstractPlanningAction}
    return collect(sequence for sequence in get(hierarchy, Expression(hla.name, hla.arguments...), [])
                    if (isempty(sequence) || angelic_applicable(first(sequence), outcome)));
end

"""
    making_progress(plan::AbstractVector, initial_plan::AbstractVector)

Return false if 'plan' is the plan the search started from, i.e., if decomposing it would
repeat the same call of angelic_search() and regress forever.
"""
function making_progress(plan::AbstractVector, initial_plan::AbstractVector)
    return !((length(plan) == length(initial_plan)) && all(a === b for (a, b) in zip(plan, initial_plan)));
end

"""
    angelic_search(problem::AngelicPlanningProblem, hierarchy::Dict, initial_plan::AbstractVector)

Apply the hierarchical planning algorithm with angelic semantics (Fig. 11.11) to the given
problem and return a primitive plan (an array of PlanningHighLevelActions), or 'nothing' on
failure. A plan whose optimistic reachable set does not meet the goal is discarded, and a
plan whose pessimistic reachable set meets it is committed to and decomposed; the plan is empty
when the goal holds in the initial state. At top level, call it with [Act] as the initial plan.
"""
function angelic_search(problem::AngelicPlanningProblem, hierarchy::Dict, initial_plan::AbstractVector)
    if (problem.goal_test(problem.initial))
        return [];      # the goal holds initially: the empty plan
    end
    local frontier::FIFOQueue = FIFOQueue();
    push!(frontier, collect(initial_plan));
    while (true)
        if (length(frontier) == 0)
            return nothing;
        end
        local plan::AbstractVector = pop!(frontier);    # the shallowest plan in the frontier
        if (any(problem.goal_test(s) for s in angelic_reach(problem.initial, plan, optimistic=true)))
            if (is_primitive(plan, hierarchy))     # REACH+ is exact for primitive plans
                return plan;
            end
            local guaranteed::AbstractVector = collect(s for s in angelic_reach(problem.initial, plan, optimistic=false)
                                                        if (problem.goal_test(s)));
            if (!isempty(guaranteed) && making_progress(plan, initial_plan))
                return decompose(hierarchy, problem.initial, plan, first(guaranteed));
            end
            local index::Int64 = findfirst(a -> is_high_level_action(a, hierarchy), plan);
            local prefix::AbstractVector = plan[1:(index - 1)];
            local suffix::AbstractVector = plan[(index + 1):end];
            # The prefix is primitive and REACH+ met the goal, so it has exactly one outcome.
            local outcome::Set{Expression} = first(angelic_reach(problem.initial, prefix));
            for sequence in angelic_refinements(plan[index], outcome, hierarchy)
                push!(frontier, vcat(prefix, sequence, suffix));
            end
        end
    end
end

"""
    decompose(hierarchy::Dict, s_0::Set{Expression}, plan::AbstractVector, s_f::Set{Expression})

Refine the plan 'plan', whose pessimistic reachable set from 's_0' holds 's_f', into a primitive
plan, working backward from 's_f': for each action from the last, find a state 's_i' that the
rest of the plan surely reaches and from which the action surely reaches 's_f', and solve the
problem from 's_i' to 's_f' by angelic_search(). Return 'nothing' if some action cannot be refined.
"""
function decompose(hierarchy::Dict, s_0::Set{Expression}, plan::AbstractVector, s_f::Set{Expression})
    local solution::AbstractVector = [];
    plan = collect(plan);
    while (!isempty(plan))
        local action = pop!(plan);
        local s_i::Union{Nothing, Set{Expression}} = nothing;
        for s in angelic_reach(s_0, plan, optimistic=false)
            if (s_f in angelic_reach(s, [action], optimistic=false))
                s_i = s;
                break;
            end
        end
        if (s_i === nothing)
            return nothing;
        end
        local final_state::Set{Expression} = s_f;
        local problem::AngelicPlanningProblem = AngelicPlanningProblem(s_i, (function(state::Set{Expression})return state == final_state;end));
        local sub_solution = angelic_search(problem, hierarchy, [action]);
        if (sub_solution === nothing)
            return nothing;
        end
        solution = vcat(sub_solution, solution);
        s_f = s_i;
    end
    return solution;
end

function job_shop_scheduling_pddl_goal_test(kb::FirstOrderLogicKnowledgeBase)
    return all((function(ans)
                    if (typeof(ans) <: Bool)
                        return ans;
                    else
                        if (length(ans) == 0)   # length of Tuple
                            return false;
                        else
                            return true;
                        end
                    end
                end),
                collect(ask(kb, q) for q in map(expr, ["Has(C1, W1)", "Has(C1, E1)", "Inspected(C1)",
                                                        "Has(C2, W2)", "Has(C2, E2)", "Inspected(C2)",
                                                        "Car(C1)", "Car(C2)",
                                                        "Wheels(W1)", "Wheels(W2)",
                                                        "Engine(E1)", "Engine(E2)"])));
end

"""
    job_shop_scheduling_pddl()

Return a HighLevelPDDL representing the job-shop scheduling planning problem (Fig. 11.1).
"""
function job_shop_scheduling_pddl()
    local initial::Array{Expression, 1} = map(expr, ["Car(C1)", "Car(C2)",
                                                    "Wheels(W1)", "Wheels(W2)",
                                                    "Engine(E1)", "Engine(E2)"]);
    local resources::Dict = Dict([Pair("EngineHoists", 1),
                                Pair("WheelStations", 2),
                                Pair("Inspectors", 2),
                                Pair("LugNuts", 500)]);
    # AddEngine1 high-level action schema
    local precondition_positive::Array{Expression, 1} = [];
    local precondition_negated::Array{Expression, 1} = [expr("Has(C1, E1)")];
    local effect_add_list::Array{Expression, 1} = [expr("Has(C1, E1)")];
    local effect_delete_list::Array{Expression, 1} = [];
    local add_engine_1::PlanningHighLevelAction = PlanningHighLevelAction(expr("AddEngine1"),
                                                                        (precondition_positive, precondition_negated),
                                                                        (effect_add_list, effect_delete_list),
                                                                        duration=30, uses=Dict([Pair("EngineHoists", 1)]));
    # AddEngine2 high-level action schema
    precondition_positive = [];
    precondition_negated = [expr("Has(C2, E2)")];
    effect_add_list = [expr("Has(C2, E2)")];
    effect_delete_list = [];
    local add_engine_2::PlanningHighLevelAction = PlanningHighLevelAction(expr("AddEngine2"),
                                                                        (precondition_positive, precondition_negated),
                                                                        (effect_add_list, effect_delete_list),
                                                                        duration=60, uses=Dict([Pair("EngineHoists", 1)]));
    # AddWheels1 high-level action schema
    precondition_positive = [];
    precondition_negated = [expr("Has(C1, W1)")];
    effect_add_list = [expr("Has(C1, W1)")];
    effect_delete_list = [];
    local add_wheels_1::PlanningHighLevelAction = PlanningHighLevelAction(expr("AddWheels1"),
                                                                        (precondition_positive, precondition_negated),
                                                                        (effect_add_list, effect_delete_list),
                                                                        duration=30, consumes=Dict([Pair("LugNuts", 20)]), uses=Dict([Pair("WheelStations", 1)]));
    # AddWheels2 high-level action schema
    precondition_positive = [];
    precondition_negated = [expr("Has(C2, W2)")];
    effect_add_list = [expr("Has(C2, W2)")];
    effect_delete_list = [];
    local add_wheels_2::PlanningHighLevelAction = PlanningHighLevelAction(expr("AddWheels2"),
                                                                        (precondition_positive, precondition_negated),
                                                                        (effect_add_list, effect_delete_list),
                                                                        duration=15, consumes=Dict([Pair("LugNuts", 20)]), uses=Dict([Pair("WheelStations", 1)]));
    # Inspect1 high-level action schema
    precondition_positive = [];
    precondition_negated = [expr("Inspected(C1)")];
    effect_add_list = [expr("Inspected(C1)")];
    effect_delete_list = [];
    local inspect_1::PlanningHighLevelAction = PlanningHighLevelAction(expr("Inspect1"),
                                                                        (precondition_positive, precondition_negated),
                                                                        (effect_add_list, effect_delete_list),
                                                                        duration=10, uses=Dict([Pair("Inspectors", 1)]));
    # Inspect2 high-level action schema
    precondition_positive = [];
    precondition_negated = [expr("Inspected(C2)")];
    effect_add_list = [expr("Inspected(C2)")];
    effect_delete_list = [];
    local inspect_2::PlanningHighLevelAction = PlanningHighLevelAction(expr("Inspect2"),
                                                                        (precondition_positive, precondition_negated),
                                                                        (effect_add_list, effect_delete_list),
                                                                        duration=10, uses=Dict([Pair("Inspectors", 1)]));
    local job_group_1::Array{PlanningHighLevelAction, 1} = [add_engine_1, add_wheels_1, inspect_1];
    local job_group_2::Array{PlanningHighLevelAction, 1} = [add_engine_2, add_wheels_2, inspect_2];
    return HighLevelPDDL(initial, [add_engine_1, add_engine_2, add_wheels_1, add_wheels_2, inspect_1, inspect_2], job_shop_scheduling_pddl_goal_test, jobs=[job_group_1, job_group_2], resources=resources);
end

#=

    Planning as state-space search (Section 10.2), as a constraint satisfaction problem

    (Section 10.4.3) and as Boolean satisfiability (Section 10.4.1). A state is the set of

    the ground atoms that hold (closed world assumption) and a ground action is a

    PlanningAction whose arguments are objects of the initial state.

=#

function planning_objects(problem::PDDL)
    local objects = Array{Expression, 1}();
    for clause in problem.kb.clauses
        for argument in clause.arguments
            if (!(argument in objects))
                push!(objects, argument);
            end
        end
    end
    return objects;
end

function planning_permutations(objects::AbstractVector, n::Int64)
    if (n == 0)
        return [()];
    end
    return [(o, rest...) for o in objects for rest in planning_permutations(objects, n - 1) if (!(o in rest))];
end

"""
    expand_actions(problem)

Return the ground actions of the planning problem, binding the arguments of every action
schema to the distinct objects of the initial state in every possible way (the bindings are
found by unify_mm, so that the constants of a schema are kept). The ground actions with a
precondition on a static atom (of a predicate that no effect changes) that does not hold in
the initial state are left out, since they can never be applied.
"""
function expand_actions(problem::PDDL)
    local objects = planning_objects(problem);
    local expansions = Array{PlanningAction, 1}();
    local initial = Set{Expression}(problem.kb.clauses);
    local fluent_predicates = Set{String}(e.operator for action in problem.actions
                                        for e in vcat(action.effect_add_list, action.effect_delete_list));
    local static_fails(p::Expression, value::Bool) = (!(p.operator in fluent_predicates) && ((p in initial) != value));
    for action in problem.actions
        local schema = Expression(action.name, action.arguments);
        for permutation in planning_permutations(objects, length(action.arguments))
            local bindings = unify_mm(schema, Expression(action.name, permutation));
            if (bindings !== nothing)
                local ground(e::Expression) = substitute(bindings, e);
                local positive = map(ground, action.precondition_positive);
                local negated = map(ground, action.precondition_negated);
                if (!any(static_fails(p, true) for p in positive) && !any(static_fails(p, false) for p in negated))
                    push!(expansions, PlanningAction(ground(schema), (positive, negated),
                                                    (map(ground, action.effect_add_list), map(ground, action.effect_delete_list))));
                end
            end
        end
    end
    return expansions;
end

"""
    expand_fluents(problem)

Return the ground atoms of the predicates of the initial state, of the goals and of the
action effects, over the distinct objects of the initial state, of the goals and the
constants of the action schemas.
"""
function expand_fluents(problem::PDDL)
    local objects = planning_objects(problem);
    for clause in vcat(map(literal_atom, problem.goals),
                        [e for action in problem.actions
                        for e in vcat(action.precondition_positive, action.precondition_negated,
                                    action.effect_add_list, action.effect_delete_list)])
        for argument in clause.arguments
            if (!is_logic_variable(argument) && !(argument in objects))
                push!(objects, argument);
            end
        end
    end
    local predicates = Dict{String, Int64}();
    for clause in vcat(problem.kb.clauses, map(literal_atom, problem.goals),
                        [e for action in problem.actions for e in vcat(action.effect_add_list, action.effect_delete_list)])
        predicates[clause.operator] = length(clause.arguments);
    end
    return [Expression(name, permutation) for name in sort(collect(keys(predicates)))
            for permutation in planning_permutations(objects, predicates[name])];
end

ground_action_expression(action::PlanningAction) = Expression(action.name, action.arguments);

function is_applicable(action::PlanningAction, state::Set{Expression})
    return (all(p in state for p in action.precondition_positive) &&
            !any(p in state for p in action.precondition_negated));
end

function apply_action(action::PlanningAction, state::Set{Expression})
    return union(setdiff(state, action.effect_delete_list), action.effect_add_list);
end

function holds_literal(literal::Expression, state::Set{Expression})
    return (literal.operator == "~") ? !(literal.arguments[1] in state) : (literal in state);
end

"""
    ignore_delete_lists_heuristic(problem, node)

Return the number of steps of the relaxed problem without delete lists (and negated
preconditions) needed to reach the goals of the node from the initial state of a ForwardPlan
or BackwardPlan, i.e., the level where every positive goal literal appears in the relaxed
planning graph, or Inf when some goal is unreachable.
"""
function ignore_delete_lists_heuristic(problem::AbstractProblem, node::Node)
    local start::Set{Expression}, goals;
    if (problem isa ForwardPlan)
        start, goals = node.state, problem.goals;
    else
        start, goals = problem.goal, collect(node.state);
    end
    local targets = [g for g in goals if (g.operator != "~")];
    local reached = copy(start);
    local level::Int64 = 0;
    while (!all(t in reached for t in targets))
        local new_reached = copy(reached);
        for action in problem.expanded_actions
            if (all(p in reached for p in action.precondition_positive))
                union!(new_reached, action.effect_add_list);
            end
        end
        if (new_reached == reached)
            return Inf;
        end
        reached = new_reached;
        level = level + 1;
    end
    return Float64(level);
end

"""
    ForwardPlan(problem)

The forward (progression) state-space search problem of the planning problem (Section
10.2.1): a state is the set of the ground atoms that hold and an action is the expression of
an applicable ground action, so that a solution is the list of the ground actions to execute.
"""
struct ForwardPlan <: AbstractProblem
    initial::Set{Expression}
    goals::Array{Expression, 1}
    expanded_actions::Array{PlanningAction, 1}
    action_dict::Dict{Expression, PlanningAction}

    function ForwardPlan(problem::PDDL)
        local expanded_actions = expand_actions(problem);
        return new(Set{Expression}(problem.kb.clauses), problem.goals, expanded_actions,
                    Dict(ground_action_expression(a) => a for a in expanded_actions));
    end
end

function actions(problem::ForwardPlan, state::Set{Expression})
    return [ground_action_expression(a) for a in problem.expanded_actions if (is_applicable(a, state))];
end

function get_result(problem::ForwardPlan, state::Set{Expression}, action::Expression)
    return apply_action(problem.action_dict[action], state);
end

function goal_test(problem::ForwardPlan, state::Set{Expression})
    return all(holds_literal(g, state) for g in problem.goals);
end

function path_cost(problem::ForwardPlan, cost::Float64, state1::Set{Expression}, action::Expression, state2::Set{Expression})
    return cost + 1;
end

"""
    BackwardPlan(problem)

The backward (regression) relevant-states search problem of the planning problem (Section
10.2.2): a state is a set of literals to achieve, starting from the goals, and the search
ends at a set of literals that hold in the initial state; a solution is the list of the
ground actions in the order of regression, i.e., from the last one to execute.
"""
struct BackwardPlan <: AbstractProblem
    initial::Set{Expression}
    goal::Set{Expression}
    expanded_actions::Array{PlanningAction, 1}
    action_dict::Dict{Expression, PlanningAction}

    function BackwardPlan(problem::PDDL)
        local expanded_actions = expand_actions(problem);
        return new(Set{Expression}(problem.goals), Set{Expression}(problem.kb.clauses), expanded_actions,
                    Dict(ground_action_expression(a) => a for a in expanded_actions));
    end
end

function action_literals(action::PlanningAction)
    return (vcat(action.precondition_positive, map(e -> Expression("~", e), action.precondition_negated)),
            vcat(action.effect_add_list, map(e -> Expression("~", e), action.effect_delete_list)));
end

"""
    actions(problem::BackwardPlan, subgoal)

Return the relevant actions of the subgoal: those that achieve one of its literals, do not
undo any of them, and whose preconditions are consistent with the other subgoals.
"""
function actions(problem::BackwardPlan, subgoal::Set{Expression})
    local relevant = Expression[];
    for action in problem.expanded_actions
        local preconditions, effects = action_literals(action);
        if (any(e in subgoal for e in effects) &&
            !any(negate_literal(e) in subgoal for e in effects) &&
            !any((negate_literal(p) in subgoal && !(negate_literal(p) in effects)) for p in preconditions))
            push!(relevant, ground_action_expression(action));
        end
    end
    return relevant;
end

"""
    get_result(problem::BackwardPlan, subgoal, action)

Regress the subgoal through the action: g' = (g - effects(a)) + preconditions(a).
"""
function get_result(problem::BackwardPlan, subgoal::Set{Expression}, action::Expression)
    local preconditions, effects = action_literals(problem.action_dict[action]);
    return union(setdiff(subgoal, effects), preconditions);
end

function goal_test(problem::BackwardPlan, subgoal::Set{Expression})
    return all(holds_literal(g, problem.goal) for g in subgoal);
end

function path_cost(problem::BackwardPlan, cost::Float64, state1::Set{Expression}, action::Expression, state2::Set{Expression})
    return cost + 1;
end

function fluent_variable(fluent, stage::Int64)
    return string(fluent) * "_" * string(stage);
end

"""
    CSPlan(problem, solution_length; csp_solver=ac_search_solver, arc_heuristic=sat_up)

Planning as a constraint satisfaction problem (Section 10.4.3): for every horizon up to
solution_length, a variable per stage holds the action taken and a Boolean variable per
stage and ground fluent holds its value, under the constraints of the initial state, of the
goals, of the preconditions and effects of the actions and of the frame axioms. Return the
list of the actions of the first horizon whose n-ary CSP is solved, or nothing; the plan
lengths tried go from 0 to solution_length, as in SATPLAN (Fig. 7.22), so the empty plan is
returned when the goals hold in the initial state, even for solution_length 0.
"""
function CSPlan(problem::PDDL, solution_length::Int64; csp_solver::Function=ac_search_solver, arc_heuristic::Function=sat_up)
    local expanded_actions = expand_actions(problem);
    local fluents = expand_fluents(problem);
    local fluent_set = Set{Expression}(fluents);
    local initial = Set{Expression}(problem.kb.clauses);
    if (all(holds_literal(g, initial) for g in problem.goals))
        return Expression[];
    end
    for horizon in 0:(solution_length - 1)
        local act_vars = [fluent_variable("action", stage) for stage in 0:horizon];
        local domains = Dict{Any, Set}();
        for av in act_vars
            domains[av] = Set{Any}(map(ground_action_expression, expanded_actions));
        end
        for fluent in fluents
            for stage in 0:(horizon + 1)
                domains[fluent_variable(fluent, stage)] = Set{Any}([true, false]);
            end
        end
        local constraints = Constraint[];
        # initial state constraints
        for fluent in fluents
            push!(constraints, Constraint((fluent_variable(fluent, 0),), is_constraint(fluent in initial)));
        end
        # goal state constraints
        for goal in problem.goals
            push!(constraints, Constraint((fluent_variable(literal_atom(goal), horizon + 1),),
                                        is_constraint(goal.operator != "~")));
        end
        for action in expanded_actions
            local act = ground_action_expression(action);
            for stage in 0:horizon
                local av = fluent_variable("action", stage);
                # precondition constraints: the fluent has the value if the action is taken
                for (literals, value) in ((action.precondition_positive, true), (action.precondition_negated, false))
                    for p in literals
                        if (p in fluent_set)
                            push!(constraints, Constraint((fluent_variable(p, stage), av),
                                                        (x, a) -> ((a == act) ? (x == value) : true)));
                        elseif (value)
                            # a precondition on an atom that is never true
                            push!(constraints, Constraint((av,), a -> (a != act)));
                        end
                    end
                end
                # effect constraints: the fluent has the value at the next stage if the action is taken
                for (literals, value) in ((action.effect_add_list, true), (action.effect_delete_list, false))
                    for e in literals
                        push!(constraints, Constraint((fluent_variable(e, stage + 1), av),
                                                    (x, a) -> ((a == act) ? (x == value) : true)));
                    end
                end
            end
        end
        # frame constraints: a fluent keeps its value if the action taken does not change it
        for fluent in fluents
            local changers = Set{Expression}(ground_action_expression(a) for a in expanded_actions
                                            if (fluent in a.effect_add_list || fluent in a.effect_delete_list));
            for stage in 0:horizon
                push!(constraints, Constraint((fluent_variable(fluent, stage), fluent_variable("action", stage),
                                            fluent_variable(fluent, stage + 1)),
                                            (x1, a, x2) -> ((a in changers) ? true : (x1 == x2))));
            end
        end
        local solution = csp_solver(NaryCSP(domains, constraints), arc_heuristic=arc_heuristic);
        if (solution !== nothing)
            return [solution[av] for av in act_vars];
        end
    end
    return nothing;
end

"""
    SATPlan(problem, solution_length; sat_solver=cdcl_satisfiable)

Planning as Boolean satisfiability (Section 10.4.1): the transitions of the states reachable
from the initial state are given to sat_plan (Fig. 7.22), with every reachable state where
the goals hold as a goal state. Return the list of the actions of a plan of at most
solution_length steps, or nothing.
"""
function SATPlan(problem::PDDL, solution_length::Int64; sat_solver::Function=cdcl_satisfiable)
    local expanded_actions = expand_actions(problem);
    local initial = Set{Expression}(problem.kb.clauses);
    local transition = Dict();
    local frontier = [initial];
    while (length(frontier) != 0)
        local state = pop!(frontier);
        if (haskey(transition, state))
            continue;
        end
        transition[state] = Dict();
        for action in expanded_actions
            if (is_applicable(action, state))
                local next_state = apply_action(action, state);
                transition[state][ground_action_expression(action)] = next_state;
                if (!haskey(transition, next_state))
                    push!(frontier, next_state);
                end
            end
        end
    end
    return sat_plan(initial, transition, state -> all(holds_literal(g, state) for g in problem.goals),
                    solution_length, sat_solver=sat_solver);
end

#=

    More planning problems from aima-python, given as PDDLs whose goals are also stored as

    literals. The facts that no action changes (the "domain" of the action schemas in

    aima-python, e.g., Block(A)) are part of the initial state and of the preconditions.

=#

"""
    pddl_goals_test(goals::AbstractVector)

Return the goal test of a PDDL that holds when every goal literal holds in the knowledge base.
"""
function pddl_goals_test(goals::AbstractVector)
    return (kb::FirstOrderLogicKnowledgeBase -> all(holds_literal(g, Set{Expression}(kb.clauses)) for g in goals));
end

planning_schema(name::String, positive, negated, add, delete) =
    PlanningAction(expr(name), (Expression[map(expr, positive)...], Expression[map(expr, negated)...]),
                    (Expression[map(expr, add)...], Expression[map(expr, delete)...]));

"""
    simple_blocks_world_pddl()

Return the PDDL of a simplified Sussman anomaly, with the actions ToTable(x, y) and FromTable(y, x).
"""
function simple_blocks_world_pddl()
    local goals = map(expr, ["On(B, A)", "On(C, B)"]);
    return PDDL(map(expr, ["On(A, B)", "Clear(A)", "OnTable(B)", "OnTable(C)", "Clear(C)"]),
                [planning_schema("ToTable(x, y)", ["On(x, y)", "Clear(x)"], [], ["Clear(y)", "OnTable(x)"], ["On(x, y)"]),
                planning_schema("FromTable(y, x)", ["OnTable(y)", "Clear(y)", "Clear(x)"], [], ["On(y, x)"], ["OnTable(y)", "Clear(x)"])],
                pddl_goals_test(goals), goals=goals);
end

"""
    shopping_pddl()

Return the PDDL of the shopping problem (section 10.1): buy milk and bananas at the
supermarket (SM) and a drill at the hardware store (HW), starting from home.
"""
function shopping_pddl()
    local goals = map(expr, ["Have(Milk)", "Have(Banana)", "Have(Drill)"]);
    return PDDL(map(expr, ["At(Home)", "Sells(SM, Milk)", "Sells(SM, Banana)", "Sells(HW, Drill)",
                            "Place(Home)", "Place(SM)", "Place(HW)", "Store(SM)", "Store(HW)",
                            "Item(Milk)", "Item(Banana)", "Item(Drill)"]),
                [planning_schema("Buy(x, store)", ["At(store)", "Sells(store, x)", "Store(store)", "Item(x)"], [], ["Have(x)"], []),
                planning_schema("Go(x, y)", ["At(x)", "Place(x)", "Place(y)"], [], ["At(y)"], ["At(x)"])],
                pddl_goals_test(goals), goals=goals);
end

"""
    socks_and_shoes_pddl()

Return the PDDL of putting on socks and shoes (Fig. 10.13), whose partial-order plan leaves
the two feet unordered.
"""
function socks_and_shoes_pddl()
    local goals = map(expr, ["RightShoeOn", "LeftShoeOn"]);
    return PDDL(Expression[],
                [planning_schema("RightShoe", ["RightSockOn"], [], ["RightShoeOn"], []),
                planning_schema("RightSock", [], [], ["RightSockOn"], []),
                planning_schema("LeftShoe", ["LeftSockOn"], [], ["LeftShoeOn"], []),
                planning_schema("LeftSock", [], [], ["LeftSockOn"], [])],
                pddl_goals_test(goals), goals=goals);
end

"""
    logistics_pddl(goals::AbstractVector=["In(C2, D3)", "In(C3, D3)"])

Return the PDDL of the logistics problem: the robot R1, which holds the container C1, moves
between the places D1, D2 and D3 picking up and putting down containers to deliver them.
"""
function logistics_pddl(goals::AbstractVector=["In(C2, D3)", "In(C3, D3)"])
    local goal_literals = map(expr, goals);
    local domain = ["Robot(r)", "Place(d)", "Container(c)"];
    return PDDL(map(expr, ["In(C1, R1)", "In(C2, D1)", "In(C3, D2)", "In(R1, D1)", "Holding(R1)",
                            "Container(C1)", "Container(C2)", "Container(C3)",
                            "Place(D1)", "Place(D2)", "Place(D3)", "Robot(R1)"]),
                [planning_schema("PickUp(r, c, d)", vcat(["In(r, d)", "In(c, d)"], domain), ["Holding(r)"],
                                ["Holding(r)", "In(c, r)"], ["In(c, d)"]),
                planning_schema("PutDown(r, c, d)", vcat(["In(r, d)", "In(c, r)", "Holding(r)"], domain), [],
                                ["In(c, d)"], ["Holding(r)", "In(c, r)"]),
                planning_schema("Move(r, s, e)", ["In(r, s)", "Robot(r)", "Place(s)", "Place(e)"], [],
                                ["In(r, e)"], ["In(r, s)"])],
                pddl_goals_test(goal_literals), goals=goal_literals);
end

"""
    blocks_world_pddl(initial::AbstractVector, goals::AbstractVector, blocks::AbstractVector)

Return the PDDL of the blocks world (section 10.1.3) with the given blocks, initial state and goals.
"""
function blocks_world_pddl(initial::AbstractVector, goals::AbstractVector, blocks::AbstractVector)
    local goal_literals = map(expr, goals);
    return PDDL(vcat(map(expr, initial), [expr(string("Block(", b, ")")) for b in blocks]),
                [planning_schema("Move(b, x, y)", ["On(b, x)", "Clear(b)", "Clear(y)", "Block(b)", "Block(y)"], [],
                                ["On(b, y)", "Clear(x)"], ["On(b, x)", "Clear(y)"]),
                planning_schema("MoveToTable(b, x)", ["On(b, x)", "Clear(b)", "Block(b)", "Block(x)"], [],
                                ["On(b, Table)", "Clear(x)"], ["On(b, x)"])],
                pddl_goals_test(goal_literals), goals=goal_literals);
end

#=

    PartialOrderPlan is a partial-order plan (section 10.4.4) on the ground actions of a planning

    problem: the step 1 is Start, whose effects are the initial state (and, for the closed world,

    the negation of every other atom), the step 2 is Finish, whose preconditions are the goals,

    'orderings' holds the constraints (a, b) for "a before b", 'causal_links' the links

    (a, p, b) where the step a achieves the precondition p of the step b, and 'agenda' the open

    preconditions (p, b).

=#
mutable struct PartialOrderPlan
    steps::Vector{Union{Nothing, PlanningAction}}
    orderings::Set{Tuple{Int64, Int64}}
    causal_links::Vector{Tuple{Int64, Expression, Int64}}
    agenda::Vector{Tuple{Expression, Int64}}
end

Base.copy(p::PartialOrderPlan) = PartialOrderPlan(copy(p.steps), copy(p.orderings), copy(p.causal_links), copy(p.agenda));

function pop_achieves(step::Int64, action, literal::Expression, initial::Set{Expression})
    if (step == 1)
        return holds_literal(literal, initial);
    elseif (action === nothing)
        return false;
    end
    return is_negative_literal(literal) ? (literal_atom(literal) in action.effect_delete_list) : (literal in action.effect_add_list);
end

function pop_threatens(action, literal::Expression)
    return !(action === nothing) && (is_negative_literal(literal) ? (literal_atom(literal) in action.effect_add_list) :
                                                                    (literal in action.effect_delete_list));
end

function pop_reachable(orderings::Set{Tuple{Int64, Int64}}, source::Int64, target::Int64)
    local stack, seen = [source], Set{Int64}();
    while (!isempty(stack))
        local node = pop!(stack);
        node == target && return true;
        node in seen && continue;
        push!(seen, node);
        append!(stack, [b for (a, b) in orderings if (a == node)]);
    end
    return false;
end

# add the ordering a < b if it keeps the orderings acyclic, Start first and Finish last
function pop_order!(plan::PartialOrderPlan, a::Int64, b::Int64)
    if (a == b || a == 2 || b == 1 || pop_reachable(plan.orderings, b, a))
        return false;
    end
    push!(plan.orderings, (a, b));
    return true;
end

function pop_open_threat(plan::PartialOrderPlan)
    for (a0, p, a1) in plan.causal_links, (s, action) in enumerate(plan.steps)
        if (s != a0 && s != a1 && pop_threatens(action, p) &&
            !(pop_reachable(plan.orderings, s, a0) || pop_reachable(plan.orderings, a1, s)))
            return s, a0, a1;
        end
    end
    return nothing;
end

function pop_search!(plan::PartialOrderPlan, ground_actions::Vector{PlanningAction}, initial::Set{Expression},
                    budget::Vector{Int64}, limit::Int64)
    if (budget[1] <= 0)
        return nothing;
    end
    budget[1] = budget[1] - 1;
    # resolve a threat to a causal link by promotion or demotion
    local threat = pop_open_threat(plan);
    if (!(threat === nothing))
        local s, a0, a1 = threat;
        for (a, b) in ((s, a0), (a1, s))
            local child = copy(plan);
            if (pop_order!(child, a, b))
                local result = pop_search!(child, ground_actions, initial, budget, limit);
                (result === nothing) || return result;
            end
        end
        return nothing;
    end
    if (isempty(plan.agenda))
        return plan;
    end
    # the open precondition with the fewest achievers
    local best = nothing;
    for (p, step) in sort(plan.agenda, by=string)
        local achievers = vcat([(s, plan.steps[s]) for s in 1:length(plan.steps) if (s != step && pop_achieves(s, plan.steps[s], p, initial))],
                                [(0, a) for a in ground_actions if pop_achieves(0, a, p, initial)]);
        if (isempty(achievers))
            return nothing;
        end
        if (best === nothing || length(achievers) < length(best[3]))
            best = (p, step, achievers);
        end
    end
    local p, step, achievers = best;
    local introduced = length(plan.steps) - 2;
    for (s, action) in achievers
        if (s == 0 && introduced >= limit)
            continue;
        end
        local child = copy(plan);
        filter!(x -> x != (p, step), child.agenda);
        local s_new = s;
        if (s == 0)
            push!(child.steps, action);
            s_new = length(child.steps);
            append!(child.agenda, [(q, s_new) for q in vcat(action.precondition_positive,
                                                            [Expression("~", (n,)) for n in action.precondition_negated])]);
            pop_order!(child, 1, s_new);
            pop_order!(child, s_new, 2);
        end
        if (pop_reachable(child.orderings, s_new, step) || pop_order!(child, s_new, step))
            push!(child.causal_links, (s_new, p, step));
            local result = pop_search!(child, ground_actions, initial, budget, limit);
            (result === nothing) || return result;
        end
    end
    return nothing;
end

"""
    partial_order_planner(problem::PDDL; max_actions::Int64=12, max_expansions::Int64=20000)

Return a partial-order plan of the planning problem (section 10.4.4), found by a depth-first
search in the space of the plans on the ground actions, which repeatedly resolves a threat to a
causal link by promotion or demotion, or else satisfies the open precondition with the fewest
achievers by an action already in the plan or by a new one, with iterative deepening on the
number of the actions; return 'nothing' if there is no plan within the bounds.
"""
function partial_order_planner(problem::PDDL; max_actions::Int64=12, max_expansions::Int64=20000)
    local initial = Set{Expression}(problem.kb.clauses);
    local ground_actions = expand_actions(problem);
    for limit in 1:max_actions
        local plan = PartialOrderPlan(Union{Nothing, PlanningAction}[nothing, nothing], Set([(1, 2)]),
                                    Tuple{Int64, Expression, Int64}[], [(g, 2) for g in problem.goals]);
        local result = pop_search!(plan, ground_actions, initial, [max_expansions], limit);
        (result === nothing) || return result;
    end
    return nothing;
end

"""
    toposort(plan::PartialOrderPlan)

Return the levels of the steps of the plan in topological order: the steps of a level are not
ordered among them and follow all the steps of the previous levels.
"""
function toposort(plan::PartialOrderPlan)
    local remaining = Set(1:length(plan.steps));
    local levels = Vector{Vector{Int64}}();
    while (!isempty(remaining))
        local level = sort([s for s in remaining if !any((a, s) in plan.orderings for a in remaining)]);
        isempty(level) && error("toposort(): the orderings are cyclic!");
        push!(levels, level);
        setdiff!(remaining, level);
    end
    return levels;
end

"""
    linearize(plan::PartialOrderPlan)

Return the actions of a linearization of the partial-order plan, without Start and Finish.
"""
function linearize(plan::PartialOrderPlan)
    return [ground_action_expression(plan.steps[s]) for level in toposort(plan) for s in level if (s > 2)];
end

"""
    linearize(problem::PDDL, levels::AbstractVector)

Return a total order of the partially ordered plan 'levels' (an array of arrays of ground action
expressions, e.g., the levels of Graphplan), ordering the actions of each level so that each
action is applicable in turn from the initial state, or 'nothing' if a level has no such order.
"""
function linearize(problem::PDDL, levels::AbstractVector)
    local actions = Dict(ground_action_expression(a)=>a for a in expand_actions(problem));
    local state = Set{Expression}(problem.kb.clauses);
    local plan = Expression[];
    for level in levels
        local found = false;
        for order in planning_permutations(collect(level), length(level))
            local s = state;
            if (all((is_applicable(actions[a], s) && (s = apply_action(actions[a], s); true)) for a in order))
                append!(plan, order);
                state, found = s, true;
                break;
            end
        end
        found || return nothing;
    end
    return plan;
end
