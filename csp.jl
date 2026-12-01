
import Base: get, getindex, getkey,
            deepcopy, copy, haskey,
            in, display;

export ConstantFunctionDict, CSPDict, CSP, NQueensCSP, SudokuCSP, ZebraCSP,
    get, getkey, getindex, deepcopy, copy, haskey, in,
    assign, unassign, nconflicts, display, infer_assignment,
    MapColoringCSP, backtracking_search, parse_neighbors,
    AC3, first_unassigned_variable, minimum_remaining_values,
    num_legal_values, unordered_domain_values, least_constraining_values,
    no_inference, forward_checking, maintain_arc_consistency,
    min_conflicts, tree_csp_solver, topological_sort,
    support_pruning, solve_zebra,
    no_arc_heuristic, dom_j_up, AC3b, AC4,
    AbstractNaryCSP, NaryCSP, Constraint, holds, consistent,
    all_diff_constraint, is_word_constraint, meet_at_constraint, adjacent_constraint,
    sum_constraint, is_constraint, ne_constraint, no_heuristic, sat_up,
    ACSolver, GAC, new_to_do, any_holds, domain_splitting, partition_domain,
    ACSearchSolver, ac_solver, ac_search_solver,
    Crossword, crossword_cell, Kakuro, kakuro_cell, MapColoringSAT;

#Constraint Satisfaction Problems (CSP)

struct ConstantFunctionDict{V}
    value::V

    function ConstantFunctionDict{V}(val::V) where V
        return new(val);
    end
end

ConstantFunctionDict(val) = ConstantFunctionDict{typeof(val)}(val);

copy(cfd::ConstantFunctionDict) = ConstantFunctionDict{typeof(cfd.value)}(cfd.value);

deepcopy(cfd::ConstantFunctionDict) = ConstantFunctionDict{typeof(cfd.value)}(deepcopy(cfd.value));

mutable struct CSPDict
    dict::Union{Nothing, Dict, ConstantFunctionDict}

    function CSPDict(dictionary::Union{Nothing, Dict, ConstantFunctionDict})
        return new(dictionary);
    end
end

function getindex(dict::CSPDict, key)
    if (typeof(dict.dict) <: ConstantFunctionDict)
        return dict.dict.value;
    else
        return getindex(dict.dict, key);
    end
end

function getkey(dict::CSPDict, key, default)
    if (typeof(dict.dict) <: ConstantFunctionDict)
        return dict.dict.value;
    else
        return getkey(dict.dict, key, default);
    end
end
 
function get(dict::CSPDict, key, default)
    if (typeof(dict.dict) <: ConstantFunctionDict)
        return dict.dict.value;
    else
        return get(dict.dict, key, default);
    end
end

function haskey(dict::CSPDict, key)
    if (typeof(dict.dict) <: ConstantFunctionDict)
        return true;
    else
        return haskey(dict.dict, key);
    end
end

function in(pair::Pair, dict::CSPDict)
    if (typeof(dict.dict) <: ConstantFunctionDict)
        if (getindex(pair, 2) == dict.dict.value)
            return true;
        else
            return false;
        end
    else
        #Call in() function from dict.jl(0.5)/associative.jl(0.6~nightly).
        return in(pair, dict.dict);
    end
end

abstract type AbstractCSP <: AbstractProblem end;

#=

    CSP is a Constraint Satisfaction Problem implementation of AbstractProblem and AbstractCSP.

    This problem contains an unused initial state field to accommodate the requirements 

    of some search algorithms.

=#
mutable struct CSP <: AbstractCSP
	vars::AbstractVector
	domains::CSPDict
	neighbors::CSPDict
	constraints::Function
	initial::Tuple
	current_domains::Union{Nothing, Dict}
	nassigns::Int64

    function CSP(vars::AbstractVector, domains::CSPDict, neighbors::CSPDict, constraints::Function;
                initial::Tuple=(), current_domains::Union{Nothing, Dict}=nothing, nassigns::Int64=0)
        return new(vars, domains, neighbors, constraints, initial, current_domains, nassigns)
    end
end

"""
    assign(problem, key, val, assignment)

Overwrite (if an value exists already) assignment[key] with 'val'.
"""
function assign(problem::T, key, val, assignment::Dict) where {T <: AbstractCSP}
    assignment[key] = val;
    problem.nassigns = problem.nassigns + 1;
    nothing;
end

"""
    unassign(problem, key, val, assignment)

Delete the existing (key, val) pair from 'assignment'.
"""
function unassign(problem::T, key, assignment::Dict) where {T <: AbstractCSP}
    if (haskey(assignment, key))
        delete!(assignment, key);
    end
    nothing;
end

function nconflicts(problem::T, key, val, assignment::Dict) where {T <: AbstractCSP}
    return count(
                (function(second_key)
                    return (haskey(assignment, second_key) &&
                        !(problem.constraints(key, val, second_key, assignment[second_key])));
                end),
                problem.neighbors[key]);
end

function display(problem::T, assignment::Dict) where {T <: AbstractCSP}
    println("CSP: ", problem, " with assignment: ", assignment);
    nothing;
end

function actions(problem::T, state::Tuple) where {T <: AbstractCSP}
    if (length(state) == length(problem.vars))
        return [];
    else
        let
            local assignment = Dict(state);
            local var = problem.vars[findfirst((function(e)
                                        return !haskey(assignment, e);
                                    end), problem.vars)];
            return collect((var, val) for val in problem.domains[var]
                            if nconflicts(problem, var, val, assignment) == 0);
        end
    end
end

function get_result(problem::T, state::Tuple, action::Tuple) where {T <: AbstractCSP}
    return (state..., action);
end

function goal_test(problem::T, state::Tuple) where {T <: AbstractCSP}
    let
        local assignment = Dict(state);
        return (length(assignment) == length(problem.vars) &&
                all((function(key)
                            return nconflicts(problem, key, assignment[key], assignment) == 0;
                        end)
                        ,
                        problem.vars));
    end
end

function goal_test(problem::T, state::Dict) where {T <: AbstractCSP}
    let
        local assignment = deepcopy(state);
        return (length(assignment) == length(problem.vars) &&
                all((function(key)
                            return nconflicts(problem, key, assignment[key], assignment) == 0;
                        end),
                        problem.vars));
    end
end

function path_cost(problem::T, cost::Float64, state1::Tuple, action::Tuple, state2::Tuple) where {T <: AbstractCSP}
    return cost + 1;
end

function support_pruning(problem::T) where {T <: AbstractCSP}
    if (problem.current_domains === nothing)
        problem.current_domains = Dict(collect(Pair(key, collect(problem.domains[key])) for key in problem.vars));
    end
    nothing;
end

function suppose(problem::T, key, val) where {T <: AbstractCSP}
    support_pruning(problem);
    # a vector of Any, since the values of the other variables pruned later may have other types
    local removals::AbstractVector = Any[Pair(key, a) for a in problem.current_domains[key] if (a != val)];
    problem.current_domains[key] = [val];
    return removals;
end

function prune(problem::T, key, value, removals) where {T <: AbstractCSP}
    local not_removed::Bool = true;
    for (i, element) in enumerate(problem.current_domains[key])
        if (element == value)
            deleteat!(problem.current_domains[key], i);
            not_removed = false;
            break;
        end
    end
    if (not_removed)
        error("Could not find ", value, " in ", problem.current_domains[key], " for key '", key, "' to be removed!");
    end
    if (!(typeof(removals) <: Nothing))
        push!(removals, Pair(key, value));
    end
    nothing;
end

function choices(problem::T, key) where {T <: AbstractCSP}
    if (!(problem.current_domains === nothing))
        return problem.current_domains[key];
    else
        return problem.domains[key];
    end
end

function infer_assignment(problem::T) where {T <: AbstractCSP}
    support_pruning(problem);
    return Dict(collect(Pair(key, problem.current_domains[key][1])
                        for key in problem.vars
                            if (1 == length(problem.current_domains[key]))));
end

function restore(problem::T, removals::AbstractVector) where {T <: AbstractCSP}
    for (key, val) in removals
        push!(problem.current_domains[key], val);
    end
    nothing;
end

function conflicted_variables(problem::T, current_assignment::Dict) where {T <: AbstractCSP}
    return collect(var for var in problem.vars
                    if (nconflicts(problem, var, current_assignment[var], current_assignment) > 0));
end

"""
    AC3(problem)

Solve the given problem by applying the arc-consitency algorithm AC-3 (Fig 6.3) to the
given contraint satisfaction problem. Return a boolean indicating whether every arc in
the problem is arc-consistent.
"""
function AC3(problem::T; queue::Union{Nothing, AbstractVector}=nothing, removals::Union{Nothing, AbstractVector}=nothing) where {T <: AbstractCSP}
    if (typeof(queue) <: Nothing)
        queue = collect((X_i, X_k) for X_i in problem.vars for X_k in problem.neighbors[X_i]);
    end
    support_pruning(problem);
    while (length(queue) != 0)
        local X = popfirst!(queue);    #Remove the first item from queue
        local X_i = getindex(X, 1);
        local X_j = getindex(X, 2);
        if (revise(problem, X_i, X_j, removals))
            if (length(problem.current_domains[X_i]) == 0)
                return false;
            end
            for X_k in problem.neighbors[X_i]
                if (X_k != X_i)
                    push!(queue, (X_k, X_i));
                end
            end
        end
    end
    return true;
end

function revise(problem::T, X_i, X_j, removals::Union{Nothing, AbstractVector}) where {T <: AbstractCSP}
    local revised::Bool = false;
    for x in deepcopy(problem.current_domains[X_i])
        if (all((function(y)
                    return !problem.constraints(X_i, x, X_j, y);
                end),
                problem.current_domains[X_j]))
            prune(problem, X_i, x, removals);
            revised = true;
        end
    end
    return revised;
end

function first_unassigned_variable(problem::T, assignment::Dict) where {T <: AbstractCSP}
    return getindex(problem.vars, findfirst((function(var)
                        return !haskey(assignment, var);
                    end),
                    problem.vars));
end

function minimum_remaining_values(problem::T, assignment::Dict) where {T <: AbstractCSP}
    return argmin_random_tie(collect(v for v in problem.vars if !haskey(assignment, v)),
                            (function(var)
                                return num_legal_values(problem, var, assignment);
                            end));
end

function num_legal_values(problem::T, var, assignment::Dict) where {T <: AbstractCSP}
    if (!(problem.current_domains === nothing))
        return length(problem.current_domains[var]);
    else
        return count((function(val)
                        return (nconflicts(problem, var, val, assignment) == 0);
                    end),
                    problem.domains[var]);
    end
end

function unordered_domain_values(problem::T, var, assignment::Dict) where {T <: AbstractCSP}
    return choices(problem, var);
end

function least_constraining_values(problem::T, var, assignment::Dict) where {T <: AbstractCSP}
    return sort(collect(choices(problem, var)),
                by=(function(val)
                        return nconflicts(problem, var, val, assignment);
                    end));
end

function no_inference(problem::T, var, value, assignment::Dict, removals::Union{Nothing, AbstractVector}) where {T <: AbstractCSP}
    return true;
end

function forward_checking(problem::T, var, value, assignment::Dict, removals::Union{Nothing, AbstractVector}) where {T <: AbstractCSP}
    for B in problem.neighbors[var]
        if (!haskey(assignment, B))
            for b in copy(problem.current_domains[B])
                if (!problem.constraints(var, value, B, b))
                    prune(problem, B, b, removals);
                end
            end
            if (length(problem.current_domains[B]) == 0)
                return false;
            end
        end
    end
    return true;
end

function maintain_arc_consistency(problem::T, var, value, assignment::Dict, removals::Union{Nothing, AbstractVector}) where {T <: AbstractCSP}
    return AC3(problem, queue=collect((X, var) for X in problem.neighbors[var]), removals=removals);
end

function backtrack(problem::T, assignment::Dict;
                    select_unassigned_variable::Function=first_unassigned_variable,
                    order_domain_values::Function=unordered_domain_values,
                    inference::Function=no_inference) where {T <: AbstractCSP}
    if (length(assignment) == length(problem.vars))
        return assignment;
    end
    local var = select_unassigned_variable(problem, assignment);
    for value in order_domain_values(problem, var, assignment)
        if (nconflicts(problem, var, value, assignment) == 0)
            assign(problem, var, value, assignment);
            removals = suppose(problem, var, value);
            if (inference(problem, var, value, assignment, removals))
                result = backtrack(problem, assignment,
                                    select_unassigned_variable=select_unassigned_variable,
                                    order_domain_values=order_domain_values,
                                    inference=inference);
                if (!(typeof(result) <: Nothing))
                    return result;
                end
            end
            restore(problem, removals);
        end
    end
    unassign(problem, var, assignment);
    return nothing;
end

"""
    backtracking_search(problem)

Search the given problem by using the backtracking search algorithm (Fig 6.5) and return the solution
if any are found.
"""
function backtracking_search(problem::T;
                            select_unassigned_variable::Function=first_unassigned_variable,
                            order_domain_values::Function=unordered_domain_values,
                            inference::Function=no_inference) where {T <: AbstractCSP}
    local result = backtrack(problem, Dict(),
                            select_unassigned_variable=select_unassigned_variable,
                                    order_domain_values=order_domain_values,
                                    inference=inference);
    if (!(typeof(result) <: Nothing || goal_test(problem, result)))
        error("BacktrackingSearchError: Unexpected result!")
    end
    return result;
end

function parse_neighbors(neighbors::String; vars::AbstractVector=[])
    local new_dict = Dict();
    for var in vars
        new_dict[var] = [];
    end
    local specs::AbstractVector = collect(map(String, split(spec, [':'])) for spec in split(neighbors, [';']));
    for (A, A_n) in specs
        A = String(strip(A));
        if (!haskey(new_dict, A))
            new_dict[A] = [];
        end
        for B in map(String, split(A_n))
            push!(new_dict[A], B);
            if (!haskey(new_dict, B))
                new_dict[B] = [];
            end
            push!(new_dict[B], A);
        end
    end
    return new_dict;
end

function different_values_constraint(A::T1, a::T2, B::T1, b::T2) where {T1, T2}
    return (a != b);
end

"""
    min_conflicts_value(problem, var, current_assignment; rng=RandomDeviceInstance)

Return a value of 'var' with the fewest conflicts in the current assignment, ties broken at
random by 'rng'.
"""
function min_conflicts_value(problem::T, var, current_assignment::Dict; rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractCSP}
    local values = collect(problem.domains[var]);
    local conflicts = [nconflicts(problem, var, val, current_assignment) for val in values];
    return rand(rng, values[conflicts .== minimum(conflicts)]);
end

"""
    min_conflicts(problem; max_steps=100000, rng=RandomDeviceInstance)

Search the given problem by using the min-conflicts algorithm (Fig. 6.8) and return the solution
if any are found, with the random choices made by 'rng'.
"""
function min_conflicts(problem::T; max_steps::Int64=100000, rng::AbstractRNG=RandomDeviceInstance) where {T <: AbstractCSP}
    if (any(isempty(problem.domains[var]) for var in problem.vars))
        return nothing;     # a variable with an empty domain admits no complete assignment
    end
    local current::Dict = Dict();
    for var in problem.vars
        val = min_conflicts_value(problem, var, current, rng=rng);
        assign(problem, var, val, current);
    end
    for i in 1:max_steps
        local conflicted::AbstractVector = conflicted_variables(problem, current);
        if (length(conflicted) == 0)
            return current;
        end
        local var = rand(rng, conflicted);
        local val = min_conflicts_value(problem, var, current, rng=rng);
        assign(problem, var, val, current);
    end
    return nothing;
end

"""
    tree_csp_solver(problem)

Attempt to solve the given problem using the Tree CSP Solver algorithm (Fig. 6.11) and return
the solution if any are found.
"""
function tree_csp_solver(problem::T) where {T <: AbstractCSP}
    local assignment = Dict();
    local root = problem.vars[1];
    X::AbstractVector, parent_dict::Dict = topological_sort(problem, root);
    support_pruning(problem);
    for X_j in reverse(X[2:end])
        if (!make_arc_consistent(problem, parent_dict[X_j], X_j))
            return nothing;
        end
    end
    if (length(problem.current_domains[root]) == 0)
        return nothing;
    end
    assignment[root] = problem.current_domains[root][1];
    for X_i in X[2:end]
        # a value of X_i consistent with the value of its parent, which arc consistency guarantees
        local i = findfirst(val -> problem.constraints(parent_dict[X_i], assignment[parent_dict[X_i]], X_i, val),
                            problem.current_domains[X_i]);
        if (i === nothing)
            return nothing;
        end
        assignment[X_i] = problem.current_domains[X_i][i];
    end
    return assignment;
end

"""
    topological_sort(problem, root)

Return a topological sorted AbstractVector and a dictionary of vertices and their parents as keys and values.
The topological depth first search sort first visits the 'root' vertex, traversing the graph by recursively
calling topological_sort_postorder_dfs on vertices returned by problem.neighbors[vertex].

The dictionary returned does not have keys (vertices) that do not have a parent vertex.
"""
function topological_sort(problem::T, root::String) where {T <: AbstractCSP}
    local sorted_nodes = [];
    local parents = Dict();
    local visited = Dict();
    for v in problem.vars
        visited[v] = false;
    end
    local neighbors = problem.neighbors;
    topological_sort_postorder_dfs(root, visited, neighbors, parents, sorted_nodes, nothing);
    return sorted_nodes, parents;
end

function topological_sort_postorder_dfs(vertex::String,
                                        visited::Dict,
                                        neighbors::CSPDict,
                                        parents::Dict,
                                        sorted_vertices::AbstractVector,
                                        parent::Union{Nothing, String})
    visited[vertex] = true;
    for w in neighbors[vertex]
        if (!visited[w])
            topological_sort_postorder_dfs(w, visited, neighbors, parents, sorted_vertices, vertex);
        end
    end
    insert!(sorted_vertices, 1, vertex);
    if (!(typeof(parent) <: Nothing))
        parents[vertex] = parent;
    end
    nothing;
end

"""
    make_arc_consistent(problem, X_i, X_j)

Make the arc from the parent X_i to its child X_j consistent, by removing from the current domain
of X_i the values with no consistent value of X_j, and return whether the domain of X_i is
still not empty.
"""
function make_arc_consistent(problem::T, X_i, X_j) where {T <: AbstractCSP}
    for val_i in copy(problem.current_domains[X_i])
        if (!any(problem.constraints(X_i, val_i, X_j, val_j) for val_j in problem.current_domains[X_j]))
            prune(problem, X_i, val_i, nothing);
        end
    end
    return length(problem.current_domains[X_i]) != 0;
end

function MapColoringCSP(colors::AbstractVector, neighbors::String)
    local parsed_neighbors = parse_neighbors(neighbors);
    return CSP(collect(keys(parsed_neighbors)), CSPDict(ConstantFunctionDict(colors)), CSPDict(parsed_neighbors), different_values_constraint);
end

function MapColoringCSP(colors::AbstractVector, neighbors::Dict)
    return CSP(collect(keys(neighbors)), CSPDict(ConstantFunctionDict(colors)), CSPDict(neighbors), different_values_constraint);
end

australia_csp = MapColoringCSP(["R", "G", "B"], "SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ");

usa_csp = MapColoringCSP(["R", "G", "B", "Y"],
                        "WA: OR ID; OR: ID NV CA; CA: NV AZ; NV: ID UT AZ; ID: MT WY UT;
                        UT: WY CO AZ; MT: ND SD WY; WY: SD NE CO; CO: NE KA OK NM; NM: OK TX;
                        ND: MN SD; SD: MN IA NE; NE: IA MO KA; KA: MO OK; OK: MO AR TX;
                        TX: AR LA; MN: WI IA; IA: WI IL MO; MO: IL KY TN AR; AR: MS TN LA;
                        LA: MS; WI: MI IL; IL: IN KY; IN: OH KY; MS: TN AL; AL: TN GA FL;
                        MI: OH IN; OH: PA WV KY; KY: WV VA TN; TN: VA NC GA; GA: NC SC FL;
                        PA: NY NJ DE MD WV; WV: MD VA; VA: MD DC NC; NC: SC; NY: VT MA CT NJ;
                        NJ: DE; DE: MD; MD: DC; VT: NH MA; MA: NH RI CT; CT: RI; ME: NH;
                        HI: ; AK: ");

france_csp = MapColoringCSP(["R", "G", "B", "Y"],
                            "AL: LO FC; AQ: MP LI PC; AU: LI CE BO RA LR MP; BO: CE IF CA FC RA
                            AU; BR: NB PL; CA: IF PI LO FC BO; CE: PL NB NH IF BO AU LI PC; FC: BO
                            CA LO AL RA; IF: NH PI CA BO CE; LI: PC CE AU MP AQ; LO: CA AL FC; LR:
                            MP AU RA PA; MP: AQ LI AU LR; NB: NH CE PL BR; NH: PI IF CE NB; NO:
                            PI; PA: LR RA; PC: PL CE LI AQ; PI: NH NO CA IF; PL: BR NB CE PC; RA:
                            AU BO FC PA LR");

function queen_constraint(A, a, B, b)
    return ((A == B) || ((a != b) && (A + a != B + b) && (A - a != B - b)));
end

#=

    NQueensCSP is a N-Queens Constraint Satisfaction Problem implementation of AbstractProblem and AbstractCSP.

=#
mutable struct NQueensCSP <: AbstractCSP
    vars::AbstractVector
    domains::CSPDict
    neighbors::CSPDict
    constraints::Function
    initial::Tuple
    current_domains::Union{Nothing, Dict}
    nassigns::Int64
    rows::AbstractVector
    backslash_diagonals::AbstractVector
    slash_diagonals::AbstractVector

    function NQueensCSP(n::Int64; initial::Tuple=(), current_domains::Union{Nothing, Dict}=nothing, nassigns::Int64=0)
        return new(collect(1:n),
                    CSPDict(ConstantFunctionDict(collect(1:n))),
                    CSPDict(ConstantFunctionDict(collect(1:n))),
                    queen_constraint,
                    initial,
                    current_domains,
                    nassigns,
                    fill(0, n),
                    fill(0, ((2 * n) - 1)),
                    fill(0, ((2 * n) - 1)),);
    end
end

function nconflicts(problem::NQueensCSP, key::Int64, val::Int64, assignment::Dict)
    local num_of_vars::Int64 = length(problem.vars);
    local c::Int64 = problem.rows[val] +
                    problem.backslash_diagonals[key + val - 1] +
                    problem.slash_diagonals[key - val + num_of_vars];
    if (get(assignment, key, nothing) == val)
        c = c - 3;
    end
    return c;
end

function assign(problem::NQueensCSP, key::Int64, val::Int64, assignment::Dict)
    local old_val = get(assignment, key, nothing);
    if (old_val != val)
        if (!(typeof(old_val) <: Nothing))
            record_conflict(problem, assignment, key, old_val, -1);
        end
        record_conflict(problem, assignment, key, val, 1);

        assignment[key] = val;
        problem.nassigns = problem.nassigns + 1;
    end
    nothing;
end

function unassign(problem::NQueensCSP, key::Int64, assignment::Dict)
    if (haskey(assignment, key))
        record_conflict(problem, assignment, key, assignment[key], -1);
        delete!(assignment, key);
    end
    nothing;
end

function record_conflict(problem::NQueensCSP, assignment::Dict, key::Int64, val::Int64, delta::Int64)
    local num_of_vars::Int64 = length(problem.vars);
    problem.rows[val] = problem.rows[val] + delta;
    problem.backslash_diagonals[key + val - 1] = problem.backslash_diagonals[key + val - 1] + delta;
    problem.slash_diagonals[key - val + num_of_vars] = problem.slash_diagonals[key - val + num_of_vars] + delta;
end

function display(problem::NQueensCSP, assignment::Dict)
    local num_of_vars::Int64 = length(problem.vars);
    for val in 1:num_of_vars
        for key in 1:num_of_vars
            local piece::String;
            if (get(assignment, key, "") == val)
                piece = "Q";
            elseif ((key + val - 1) % 2 == 0)
                piece = ".";
            else
                piece = "-";
            end
            print(piece);
        end
        print("    ");
        for key in 1:num_of_vars
            local piece::String;
            if (get(assignment, key, "") == val)
                piece = "*";
            else
                piece = " ";
            end
            print(nconflicts(problem, key, val, assignment), piece);
        end
        println();
    end
    nothing;
end

easy_sudoku_grid = "..3.2.6..9..3.5..1..18.64....81.29..7.......8..67.82....26.95..8..2.3..9..5.1.3..";

harder_sudoku_grid = "4173698.5.3..........7......2.....6.....8.4......1.......6.3.7.5..2.....1.4......";

struct SudokuInitialState
    index_grid::AbstractVector
    boxes::AbstractVector
    rows::AbstractVector
    cols::AbstractVector

    function SudokuInitialState()
        local index_iter = Base.Iterators.countfrom();
        local index_position::AbstractVector = [0];
        local index_grid = collect(collect(collect(collect((function(it, ip)
                                                                ip[1]=iterate(it, ip[1])[2];
                                                                return ip[1];
                                                            end)(index_iter, index_position) for x in 1:3)
                                                    for y in 1:3)
                                            for box_x in 1:3)
                                    for box_y in 1:3);
        local boxes = reduce(vcat, collect(collect(reduce(vcat, row) for row in box_row) for box_row in index_grid));
        local rows = reduce(vcat, collect(collect(reduce(vcat, collect(uneval))
                                                for uneval in zip(box_row...,))
                                        for box_row in index_grid));
        local cols = collect(collect(eval_tuple) for eval_tuple in zip(rows...,));
        return new(index_grid, boxes, rows, cols);
    end
end

sudoku_indices = SudokuInitialState();

#=

    SudokuCSP is a Sudoku Constraint Satisfaction Problem implementation of AbstractProblem and AbstractCSP.

=#
mutable struct SudokuCSP <: AbstractCSP
    vars::AbstractVector
    domains::CSPDict
    neighbors::CSPDict
    constraints::Function
    initial::Tuple
    current_domains::Union{Nothing, Dict}
    nassigns::Int64

    function SudokuCSP(grid::String; initial::Tuple=(), current_domains::Union{Nothing, Dict}=nothing, nassigns::Int64=0)
        local neighbors = Dict{Int64, Any}(collect(Pair(cell, Set()) for cell in reduce(vcat, sudoku_indices.rows)));
        for unit in map(Set, vcat(sudoku_indices.boxes, sudoku_indices.rows, sudoku_indices.cols))
            for cell in unit
                neighbors[cell] = union(neighbors[cell], setdiff(unit, Set(cell)));
            end
        end

        local squares = map(String, collect(m.match for m in eachmatch(r"\d|\.", grid)));
        if (length(squares) != length(reduce(vcat, sudoku_indices.rows)))
            error("SudokuCSPError: Invalid Sudoku grid!")
        end
        local domains = Dict(collect(Pair(key,
                                        if_((number_str in ["1", "2", "3", "4", "5", "6", "7", "8", "9"]),
                                            [Int64(Vector{UInt8}(number_str)[1]) - 48],
                                            [1, 2, 3, 4, 5, 6, 7, 8, 9]))
                                    for (key, number_str) in zip(reduce(vcat, sudoku_indices.rows), squares)));
        #Sort the keys of 'domains' when creating the 'vars' field of the new SudokuCSP problem.
        #Otherwise, backtracking search on SudokuCSP will run indefinitely.
        return new(sort(collect(keys(domains))), CSPDict(domains), CSPDict(neighbors), different_values_constraint,
                    initial, current_domains, nassigns);
    end
end

function display(problem::SudokuCSP, assignment::Dict)
    return join(collect(
                join(reduce(
                            (function(lines1, lines2)
                                return map(
                                            (function(array_str)
                                                return join(array_str, " | ");
                                            end),
                                            zip(lines1, lines2));
                            end),
                            map((function(box)
                                    return collect(join(map(
                                                            (function(cell)
                                                                return string(get(assignment, cell, "."))
                                                            end),
                                                            row), " ")
                                                    for row in box);
                                end),
                                box_row)), "\n") 
                    for box_row in sudoku_indices.index_grid),
            "\n------+-------+------\n");
end

struct ZebraInitialState
    colors::Array{String, 1}
    pets::Array{String, 1}
    drinks::Array{String, 1}
    countries::Array{String, 1}
    smokes::Array{String, 1}

    function ZebraInitialState()
        local colors = map(String, split("Red Yellow Blue Green Ivory"));
        local pets = map(String, split("Dog Fox Snails Horse Zebra"));
        local drinks = map(String, split("OJ Tea Coffee Milk Water"));
        local countries = map(String, split("Englishman Spaniard Norwegian Ukranian Japanese"));
        local smokes = map(String, split("Kools Chesterfields Winston LuckyStrike Parliaments"));
        return new(colors, pets, drinks, countries, smokes);
    end
end

zebra_constants = ZebraInitialState();

function zebra_constraint(A::String, a, B::String, b; recursed::Bool=false)
    local same::Bool = (a == b);
    local next_to::Bool = (abs(a - b) == 1);
    if (A == "Englishman" && B == "Red")
        return same;
    elseif (A == "Spaniard" && B == "Dog")
        return same;
    elseif (A == "Chesterfields" && B == "Fox")
        return next_to;
    elseif (A == "Norwegian" && B == "Blue")
        return next_to;
    elseif (A == "Kools" && B == "Yellow")
        return same;
    elseif (A == "Winston" && B == "Snails")
        return same;
    elseif (A == "LuckyStrike" && B == "OJ")
        return same;
    elseif (A == "Ukranian" && B == "Tea")
        return same;
    elseif (A == "Japanese" && B == "Parliaments")
        return same;
    elseif (A == "Kools" && B == "Horse")
        return next_to;
    elseif (A == "Coffee" && B == "Green")
        return same;
    elseif (A == "Green" && B == "Ivory")
        return ((a - 1) == b);
    elseif (!recursed)
        return zebra_constraint(B, b, A, a, recursed=true);
    elseif ((A in zebra_constants.colors && B in zebra_constants.colors) ||
            (A in zebra_constants.pets && B in zebra_constants.pets) ||
            (A in zebra_constants.drinks && B in zebra_constants.drinks) ||
            (A in zebra_constants.countries && B in zebra_constants.countries) ||
            (A in zebra_constants.smokes && B in zebra_constants.smokes))
        return !same;
    else
        error("ZebraConstraintError: This constraint could not be evaluated on the given arguments!");
    end
end

#=

    ZebraCSP is a Zebra Constraint Satisfaction Problem implementation of AbstractProblem and AbstractCSP.

=#
mutable struct ZebraCSP <: AbstractCSP
    vars::AbstractVector
    domains::CSPDict
    neighbors::CSPDict
    constraints::Function
    initial::Tuple
    current_domains::Union{Nothing, Dict}
    nassigns::Int64

    function ZebraCSP(;initial::Tuple=(), current_domains::Union{Nothing, Dict}=nothing, nassigns::Int64=0)
        local vars = vcat(zebra_constants.colors,
                        zebra_constants.pets,
                        zebra_constants.drinks,
                        zebra_constants.countries,
                        zebra_constants.smokes);
        local domains = Dict();
        for var in vars
            domains[var] = collect(1:5);
        end
        domains["Norwegian"] = [1];
        domains["Milk"] = [3];
        neighbors = parse_neighbors("Englishman: Red;
                Spaniard: Dog; Kools: Yellow; Chesterfields: Fox;
                Norwegian: Blue; Winston: Snails; LuckyStrike: OJ;
                Ukranian: Tea; Japanese: Parliaments; Kools: Horse;
                Coffee: Green; Green: Ivory", vars=vars);
        for category in [zebra_constants.colors,
                        zebra_constants.pets,
                        zebra_constants.drinks,
                        zebra_constants.countries,
                        zebra_constants.smokes]
            for A in category
                for B in category
                    if (A != B)
                        if (!(B in neighbors[A]))
                            push!(neighbors[A], B);
                        end
                        if (!(A in neighbors[B]))
                            push!(neighbors[B], A);
                        end
                    end
                end
            end
        end
        return new(vars, CSPDict(domains), CSPDict(neighbors), zebra_constraint, initial, current_domains, nassigns);
    end
end

function solve_zebra(problem::ZebraCSP, algorithm::Function; kwargs...)
    local answer = algorithm(problem; kwargs...);
    for house in collect(1:5)
        print("House ", house);
        for (key, val) in collect(answer)
            if (val == house)
                print(" ", key);
            end
        end
        println();
    end
    return answer["Zebra"], answer["Water"], problem.nassigns, answer;
end


#=

    Arc consistency variants of AC-3. An arc heuristic selects the next arc (X_i, X_j) to

    revise from the queue, which is kept as a set of arcs.

=#

"""
    no_arc_heuristic(problem, queue)

Return any arc of the queue (no ordering heuristic for the arc consistency algorithms).
"""
function no_arc_heuristic(problem::T, queue::AbstractSet) where {T <: AbstractCSP}
    return first(queue);
end

"""
    dom_j_up(problem, queue)

Return the arc (X_i, X_j) of the queue whose second variable X_j has the smallest current
domain (the dom_j up heuristic of van Dongen, "AC-3_d an Efficient Arc-Consistency Algorithm
with a Low Space-Complexity", CP 2002).
"""
function dom_j_up(problem::T, queue::AbstractSet) where {T <: AbstractCSP}
    local best = nothing;
    local best_size::Int64 = typemax(Int64);
    for arc in queue
        local size::Int64 = length(problem.current_domains[arc[2]]);
        if (size < best_size)
            best = arc;
            best_size = size;
        end
    end
    return best;
end

function arc_queue(problem::T, queue::Union{Nothing, AbstractVector, AbstractSet}) where {T <: AbstractCSP}
    if (queue === nothing)
        return Set{Any}((X_i, X_k) for X_i in problem.vars for X_k in problem.neighbors[X_i]);
    end
    return Set{Any}(queue);
end

function pop_arc!(problem::T, queue::AbstractSet, arc_heuristic::Function) where {T <: AbstractCSP}
    local arc = arc_heuristic(problem, queue);
    delete!(queue, arc);
    return arc;
end

"""
    AC3b(problem; queue=nothing, removals=nothing, arc_heuristic=dom_j_up)

Enforce arc consistency with AC-3b, the version of AC-3 that uses double-support checks to
share the work between an arc (X_i, X_j) and its reverse (X_j, X_i) (van Dongen, "Saving
Support-Checks Does Not Always Save Time", Artificial Intelligence Review 21, 2004). Return
a tuple (is_consistent, checks): false if a domain is wiped out, true if the CSP is made
arc-consistent, where checks counts the consistency checks performed.
"""
function AC3b(problem::T; queue::Union{Nothing, AbstractVector, AbstractSet}=nothing,
            removals::Union{Nothing, AbstractVector}=nothing, arc_heuristic::Function=dom_j_up) where {T <: AbstractCSP}
    queue = arc_queue(problem, queue);
    support_pruning(problem);
    local checks::Int64 = 0;
    while (length(queue) != 0)
        local X_i, X_j = pop_arc!(problem, queue, arc_heuristic);
        # S_i_p values are all known to be supported by X_j,
        # S_j_p values are all known to be supported by X_i,
        # S_j_u values are unknown, as yet, to be supported by X_i
        local S_i_p, S_j_p, S_j_u;
        S_i_p, S_j_p, S_j_u, checks = partition(problem, X_i, X_j, checks);
        if (length(S_i_p) == 0)
            return false, checks;
        end
        local revised::Bool = false;
        for x in setdiff(Set(problem.current_domains[X_i]), S_i_p)
            prune(problem, X_i, x, removals);
            revised = true;
        end
        if (revised)
            for X_k in problem.neighbors[X_i]
                if (X_k != X_j)
                    push!(queue, (X_k, X_i));
                end
            end
        end
        if ((X_j, X_i) in queue)
            delete!(queue, (X_j, X_i));
            # the values of D_j supported by X_i are those of S_j_p and those of S_j_u
            # that further processing shows to be supported by some v_i_p in S_i_p
            for v_j_u in S_j_u
                for v_i_p in S_i_p
                    checks = checks + 1;
                    if (problem.constraints(X_j, v_j_u, X_i, v_i_p))
                        push!(S_j_p, v_j_u);
                        break;
                    end
                end
            end
            revised = false;
            for x in setdiff(Set(problem.current_domains[X_j]), S_j_p)
                prune(problem, X_j, x, removals);
                revised = true;
            end
            if (revised)
                for X_k in problem.neighbors[X_j]
                    if (X_k != X_i)
                        push!(queue, (X_k, X_j));
                    end
                end
            end
        end
    end
    return true, checks;
end

"""
    partition(problem, X_i, X_j, checks)

Split the domains of X_i and X_j by double-support checks for AC3b. Return the tuple
(S_i_p, S_j_p, S_j_u, checks), where S_i_p is the set of values of X_i supported by X_j,
S_j_p the set of values of X_j already known to be supported by X_i, S_j_u the remaining
values of X_j and checks the updated count of consistency checks.
"""
function partition(problem::T, X_i, X_j, checks::Int64) where {T <: AbstractCSP}
    local S_i_p = Set{Any}();
    local S_j_p = Set{Any}();
    local S_j_u = Set{Any}(problem.current_domains[X_j]);
    for v_i_u in problem.current_domains[X_i]
        local conflict::Bool = true;
        # a support for v_i_u is searched first among the values of S_j_u, where each check
        # is a double-support check ...
        for v_j_u in setdiff(S_j_u, S_j_p)
            checks = checks + 1;
            if (problem.constraints(X_i, v_i_u, X_j, v_j_u))
                conflict = false;
                push!(S_i_p, v_i_u);
                push!(S_j_p, v_j_u);
                break;
            end
        end
        # ... and only then among the values of S_j_p, with single-support checks
        if (conflict)
            for v_j_p in S_j_p
                checks = checks + 1;
                if (problem.constraints(X_i, v_i_u, X_j, v_j_p))
                    push!(S_i_p, v_i_u);
                    break;
                end
            end
        end
    end
    return S_i_p, S_j_p, setdiff(S_j_u, S_j_p), checks;
end

"""
    AC4(problem; queue=nothing, removals=nothing, arc_heuristic=dom_j_up)

Enforce arc consistency with AC-4 (Mohr and Henderson, "Arc and Path Consistency Revisited",
Artificial Intelligence 28, 1986), which keeps a support counter for every value so that
pruning a value only triggers the re-check of the values it supported. Return a tuple
(is_consistent, checks): false if a domain is wiped out, true if the CSP is made
arc-consistent, where checks counts the consistency checks performed.
"""
function AC4(problem::T; queue::Union{Nothing, AbstractVector, AbstractSet}=nothing,
            removals::Union{Nothing, AbstractVector}=nothing, arc_heuristic::Function=dom_j_up) where {T <: AbstractCSP}
    queue = arc_queue(problem, queue);
    support_pruning(problem);
    local support_counter = Dict{Any, Int64}();
    local variable_value_pairs_supported = Dict{Any, Set{Any}}();
    local unsupported_variable_value_pairs = [];
    local checks::Int64 = 0;
    # construction and initialization of the support sets
    while (length(queue) != 0)
        local X_i, X_j = pop_arc!(problem, queue, arc_heuristic);
        local revised::Bool = false;
        for x in copy(problem.current_domains[X_i])
            for y in problem.current_domains[X_j]
                if (problem.constraints(X_i, x, X_j, y))
                    support_counter[(X_i, x, X_j)] = get(support_counter, (X_i, x, X_j), 0) + 1;
                    push!(get!(variable_value_pairs_supported, (X_j, y), Set{Any}()), (X_i, x));
                end
                checks = checks + 1;
            end
            if (get(support_counter, (X_i, x, X_j), 0) == 0)
                prune(problem, X_i, x, removals);
                revised = true;
                push!(unsupported_variable_value_pairs, (X_i, x));
            end
        end
        if (revised && length(problem.current_domains[X_i]) == 0)
            return false, checks;
        end
    end
    # propagation of the removed values
    while (length(unsupported_variable_value_pairs) != 0)
        local X_j, y = pop!(unsupported_variable_value_pairs);
        for (X_i, x) in get(variable_value_pairs_supported, (X_j, y), Set{Any}())
            if (x in problem.current_domains[X_i])
                support_counter[(X_i, x, X_j)] = support_counter[(X_i, x, X_j)] - 1;
                if (support_counter[(X_i, x, X_j)] == 0)
                    prune(problem, X_i, x, removals);
                    push!(unsupported_variable_value_pairs, (X_i, x));
                    if (length(problem.current_domains[X_i]) == 0)
                        return false, checks;
                    end
                end
            end
        end
    end
    return true, checks;
end

#=

    n-ary Constraint Satisfaction Problems: a constraint is a scope (a tuple of variables)

    with a condition on the values of those variables.

=#

abstract type AbstractNaryCSP end;

"""
    Constraint(scope, condition)

A constraint of an n-ary CSP: 'scope' is a tuple of variables and 'condition' a function
applied to the values of those variables (in the order of the scope). It is a mutable type,
so that two constraints with the same scope and condition remain distinct.
"""
mutable struct Constraint
    scope::Tuple
    condition::Function

    function Constraint(scope::Union{Tuple, AbstractVector}, condition::Function)
        return new(Tuple(scope), condition);
    end
end

"""
    holds(constraint, assignment)

Return the value of the constraint evaluated in the assignment, where every variable of its
scope is assumed to be assigned.
"""
function holds(constraint::Constraint, assignment::Dict)
    return constraint.condition((assignment[v] for v in constraint.scope)...);
end

function var_to_constraints(variables::AbstractSet, constraints::AbstractVector)
    local var_to_const = Dict{Any, Set{Constraint}}(var => Set{Constraint}() for var in variables);
    for constraint in constraints
        for var in constraint.scope
            push!(var_to_const[var], constraint);
        end
    end
    return var_to_const;
end

"""
    NaryCSP(domains, constraints)

An n-ary CSP, given by a dictionary 'domains' mapping each variable to its domain (a set of
values) and a vector of constraints; 'var_to_const' maps each variable to the set of the
constraints whose scope contains it.
"""
mutable struct NaryCSP <: AbstractNaryCSP
    variables::Set{Any}
    domains::Dict{Any, Set}
    constraints::Vector{Constraint}
    var_to_const::Dict{Any, Set{Constraint}}

    function NaryCSP(domains::Dict, constraints::AbstractVector)
        local variables = Set{Any}(keys(domains));
        return new(variables, Dict{Any, Set}(k => Set(v) for (k, v) in domains),
                    Vector{Constraint}(constraints), var_to_constraints(variables, constraints));
    end
end

"""
    consistent(problem, assignment)

Return true if every constraint of the n-ary CSP whose scope is assigned in 'assignment'
holds.
"""
function consistent(problem::T, assignment::Dict) where {T <: AbstractNaryCSP}
    return all(holds(constraint, assignment) for constraint in problem.constraints
                if all(haskey(assignment, v) for v in constraint.scope));
end

function display(problem::T, assignment::Dict) where {T <: AbstractNaryCSP}
    println(assignment);
    nothing;
end

"""
    all_diff_constraint(values...)

Return true if all the values are different.
"""
function all_diff_constraint(values...)
    return length(values) == length(Set(values));
end

"""
    is_word_constraint(words)

Return a condition that holds when the letters, concatenated, form one of the words.
"""
function is_word_constraint(words)
    return (letters...) -> (join(letters) in words);
end

"""
    meet_at_constraint(p1, p2)

Return a condition that holds when two words meet at the positions p1 and p2 (starting from 1).
"""
function meet_at_constraint(p1::Int64, p2::Int64)
    return (w1, w2) -> (w1[p1] == w2[p2]);
end

"""
    adjacent_constraint(x, y)

Return true if x and y are adjacent numbers.
"""
function adjacent_constraint(x, y)
    return abs(x - y) == 1;
end

"""
    sum_constraint(n)

Return a condition that holds when the sum of the values is n.
"""
function sum_constraint(n)
    return (values...) -> (sum(values) == n);
end

"""
    is_constraint(val)

Return a condition that holds when its argument is equal to val.
"""
function is_constraint(val)
    return x -> (x == val);
end

"""
    ne_constraint(val)

Return a condition that holds when its argument is not equal to val.
"""
function ne_constraint(val)
    return x -> (x != val);
end

"""
    no_heuristic(to_do)

Return any (variable, constraint) pair of the to_do set (no ordering heuristic for GAC).
"""
function no_heuristic(to_do::AbstractSet)
    return first(to_do);
end

"""
    sat_up(to_do)

Return the (variable, constraint) pair of the to_do set whose constraint has the smallest
scope, so that the constraints most likely to prune are processed first.
"""
function sat_up(to_do::AbstractSet)
    local best = nothing;
    local best_size::Int64 = typemax(Int64);
    for arc in to_do
        if (length(arc[2].scope) < best_size)
            best = arc;
            best_size = length(arc[2].scope);
        end
    end
    return best;
end

"""
    ACSolver(problem)

A solver of n-ary CSPs by generalized arc consistency and domain splitting (Poole and
Mackworth, "Artificial Intelligence: Foundations of Computational Agents", section 4.4).
"""
struct ACSolver
    csp::AbstractNaryCSP
end

"""
    GAC(solver; orig_domains=nothing, to_do=nothing, arc_heuristic=sat_up)

Make the CSP of the solver generalized arc-consistent, starting from the domains
'orig_domains' and the set 'to_do' of (variable, constraint) pairs to check. Return a tuple
(is_consistent, domains, checks), where domains are the reduced domains.
"""
function GAC(solver::ACSolver; orig_domains::Union{Nothing, Dict}=nothing,
            to_do::Union{Nothing, AbstractSet}=nothing, arc_heuristic::Function=sat_up)
    if (orig_domains === nothing)
        orig_domains = solver.csp.domains;
    end
    if (to_do === nothing)
        to_do = Set{Any}((var, constraint) for constraint in solver.csp.constraints for var in constraint.scope);
    else
        to_do = copy(to_do);
    end
    local domains = copy(orig_domains);
    local checks::Int64 = 0;
    while (length(to_do) != 0)
        local arc = arc_heuristic(to_do);
        delete!(to_do, arc);
        local var, constraint = arc;
        local other_vars = [ov for ov in constraint.scope if (ov != var)];
        local new_domain = Set{Any}();
        if (length(other_vars) == 0)
            for val in domains[var]
                checks = checks + 1;
                if (holds(constraint, Dict{Any, Any}(var => val)))
                    push!(new_domain, val);
                end
            end
        elseif (length(other_vars) == 1)
            local other = other_vars[1];
            for val in domains[var]
                for other_val in domains[other]
                    checks = checks + 1;
                    if (holds(constraint, Dict{Any, Any}(var => val, other => other_val)))
                        push!(new_domain, val);
                        break;
                    end
                end
            end
        else
            for val in domains[var]
                local h::Bool;
                h, checks = any_holds(solver, domains, constraint, Dict{Any, Any}(var => val), other_vars, checks=checks);
                if (h)
                    push!(new_domain, val);
                end
            end
        end
        if (new_domain != domains[var])
            domains[var] = new_domain;
            if (length(new_domain) == 0)
                return false, domains, checks;
            end
            union!(to_do, new_to_do(solver, var, constraint));
        end
    end
    return true, domains, checks;
end

"""
    new_to_do(solver, var, constraint)

Return the (variable, constraint) pairs to check again after the domain of 'var' changed
because of 'constraint' (nothing for a split of the domain).
"""
function new_to_do(solver::ACSolver, var, constraint)
    return Set{Any}((nvar, nconstraint) for nconstraint in solver.csp.var_to_const[var]
                    if (nconstraint !== constraint)
                    for nvar in nconstraint.scope if (nvar != var));
end

"""
    any_holds(solver, domains, constraint, env, other_vars; ind=1, checks=0)

Return a tuple (holds, checks), where holds is true if the constraint holds for an
assignment that extends 'env' with values of the variables other_vars[ind:end] (env is
modified in place).
"""
function any_holds(solver::ACSolver, domains::Dict, constraint::Constraint, env::Dict,
                    other_vars::AbstractVector; ind::Int64=1, checks::Int64=0)
    if (ind > length(other_vars))
        return holds(constraint, env), checks + 1;
    end
    local var = other_vars[ind];
    for val in domains[var]
        env[var] = val;
        local h::Bool;
        h, checks = any_holds(solver, domains, constraint, env, other_vars, ind=ind + 1, checks=checks);
        if (h)
            return true, checks;
        end
    end
    return false, checks;
end

"""
    partition_domain(domain)

Split the domain in two sets of about the same size.
"""
function partition_domain(domain::AbstractSet)
    local values = collect(domain);
    local split::Int64 = div(length(values), 2);
    local dom1 = Set{Any}(values[1:split]);
    return dom1, setdiff(Set{Any}(domain), dom1);
end

function extend_domains(domains::Dict, var, domain)
    local new_domains = copy(domains);
    new_domains[var] = domain;
    return new_domains;
end

"""
    domain_splitting(solver; domains=nothing, to_do=nothing, arc_heuristic=sat_up)

Return a solution of the CSP of the solver (a dictionary from variables to values) found by
generalized arc consistency and domain splitting, or nothing if there is none.
"""
function domain_splitting(solver::ACSolver; domains::Union{Nothing, Dict}=nothing,
                        to_do::Union{Nothing, AbstractSet}=nothing, arc_heuristic::Function=sat_up)
    if (domains === nothing)
        domains = solver.csp.domains;
    end
    local consistency, new_domains, _ = GAC(solver, orig_domains=domains, to_do=to_do, arc_heuristic=arc_heuristic);
    if (!consistency)
        return nothing;
    elseif (all(length(new_domains[var]) == 1 for var in keys(domains)))
        return Dict{Any, Any}(var => first(new_domains[var]) for var in keys(domains));
    end
    local var = first(x for x in solver.csp.variables if (length(new_domains[x]) > 1));
    local dom1, dom2 = partition_domain(new_domains[var]);
    local split_to_do = new_to_do(solver, var, nothing);
    for dom in (dom1, dom2)
        local result = domain_splitting(solver, domains=extend_domains(new_domains, var, dom),
                                        to_do=split_to_do, arc_heuristic=arc_heuristic);
        if (result !== nothing)
            return result;
        end
    end
    return nothing;
end

"""
    ACSearchSolver(problem; arc_heuristic=sat_up)

The search problem of solving an n-ary CSP by generalized arc consistency and domain
splitting, where a state (and an action) is a dictionary of domains.
"""
struct ACSearchSolver <: AbstractProblem
    cons::ACSolver
    initial::Dict
    heuristic::Function

    function ACSearchSolver(problem::T; arc_heuristic::Function=sat_up) where {T <: AbstractNaryCSP}
        local cons = ACSolver(problem);
        local consistency, domains, _ = GAC(cons, arc_heuristic=arc_heuristic);
        if (!consistency)
            error("ACSearchSolver: the CSP is inconsistent!");
        end
        return new(cons, domains, arc_heuristic);
    end
end

function goal_test(problem::ACSearchSolver, state::Dict)
    return all(length(state[var]) == 1 for var in keys(state));
end

function actions(problem::ACSearchSolver, state::Dict)
    local neighs = [];
    local idx = findfirst(x -> length(state[x]) > 1, collect(keys(state)));
    if (idx !== nothing)
        local var = collect(keys(state))[idx];
        local dom1, dom2 = partition_domain(state[var]);
        local to_do = new_to_do(problem.cons, var, nothing);
        for dom in (dom1, dom2)
            local consistency, cons_doms, _ = GAC(problem.cons, orig_domains=extend_domains(state, var, dom),
                                                    to_do=to_do, arc_heuristic=problem.heuristic);
            if (consistency)
                push!(neighs, cons_doms);
            end
        end
    end
    return neighs;
end

function get_result(problem::ACSearchSolver, state::Dict, action::Dict)
    return action;
end

function path_cost(problem::ACSearchSolver, cost::Float64, state1::Dict, action::Dict, state2::Dict)
    return cost + 1;
end

"""
    ac_solver(problem; arc_heuristic=sat_up)

Solve the n-ary CSP by arc consistency and domain splitting (recursive interface).
"""
function ac_solver(problem::T; arc_heuristic::Function=sat_up) where {T <: AbstractNaryCSP}
    return domain_splitting(ACSolver(problem), arc_heuristic=arc_heuristic);
end

"""
    ac_search_solver(problem; arc_heuristic=sat_up)

Solve the n-ary CSP by arc consistency and domain splitting (search interface, with depth
first tree search); return nothing if the CSP has no solution.
"""
function ac_search_solver(problem::T; arc_heuristic::Function=sat_up) where {T <: AbstractNaryCSP}
    local search_problem;
    try
        search_problem = ACSearchSolver(problem, arc_heuristic=arc_heuristic);
    catch
        return nothing;
    end
    local node = depth_first_tree_search(search_problem);
    if (node === nothing)
        return nothing;
    end
    return Dict{Any, Any}(var => first(node.state[var]) for var in keys(node.state));
end

csp_crossword = NaryCSP(Dict("one_across" => Set(["ant", "big", "bus", "car", "has"]),
                            "one_down" => Set(["book", "buys", "hold", "lane", "year"]),
                            "two_down" => Set(["ginger", "search", "symbol", "syntax"]),
                            "three_across" => Set(["book", "buys", "hold", "land", "year"]),
                            "four_across" => Set(["ant", "big", "bus", "car", "has"])),
                        [Constraint(("one_across", "one_down"), meet_at_constraint(1, 1)),
                        Constraint(("one_across", "two_down"), meet_at_constraint(3, 1)),
                        Constraint(("three_across", "two_down"), meet_at_constraint(3, 3)),
                        Constraint(("three_across", "one_down"), meet_at_constraint(1, 3)),
                        Constraint(("four_across", "two_down"), meet_at_constraint(1, 5))]);

crossword1 = [["_", "_", "_", "*", "*"],
            ["_", "*", "_", "*", "*"],
            ["_", "_", "_", "_", "*"],
            ["_", "*", "_", "*", "*"],
            ["*", "*", "_", "_", "_"],
            ["*", "*", "_", "*", "*"]];

words1 = Set(["ant", "big", "bus", "car", "has", "book", "buys", "hold",
            "lane", "year", "ginger", "search", "symbol", "syntax"]);

"""
    crossword_cell(row, col)

Return the name of the variable of the cell in the given row and column (counted from 0, as
in aima-python); the separator keeps the names distinct when the grid has ten or more rows
or columns.
"""
function crossword_cell(row::Int64, col::Int64)
    return "p" * string(col) * "_" * string(row);
end

function word_constraints!(constraints::AbstractVector, lines::AbstractVector, cell::Function, words)
    for (i, line) in enumerate(lines)
        local scope = [];
        for (j, element) in enumerate(line)
            if (element == "_")
                push!(scope, cell(i - 1, j - 1));
            else
                if (length(scope) > 1)
                    push!(constraints, Constraint(Tuple(scope), is_word_constraint(words)));
                end
                empty!(scope);
            end
        end
        if (length(scope) > 1)
            push!(constraints, Constraint(Tuple(scope), is_word_constraint(words)));
        end
    end
    return constraints;
end

"""
    Crossword(puzzle, words)

An n-ary CSP for a crossword puzzle. The puzzle is a grid where "_" marks a writable cell and
"*" a blocked cell; each maximal run of two or more cells (across or down) is constrained
to spell one of the given words.
"""
mutable struct Crossword <: AbstractNaryCSP
    variables::Set{Any}
    domains::Dict{Any, Set}
    constraints::Vector{Constraint}
    var_to_const::Dict{Any, Set{Constraint}}
    puzzle::AbstractVector

    function Crossword(puzzle::AbstractVector, words)
        local domains = Dict{Any, Set}();
        for (i, line) in enumerate(puzzle)
            for (j, element) in enumerate(line)
                if (element == "_")
                    domains[crossword_cell(i - 1, j - 1)] = Set{Any}('a':'z');
                end
            end
        end
        local constraints = Constraint[];
        word_constraints!(constraints, puzzle, crossword_cell, words);
        local columns = [[puzzle[i][j] for i in 1:length(puzzle)] for j in 1:length(puzzle[1])];
        word_constraints!(constraints, columns, (i, j) -> crossword_cell(j, i), words);
        local variables = Set{Any}(keys(domains));
        return new(variables, domains, constraints, var_to_constraints(variables, constraints), puzzle);
    end
end

function display(problem::Crossword, assignment::Union{Nothing, Dict}=nothing)
    for (i, line) in enumerate(problem.puzzle)
        local row = "";
        for (j, element) in enumerate(line)
            if (element == "*")
                row = row * "[*] ";
            else
                local value = (assignment === nothing) ? nothing : get(assignment, crossword_cell(i - 1, j - 1), nothing);
                if (value isa AbstractSet && length(value) == 1)
                    value = first(value);
                end
                row = row * ((value isa Char || value isa AbstractString) ? "[" * uppercase(string(value)) * "] " : "[_] ");
            end
        end
        println(row);
    end
    nothing;
end

kakuro1 = [Any["*", "*", "*", [6, ""], [3, ""]],
        Any["*", [4, ""], [3, 3], "_", "_"],
        Any[["", 10], "_", "_", "_", "_"],
        Any[["", 3], "_", "_", "*", "*"]];

kakuro2 = [Any["*", [10, ""], [13, ""], "*"],
        Any[["", 3], "_", "_", [13, ""]],
        Any[["", 12], "_", "_", "_"],
        Any[["", 21], "_", "_", "_"]];

kakuro3 = [Any["*", [17, ""], [28, ""], "*", [42, ""], [22, ""]],
        Any[["", 9], "_", "_", [31, 14], "_", "_"],
        Any[["", 20], "_", "_", "_", "_", "_"],
        Any["*", ["", 30], "_", "_", "_", "_"],
        Any["*", [22, 24], "_", "_", "_", "*"],
        Any[["", 25], "_", "_", "_", "_", [11, ""]],
        Any[["", 20], "_", "_", "_", "_", "_"],
        Any[["", 14], "_", "_", ["", 17], "_", "_"]];

"""
    kakuro_cell(row, col)

Return the name of the variable of the cell in the given row and column (counted from 0, as
in aima-python).
"""
function kakuro_cell(row::Int64, col::Int64)
    return "X" * lpad(string(row), 2, '0') * lpad(string(col), 2, '0');
end

"""
    Kakuro(puzzle)

An n-ary CSP for a Kakuro puzzle. Each "_" cell is a variable with domain 1:9; every
horizontal or vertical run of cells must hold distinct digits that sum to the clue of the
adjacent [down, right] header cell, where "" marks a missing clue.
"""
mutable struct Kakuro <: AbstractNaryCSP
    variables::Set{Any}
    domains::Dict{Any, Set}
    constraints::Vector{Constraint}
    var_to_const::Dict{Any, Set{Constraint}}
    puzzle::AbstractVector

    function Kakuro(puzzle::AbstractVector)
        local domains = Dict{Any, Set}();
        local constraints = Constraint[];
        for (i, line) in enumerate(puzzle)
            for (j, element) in enumerate(line)
                if (element == "_")
                    domains[kakuro_cell(i - 1, j - 1)] = Set{Any}(1:9);
                elseif (element != "*")
                    if (element[1] != "")
                        local x = [];
                        for k in (i + 1):length(puzzle)
                            if (puzzle[k][j] != "_")
                                break;
                            end
                            push!(x, kakuro_cell(k - 1, j - 1));
                        end
                        push!(constraints, Constraint(x, sum_constraint(element[1])));
                        push!(constraints, Constraint(x, all_diff_constraint));
                    end
                    if (element[2] != "")
                        local x = [];
                        for k in (j + 1):length(line)
                            if (line[k] != "_")
                                break;
                            end
                            push!(x, kakuro_cell(i - 1, k - 1));
                        end
                        push!(constraints, Constraint(x, sum_constraint(element[2])));
                        push!(constraints, Constraint(x, all_diff_constraint));
                    end
                end
            end
        end
        local variables = Set{Any}(keys(domains));
        return new(variables, domains, constraints, var_to_constraints(variables, constraints), puzzle);
    end
end

function display(problem::Kakuro, assignment::Union{Nothing, Dict}=nothing)
    for (i, line) in enumerate(problem.puzzle)
        local row = "";
        for (j, element) in enumerate(line)
            if (element == "*")
                row = row * "[*]\t";
            elseif (element == "_")
                local value = (assignment === nothing) ? nothing : get(assignment, kakuro_cell(i - 1, j - 1), nothing);
                if (value isa AbstractSet && length(value) == 1)
                    value = first(value);
                end
                row = row * ((value isa Integer) ? "[" * string(value) * "]\t" : "[_]\t");
            else
                row = row * string(element[1]) * "\\" * string(element[2]) * "\t";
            end
        end
        println(row);
    end
    nothing;
end

# [Figure 6.2] T W O + T W O = F O U R
two_two_four = NaryCSP(Dict("T" => Set(1:9), "F" => Set(1:9),
                            "W" => Set(0:9), "O" => Set(0:9), "U" => Set(0:9), "R" => Set(0:9),
                            "C1" => Set(0:1), "C2" => Set(0:1), "C3" => Set(0:1)),
                        [Constraint(("T", "F", "W", "O", "U", "R"), all_diff_constraint),
                        Constraint(("O", "R", "C1"), (o, r, c1) -> (o + o == r + 10 * c1)),
                        Constraint(("W", "U", "C1", "C2"), (w, u, c1, c2) -> (c1 + w + w == u + 10 * c2)),
                        Constraint(("T", "O", "C2", "C3"), (t, o, c2, c3) -> (c2 + t + t == o + 10 * c3)),
                        Constraint(("F", "C3"), ==)]);

# S E N D + M O R E = M O N E Y
send_more_money = NaryCSP(Dict("S" => Set(1:9), "M" => Set(1:9),
                                "E" => Set(0:9), "N" => Set(0:9), "D" => Set(0:9),
                                "O" => Set(0:9), "R" => Set(0:9), "Y" => Set(0:9),
                                "C1" => Set(0:1), "C2" => Set(0:1), "C3" => Set(0:1), "C4" => Set(0:1)),
                            [Constraint(("S", "E", "N", "D", "M", "O", "R", "Y"), all_diff_constraint),
                            Constraint(("D", "E", "Y", "C1"), (d, e, y, c1) -> (d + e == y + 10 * c1)),
                            Constraint(("N", "R", "E", "C1", "C2"), (n, r, e, c1, c2) -> (c1 + n + r == e + 10 * c2)),
                            Constraint(("E", "O", "N", "C2", "C3"), (e, o, n, c2, c3) -> (c2 + e + o == n + 10 * c3)),
                            Constraint(("S", "M", "O", "C3", "C4"), (s, m, o, c3, c4) -> (c3 + s + m == o + 10 * c4)),
                            Constraint(("M", "C4"), ==)]);

"""
    MapColoringSAT(colors::AbstractVector, neighbors::Union{String, Dict})

Return the propositional sentence (in CNF) of the coloring of the map 'neighbors' (as for
MapColoringCSP) with 'colors': the symbol <region>_<color> is true when the region has the color,
each region has one color and no two neighbors have the same color.
"""
function MapColoringSAT(colors::AbstractVector, neighbors::Union{String, Dict})
    local adjacency = (neighbors isa String) ? parse_neighbors(neighbors) : neighbors;
    local clauses = [];
    local visited = Set();
    for region in sort(collect(keys(adjacency)))
        local clause = [expr(string(region, "_", c)) for c in colors];
        push!(clauses, clause);
        for i in 1:length(clause), j in (i + 1):length(clause)
            push!(clauses, [expr(string("~", region, "_", colors[i])), expr(string("~", region, "_", colors[j]))]);
        end
        # each pair of neighbors is constrained once, not once per direction
        for other in sort(unique(adjacency[region])), c in colors
            if (!(other in visited))
                push!(clauses, [expr(string("~", region, "_", c)), expr(string("~", other, "_", c))]);
            end
        end
        push!(visited, region);
    end
    return associate("&", Tuple(associate("|", Tuple(c)) for c in clauses));
end

australia_sat = MapColoringSAT(["R", "G", "B"], "SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ");
