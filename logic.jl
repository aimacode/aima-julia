
using Printf;
using Random;

import Base: hash, ==, show;

export hash, ==, show,
        Expression, expr, pretty_set,
        variables, subexpressions, proposition_symbols,
        parse_logic_definite_clause, is_logic_definite_clause, is_logic_symbol,
        is_logic_variable, is_logic_variable_symbol, is_logic_proposition_symbol,
        tt_entails, pl_true, tt_true,
        to_conjunctive_normal_form,
        eliminate_implications, move_not_inwards, distribute_and_over_or,
        associate, dissociate, conjuncts, disjuncts,
        AbstractKnowledgeBase, PropositionalKnowledgeBase, PropositionalDefiniteKnowledgeBase,
        KnowledgeBaseAgentProgram,
        make_percept_sentence, make_action_query, make_action_sentence, execute,
        tell, ask, retract, clauses_with_premise,
        pl_resolution, pl_resolve, pl_fc_entails,
        inspect_literal, unit_clause_assign, find_unit_clause, find_pure_symbol,
        dpll, dpll_satisfiable, walksat,
        no_branching_heuristic, min_clauses, moms, momsf, posit, zm, dlis, dlcs, jw, jw2,
        no_restart, luby, glucose, cdcl_satisfiable, conflict_analysis, pl_binary_resolution, backjump,
        ImplicationGraph, TwoWLClauseDatabase, get_first_watched, get_second_watched,
        get_pos_watched, get_neg_watched, add_clause!, unit_propagation, assign_decision_literal, HybridWumpusAgentProgram, plan_route, plan_shot,
        wumpus_neighbours, wumpus_models, wumpus_entailed_literals,
        AbstractOneCNFWumpusAgentProgram, OneCNFWumpusAgentProgram, choose_risk,
        translate_to_sat, extract_solution, sat_plan,
        unify, occurrence_check, extend, substitute,
        standardize_variables, fol_fc_ask,
        FirstOrderLogicKnowledgeBase, fetch_rules_for_goal,
        fol_bc_ask,
        unify_mm, term_reduction, vars_elimination,
        negate_literal, literal_atom, make_clause, canonical_clause, is_tautology,
        fol_resolvents, fol_factors, fol_to_conjunctive_normal_form, skolemize, subsumes, subsumption, subterms, replace_at, match_pattern,
        demodulate, paramodulate, fol_resolution,
        LogicVariable, LOGIC_TRAIL, prolog_list, deref, unify_trail, reset_trail,
        append, resolve_term, append_solutions,
        is_number, differentiate, simplify, differentiate_simplify,
        constant_symbols, predicate_symbols,
        WumpusKnowledgeBase, make_percept_sentence, add_temporal_sentences, ask_if_true,
        wumpus, pit, breeze, stench, location, ok_to_move, facing_east, facing_west, facing_north, facing_south,
        wumpus_alive, have_arrow, percept_stench, percept_breeze, percept_glitter, percept_bump, percept_scream,
        move_forward, shoot, turn_left, turn_right;

abstract type AgentProgram end;      #declare AgentProgram as a supertype for AgentProgram implementations

struct Expression
	operator::String
	arguments::Tuple
end

Expression(expression::Expression) = identity(expression)
Expression(op::String, args::Vararg{Any}) = Expression(op, map(Expression, args));

function (e::Expression)(args::Vararg{Any})
    if ((length(e.arguments) == 0) && is_logic_symbol(e.operator))
        return Expression(e.operator, map(Expression, args));
    else
        error("ExpressionError: ", e, " is not a Symbol (Nullary Expression)!");
    end
end

# Hashing Expressions and n-Tuple of Expression(s).

hash(e::Expression, h::UInt) = xor(xor(hash(e.operator), hash(e.arguments)), h);

hash(t_e::Tuple{Vararg{Expression}}, h::UInt) = reduce(xor, vcat(map(hash, collect(t_e)), h));

# Julia does not allow for custom infix operators such as '==>', '<==', '<=>', etc.
# In addition, bitwise xor looks different between Julia ($/⊻) and Python (^).

==(e1::Expression, e2::Expression) = ((e1.operator == e2.operator) && (e1.arguments == e2.arguments));

function show(e::Expression)
    if (length(e.arguments) == 0)
        return e.operator;
    elseif (is_logic_symbol(e.operator))
        return @sprintf("%s(%s)", e.operator, join(map(show, map(Expression, e.arguments)), ", "));
    elseif (length(e.arguments) == 1)
        return @sprintf("%s(%s)", e.operator, show(Expression(e.arguments[1])));
    else
        return @sprintf("(%s)", join(map(show, map(Expression, map(string, e.arguments))), @sprintf(" %s ", e.operator)));
    end
end

function show(io::IO, e::Expression)
    print(io, show(e));
    nothing;
end

abstract type AbstractKnowledgeBase end;

function tell(kb::T, e::Expression) where {T <: AbstractKnowledgeBase}
    println("tell() is not implemented yet for ", typeof(kb), "!");
    nothing;
end

function ask(kb::T, e::Expression) where {T <: AbstractKnowledgeBase}
    println("ask() is not implemented yet for ", typeof(kb), "!");
    nothing;
end

function retract(kb::T, e::Expression) where {T <: AbstractKnowledgeBase}
    println("retract() is not implemented yet for ", typeof(kb), "!");
    nothing;
end

#=

    PropositionalKnowledgeBase is a knowledge base of propositional logic.

=#
struct PropositionalKnowledgeBase <: AbstractKnowledgeBase
    clauses::Array{Expression, 1}

    function PropositionalKnowledgeBase()
        return new(Array{Expression, 1}([]));
    end

    function PropositionalKnowledgeBase(e::Expression)
        local pkb = new(Array{Expression, 1}([]));
        tell(pkb, e);
        return pkb;
    end
end

function tell(kb::PropositionalKnowledgeBase, e::Expression)
    append!(kb.clauses, conjuncts(to_conjunctive_normal_form(e)));
    nothing;
end

function ask(kb::PropositionalKnowledgeBase, e::Expression)
    if (tt_entails(Expression("&", kb.clauses...,), e))
        return Dict([]);
    else
        return false;
    end
end

function retract(kb::PropositionalKnowledgeBase, e::Expression)
    for conjunct in conjuncts(to_conjunctive_normal_form(e))
        if (conjunct in kb.clauses)
            for (index, item) in enumerate(kb.clauses)
                if (item == conjunct)
                    deleteat!(kb.clauses, index);
                    break;
                end
            end
        end
    end
    nothing;
end

#=

    FirstOrderLogicKnowledgeBase is a knowledge base that contains first order

    logic definite clauses.

=#
struct FirstOrderLogicKnowledgeBase <: AbstractKnowledgeBase
    clauses::Array{Expression, 1}

    function FirstOrderLogicKnowledgeBase()
        return new(Array{Expression, 1}());
    end

    function FirstOrderLogicKnowledgeBase(initial_clauses::Array{Expression, 1})
        local fol_kb = new(Array{Expression, 1}());
        for clause in initial_clauses
            tell(fol_kb, clause);
        end
        return fol_kb;
    end
end

function tell(kb::FirstOrderLogicKnowledgeBase, e::Expression)
    if (is_logic_definite_clause(e))
        push!(kb.clauses, e);
    else
        error("tell(): ", repr(e), " is not a definite clause!");
    end
    nothing;
end

function ask(kb::FirstOrderLogicKnowledgeBase, e::Expression)
    return fol_bc_ask(kb, e);
end

function retract(kb::FirstOrderLogicKnowledgeBase, e::Expression)
    for (index, item) in enumerate(kb.clauses)
        if (item == e)
            deleteat!(kb.clauses, index);
            break;
        end
    end
    nothing;
end

function fetch_rules_for_goal(kb::FirstOrderLogicKnowledgeBase, goal::Expression)
    return kb.clauses;
end

#=

    KnowledgeBaseAgentProgram is a generic knowledge-based implementation of AgentProgram (Fig 7.1).

=#
mutable struct KnowledgeBaseAgentProgram <: AgentProgram
    isTracing::Bool
    knowledge_base::AbstractKnowledgeBase
    t::UInt64

    function KnowledgeBaseAgentProgram(kb::T; trace::Bool=false) where {T <: AbstractKnowledgeBase}
        return new(trace, kb, UInt64(0));
    end
end

function make_percept_sentence(percept::Expression, t::UInt64)
    return Expression("Percept", percept, Expression(string(t)));
end

function make_action_query(t::UInt64)
    return Expression("ShouldDo", Expression("action"), Expression(string(t)));
end

function make_action_sentence(action::Expression, t::UInt64)
    return Expression("Did", action, Expression(string(t)));
end

"""
    execute(ap::KnowledgeBaseAgentProgram, percept::Expression)

Tell the knowledge base what the agent perceives, ask it which action to take, tell it that the
action was taken and return the action (Fig. 7.1); the action is the value of the variable
'action' in the first answer to the query ShouldDo(action, t), or 'nothing' if there is none.
"""
function execute(ap::KnowledgeBaseAgentProgram, percept::Expression)
    tell(ap.knowledge_base, make_percept_sentence(percept, ap.t));
    local answers = ask(ap.knowledge_base, make_action_query(ap.t));
    local answer = (answers isa Union{Tuple, AbstractVector}) ? (isempty(answers) ? nothing : first(answers)) :
                    ((answers isa Dict) ? answers : nothing);
    local action = (answer === nothing) ? nothing : get(answer, Expression("action"), nothing);
    if (!(action === nothing))
        tell(ap.knowledge_base, make_action_sentence(action, ap.t));
    end
    ap.t = ap.t + 1;
    if (ap.isTracing)
        @printf("%s perceives %s and does %s\n", string(typeof(ap)), repr(percept), string(action));
    end
    return action;
end


#=

    PropositionalDefiniteKnowledgeBase is a knowledge base of propositional definite clause logic.

=#
struct PropositionalDefiniteKnowledgeBase <: AbstractKnowledgeBase
    clauses::Array{Expression, 1}

    function PropositionalDefiniteKnowledgeBase()
        return new(Array{Expression, 1}([]));
    end

    function PropositionalDefiniteKnowledgeBase(e::Expression)
        local pkb = new(Array{Expression, 1}([]));
        tell(pkb, e);
        return pkb;
    end
end

function tell(kb::PropositionalDefiniteKnowledgeBase, e::Expression)
    push!(kb.clauses, e);
    nothing;
end

function ask(kb::PropositionalDefiniteKnowledgeBase, e::Expression)
    if (pl_fc_entails(kb, e))
        return Dict([]);
    else
        return false;
    end
end

function retract(kb::PropositionalDefiniteKnowledgeBase, e::Expression)
    for (index, item) in enumerate(kb.clauses)
        if (item == e)
            deleteat!(kb.clauses, index);
            break;
        end
    end
    nothing;
end

function clauses_with_premise(kb::PropositionalDefiniteKnowledgeBase, p::Expression)
    return collect(c for c in kb.clauses if ((c.operator == "==>") && (p in conjuncts(c.arguments[1]))));
end

"""
    pl_fc_entails(kb, q)

Apply the forward-chaining algorithm (Fig. 7.15) for propositional logic.
Return true or false based on whether PropositionalKnowledgeBase 'kb' entails
the proposition symbol 'q'.
"""
function pl_fc_entails(kb::PropositionalDefiniteKnowledgeBase, q::Expression)
    local count::Dict = Dict(collect(Pair(c, length(conjuncts(c.arguments[1]))) for c in kb.clauses if (c.operator == "==>")));
    local agenda::AbstractVector = collect(s for s in kb.clauses if (is_logic_proposition_symbol(s.operator)));
    local inferred::Dict = Dict{Expression, Bool}();
    while (length(agenda) != 0)
        p = popfirst!(agenda);
        if (p == q)
            return true;
        end
        if (!(get(inferred, p, false)))
            inferred[p] = true;
            for c in clauses_with_premise(kb, p)
                count[c] = count[c] - 1;
                if (count[c] == 0)
                    push!(agenda, c.arguments[2])
                end
            end
        end
    end
    return false;
end

function find_pure_symbol(symbols::Array{Expression, 1}, clauses::Array{Expression, 1})
    for symbol in symbols
        found_positive = false;
        found_negative = false;
        for clause in clauses
            disjuncts_clause = disjuncts(clause);
            if (!found_positive && (symbol in disjuncts_clause))
                found_positive = true;
            end
            if (!found_negative && (Expression("~", symbol) in disjuncts_clause))
                found_negative = true;
            end
        end
        if (found_positive != found_negative)
            return symbol, found_positive;
        end
    end
    return nothing, nothing;
end

function inspect_literal(e::Expression)
    if (e.operator == "~")
        return e.arguments[1], false;
    else
        return e, true;
    end
end

function unit_clause_assign(clause::Expression, model::Dict)
    P = nothing;
    value = nothing;
    for literal in disjuncts(clause)
        symbol, positive = inspect_literal(literal);
        if (haskey(model, symbol))
            if (model[symbol] == positive)
                return nothing, nothing;
            end
        elseif (!(typeof(P) <: Nothing))
            return nothing, nothing;
        else
            P = symbol;
            value = positive;
        end
    end
    return P, value;
end

function find_unit_clause(clauses::Array{Expression, 1}, model::Dict)
    for clause in clauses
        P, value = unit_clause_assign(clause, model);
        if (!(typeof(P) <: Nothing))
            return P, value;
        end
    end
    return nothing, nothing;
end

#=

    Branching heuristics of DPLL: each one takes the unassigned symbols and the clauses whose

    truth value is still unknown, and returns the symbol to branch on with its first value.

=#

"""
    no_branching_heuristic(symbols, clauses)

Return the first unassigned symbol with the value true (the branching rule of Fig. 7.17).
"""
function no_branching_heuristic(symbols::AbstractVector, clauses::AbstractVector)
    return symbols[1], true;
end

"""
    min_clauses(clauses)

Return the clauses of minimum size, where a unit clause counts as a clause of size 2 (as
the MOMS heuristics require).
"""
function min_clauses(clauses::AbstractVector)
    local min_length::Int64 = minimum((length(disjuncts(c)) for c in clauses), init=2);
    local target::Int64 = (min_length > 1) ? min_length : 2;
    return collect(c for c in clauses if (length(disjuncts(c)) == target));
end

function literal_scores(clauses::AbstractVector; weight::Function=(c -> 1))
    local scores = Dict{Expression, Float64}();
    for c in clauses
        for l in disjuncts(c)
            scores[l] = get(scores, l, 0.0) + weight(c);
        end
    end
    return scores;
end

function symbol_score(scores::Dict, symbol::Expression)
    return get(scores, symbol, 0.0);
end

function negated_score(scores::Dict, symbol::Expression)
    return get(scores, Expression("~", symbol), 0.0);
end

function branch_on(symbols::AbstractVector, scores::Dict, key::Function)
    local P = argmax(symbols, key);
    return P, (symbol_score(scores, P) >= negated_score(scores, P));
end

"""
    moms(symbols, clauses)

Return the symbol with the most occurrences in the clauses of minimum size (MOMS, Maximum
Occurrences in clauses of Minimum Size) with the value true.
"""
function moms(symbols::AbstractVector, clauses::AbstractVector)
    local scores = Dict{Expression, Float64}();
    for c in min_clauses(clauses)
        for l in proposition_symbols(c)
            scores[l] = get(scores, l, 0.0) + 1;
        end
    end
    return argmax(symbols, s -> symbol_score(scores, s)), true;
end

"""
    momsf(symbols, clauses; k=0)

Return the symbol x maximizing (f(x) + f(~x)) * 2^k + f(x) * f(~x), where f counts the
occurrences of a literal in the clauses of minimum size, with the value true if f(x) >= f(~x)
and false otherwise.
"""
function momsf(symbols::AbstractVector, clauses::AbstractVector; k::Int64=0)
    local scores = literal_scores(min_clauses(clauses));
    return branch_on(symbols, scores,
                    s -> (symbol_score(scores, s) + negated_score(scores, s)) * 2.0^k +
                        symbol_score(scores, s) * negated_score(scores, s));
end

"""
    posit(symbols, clauses)

Freeman's POSIT version of MOMS: return the symbol x maximizing f(x) + f(~x) over the clauses
of minimum size, with the value true if f(x) >= f(~x) and false otherwise.
"""
function posit(symbols::AbstractVector, clauses::AbstractVector)
    local scores = literal_scores(min_clauses(clauses));
    return branch_on(symbols, scores, s -> symbol_score(scores, s) + negated_score(scores, s));
end

"""
    zm(symbols, clauses)

Zabih and McAllester's version of MOMS: return the symbol with the most negative occurrences
in the clauses of minimum size, with the value true.
"""
function zm(symbols::AbstractVector, clauses::AbstractVector)
    local scores = literal_scores(min_clauses(clauses));
    return argmax(symbols, s -> negated_score(scores, s)), true;
end

"""
    dlis(symbols, clauses)

DLIS (Dynamic Largest Individual Sum): return the symbol x whose positive literal occurs in
the most unsatisfied clauses, with the value true if C_p >= C_n and false otherwise.
"""
function dlis(symbols::AbstractVector, clauses::AbstractVector)
    local scores = literal_scores(clauses);
    return branch_on(symbols, scores, s -> symbol_score(scores, s));
end

"""
    dlcs(symbols, clauses)

DLCS (Dynamic Largest Combined Sum): return the symbol x maximizing C_p + C_n, the numbers of
unsatisfied clauses holding x and ~x, with the value true if C_p >= C_n and false otherwise.
"""
function dlcs(symbols::AbstractVector, clauses::AbstractVector)
    local scores = literal_scores(clauses);
    return branch_on(symbols, scores, s -> symbol_score(scores, s) + negated_score(scores, s));
end

"""
    jw(symbols, clauses)

Jeroslow-Wang heuristic: return the symbol x maximizing J(x), the sum of 2^-|c| over the
clauses c holding x, with the value true.
"""
function jw(symbols::AbstractVector, clauses::AbstractVector)
    local scores = Dict{Expression, Float64}();
    for c in clauses
        for l in proposition_symbols(c)
            scores[l] = get(scores, l, 0.0) + 2.0^(-length(disjuncts(c)));
        end
    end
    return argmax(symbols, s -> symbol_score(scores, s)), true;
end

"""
    jw2(symbols, clauses)

Two-sided Jeroslow-Wang heuristic: return the symbol x maximizing J(x) + J(~x), with the
value true if J(x) >= J(~x) and false otherwise.
"""
function jw2(symbols::AbstractVector, clauses::AbstractVector)
    local scores = literal_scores(clauses, weight=(c -> 2.0^(-length(disjuncts(c)))));
    return branch_on(symbols, scores, s -> symbol_score(scores, s) + negated_score(scores, s));
end

function dpll(clauses::Array{Expression, 1}, symbols::Array{Expression, 1}, model::Dict;
                branching_heuristic::Function=no_branching_heuristic)
    local unknown_clauses::Array{Expression, 1} = Array{Expression, 1}();
    for clause in clauses
        val = pl_true(clause, model=model);
        if (val == false)
            return false;
        end
        if (val != true)
            push!(unknown_clauses, clause);
        end
    end
    if (length(unknown_clauses) == 0)
        return model;
    end
    P, value = find_pure_symbol(symbols, unknown_clauses);
    if (!(typeof(P) <: Nothing))
        return dpll(clauses, removeall(symbols, P), extend(model, P, value), branching_heuristic=branching_heuristic);
    end
    P, value = find_unit_clause(clauses, model);
    if (!(typeof(P) <: Nothing))
        return dpll(clauses, removeall(symbols, P), extend(model, P, value), branching_heuristic=branching_heuristic);
    end
    P, value = branching_heuristic(symbols, unknown_clauses);
    symbols = removeall(symbols, P);

    # DPLL(clauses, rest, model ∪ {P=value}) or DPLL(clauses, rest, model ∪ {P=!value})
    local result = dpll(clauses, symbols, extend(model, P, value), branching_heuristic=branching_heuristic);
    if (typeof(result) <: Dict)
        return result;
    end
    return dpll(clauses, symbols, extend(model, P, !value), branching_heuristic=branching_heuristic);
end

"""
    dpll_satisfiable(s; branching_heuristic=no_branching_heuristic)

Use the Davis-Putnam-Logemann-Loveland (DPLL) algorithm (Fig. 7.17) to check satisfiability
of the given propositional logic sentence 's' and return the model (dictionary of truth value
assignments) if the sentence 's' is satisfiable and false otherwise. The branching heuristic
chooses the symbol to branch on and its first value (the first symbol with the value true by
default, as in Fig. 7.17).
"""
function dpll_satisfiable(s::Expression; branching_heuristic::Function=no_branching_heuristic)
    local clauses = conjuncts(to_conjunctive_normal_form(s));
    local symbols = proposition_symbols(s);
    return dpll(clauses, symbols, Dict(), branching_heuristic=branching_heuristic);
end

#=

    CDCL (Conflict-Driven Clause Learning) with the first UIP learning scheme, the two

    watched literals lazy data structure, the VSIDS branching heuristic and restarts.

=#

"""
    no_restart(conflicts, restarts, queue_lbd, sum_lbd)

Never restart (the default restart strategy of cdcl_satisfiable).
"""
function no_restart(conflicts::Int64, restarts::Int64, queue_lbd::AbstractVector, sum_lbd::Int64)
    return false;
end

function luby_sequence(i::Int64)
    local k::Int64 = 1;
    while (true)
        if (i == (1 << k) - 1)
            return 1 << (k - 1);
        elseif ((1 << (k - 1)) <= i < (1 << k) - 1)
            return luby_sequence(i - (1 << (k - 1)) + 1);
        end
        k = k + 1;
    end
end

"""
    luby(conflicts, restarts, queue_lbd, sum_lbd; unit=512)

Restart after unit * luby(restarts) conflicts, where luby(i) is the i-th term 1, 1, 2, 1, 1,
2, 4, ... of the Luby sequence (Luby, Sinclair and Zuckerman, "Optimal Speedup of Las Vegas
Algorithms", Information Processing Letters 47, 1993).
"""
function luby(conflicts::Int64, restarts::Int64, queue_lbd::AbstractVector, sum_lbd::Int64; unit::Int64=512)
    return unit * luby_sequence(restarts) == length(queue_lbd);
end

"""
    glucose(conflicts, restarts, queue_lbd, sum_lbd; x=100, k=0.7)

Restart when at least x conflicts happened since the last restart and the average literal
block distance (LBD) of the clauses learnt since then, times k, exceeds the average LBD of
all the learnt clauses (Audemard and Simon, "Predicting Learnt Clauses Quality in Modern SAT
Solvers", IJCAI 2009).
"""
function glucose(conflicts::Int64, restarts::Int64, queue_lbd::AbstractVector, sum_lbd::Int64; x::Int64=100, k::Float64=0.7)
    return (length(queue_lbd) >= x && sum(queue_lbd) / length(queue_lbd) * k > sum_lbd / conflicts);
end

"""
    ImplicationGraph()

The implication graph of CDCL: every assigned symbol is a node with its value and decision
level, an edge (u, v) labelled by the clause that forced the value of v, and the conflict
node "K" has an edge from every symbol of the conflict clause.
"""
mutable struct ImplicationGraph
    nodes::Dict{Any, Tuple{Bool, Int64}}
    predecessors::Dict{Any, Dict{Any, Expression}}
    successors::Dict{Any, Set{Any}}

    function ImplicationGraph()
        return new(Dict{Any, Tuple{Bool, Int64}}(), Dict{Any, Dict{Any, Expression}}(), Dict{Any, Set{Any}}());
    end
end

function add_node!(G::ImplicationGraph, node, value::Bool, dl::Int64)
    G.nodes[node] = (value, dl);
    get!(G.predecessors, node, Dict{Any, Expression}());
    get!(G.successors, node, Set{Any}());
    nothing;
end

function add_edge!(G::ImplicationGraph, u, v, antecedent::Expression)
    get!(G.predecessors, v, Dict{Any, Expression}())[u] = antecedent;
    push!(get!(G.successors, u, Set{Any}()), v);
    get!(G.predecessors, u, Dict{Any, Expression}());
    get!(G.successors, v, Set{Any}());
    nothing;
end

function remove_node!(G::ImplicationGraph, node)
    for u in keys(get(G.predecessors, node, Dict()))
        delete!(G.successors[u], node);
    end
    for v in get(G.successors, node, Set())
        delete!(G.predecessors[v], node);
    end
    delete!(G.nodes, node);
    delete!(G.predecessors, node);
    delete!(G.successors, node);
    nothing;
end

function descendants(G::ImplicationGraph, source)
    local visited = Set{Any}();
    local stack = collect(G.successors[source]);
    while (length(stack) != 0)
        local node = pop!(stack);
        if (!(node in visited))
            push!(visited, node);
            append!(stack, collect(G.successors[node]));
        end
    end
    return visited;
end

"""
    immediate_dominator(G, source, target)

Return the immediate dominator of 'target' in the graph G from 'source', i.e., the closest
node other than 'target' that lies on every path from 'source' to 'target'.
"""
function immediate_dominator(G::ImplicationGraph, source, target)
    local reachable = push!(descendants(G, source), source);
    local dominators = Dict{Any, Set{Any}}(node => copy(reachable) for node in reachable);
    dominators[source] = Set{Any}([source]);
    local changed::Bool = true;
    while (changed)
        changed = false;
        for node in reachable
            if (node != source)
                local new_dominators = copy(reachable);
                for p in keys(G.predecessors[node])
                    if (p in reachable)
                        intersect!(new_dominators, dominators[p]);
                    end
                end
                push!(new_dominators, node);
                if (new_dominators != dominators[node])
                    dominators[node] = new_dominators;
                    changed = true;
                end
            end
        end
    end
    # the strict dominators of target form a chain, whose last node has the most dominators
    local strict_dominators = collect(setdiff(dominators[target], Set{Any}([target])));
    return argmax(strict_dominators, d -> length(dominators[d]));
end

"""
    TwoWLClauseDatabase(clauses)

A clause database with the two watched literals lazy data structure for unit propagation
(Moskewicz et al., "Chaff: Engineering an Efficient SAT Solver", DAC 2001): every clause
watches two of its literals, and every symbol keeps the sets of clauses where it is watched
as a positive and as a negative literal.
"""
mutable struct TwoWLClauseDatabase
    clauses::Vector{Expression}
    twl::Dict{Expression, Vector{Expression}}
    watch_list::Dict{Expression, Tuple{Set{Expression}, Set{Expression}}}

    function TwoWLClauseDatabase(clauses::AbstractVector)
        local db = new(Vector{Expression}(), Dict{Expression, Vector{Expression}}(),
                        Dict{Expression, Tuple{Set{Expression}, Set{Expression}}}());
        for c in clauses
            add_clause!(db, c, Dict());
        end
        return db;
    end
end

function watch_lists(db::TwoWLClauseDatabase, symbol::Expression)
    return get!(db.watch_list, symbol, (Set{Expression}(), Set{Expression}()));
end

get_pos_watched(db::TwoWLClauseDatabase, symbol::Expression) = watch_lists(db, symbol)[1];

get_neg_watched(db::TwoWLClauseDatabase, symbol::Expression) = watch_lists(db, symbol)[2];

function watch!(db::TwoWLClauseDatabase, clause::Expression, literal::Expression)
    local w, p = inspect_literal(literal);
    push!(p ? get_pos_watched(db, w) : get_neg_watched(db, w), clause);
    nothing;
end

function unwatch!(db::TwoWLClauseDatabase, clause::Expression, literal::Expression)
    local w, p = inspect_literal(literal);
    delete!(p ? get_pos_watched(db, w) : get_neg_watched(db, w), clause);
    nothing;
end

"""
    get_first_watched(db, clause)
    get_second_watched(db, clause)

Return the first (second) watched literal of the clause; a unit clause watches itself twice.
"""
function get_first_watched(db::TwoWLClauseDatabase, clause::Expression)
    local literals = disjuncts(clause);
    if (length(literals) == 1)
        return clause;
    elseif (length(literals) == 2)
        return literals[1];
    end
    return db.twl[clause][1];
end

function get_second_watched(db::TwoWLClauseDatabase, clause::Expression)
    local literals = disjuncts(clause);
    if (length(literals) == 1)
        return clause;
    elseif (length(literals) == 2)
        return literals[2];
    end
    return db.twl[clause][2];
end

"""
    add_clause!(db, clause, model)

Add the clause to the database: a clause of more than 2 literals watches its first and last
literals if the model is empty, otherwise a free literal and a false one (as a learnt clause
does after the backjump).
"""
function add_clause!(db::TwoWLClauseDatabase, clause::Expression, model::Dict)
    local literals = disjuncts(clause);
    if (!haskey(db.twl, clause))
        push!(db.clauses, clause);
    end
    if (length(literals) > 2)
        if (length(model) == 0)
            db.twl[clause] = [literals[1], literals[end]];
        else
            db.twl[clause] = [literals[findfirst(l -> pl_true(l, model=model) === nothing, literals)],
                                literals[findfirst(l -> pl_true(l, model=model) === false, literals)]];
        end
    else
        db.twl[clause] = Expression[];
    end
    local w1 = get_first_watched(db, clause);
    local w2 = get_second_watched(db, clause);
    watch!(db, clause, w1);
    if (inspect_literal(w1)[1] != inspect_literal(w2)[1])
        watch!(db, clause, w2);
    end
    nothing;
end

function find_new_watching_literal(db::TwoWLClauseDatabase, clause::Expression, other_watched::Expression, model::Dict)
    local literals = disjuncts(clause);
    if (length(literals) > 2)
        for l in literals
            if (l != other_watched && pl_true(l, model=model) !== false)
                return l;
            end
        end
    end
    return nothing;
end

"""
    update_first_watched!(db, clause, model)
    update_second_watched!(db, clause, model)

Replace the watched literal that is not the first (second) one by another literal of the
clause that is not false in the model, if any; return whether a new watch was installed.
"""
function update_first_watched!(db::TwoWLClauseDatabase, clause::Expression, model::Dict)
    local new_watching = find_new_watching_literal(db, clause, get_first_watched(db, clause), model);
    if (new_watching === nothing)
        return false;
    end
    unwatch!(db, clause, get_second_watched(db, clause));
    db.twl[clause][2] = new_watching;
    watch!(db, clause, new_watching);
    return true;
end

function update_second_watched!(db::TwoWLClauseDatabase, clause::Expression, model::Dict)
    local new_watching = find_new_watching_literal(db, clause, get_second_watched(db, clause), model);
    if (new_watching === nothing)
        return false;
    end
    unwatch!(db, clause, get_first_watched(db, clause));
    db.twl[clause][1] = new_watching;
    watch!(db, clause, new_watching);
    return true;
end

"""
    cdcl_satisfiable(s; vsids_decay=0.95, restart_strategy=no_restart)

Check the satisfiability of the propositional sentence 's' by Conflict-Driven Clause Learning
(Marques-Silva and Sakallah, "GRASP: A Search Algorithm for Propositional Satisfiability",
IEEE Transactions on Computers 48, 1999), with the first UIP learning scheme, the two watched
literals, the VSIDS branching heuristic and the given restart strategy. Return a model if
's' is satisfiable and false otherwise.
"""
function cdcl_satisfiable(s::Expression; vsids_decay::Float64=0.95, restart_strategy::Function=no_restart)
    # the repeated literals of a clause are merged and the tautologies dropped, since a clause
    # watching the same symbol twice would never become unit
    local cnf_clauses = Expression[];
    for c in conjuncts(to_conjunctive_normal_form(s))
        local literals = unique(disjuncts(c));
        if (!any(Expression("~", l) in literals for l in literals))
            push!(cnf_clauses, associate("|", Tuple(literals)));
        end
    end
    local clauses = TwoWLClauseDatabase(cnf_clauses);
    local symbols = Set{Expression}(proposition_symbols(s));
    local scores = Dict{Expression, Float64}();
    local G = ImplicationGraph();
    local model = Dict();
    local dl::Int64 = 0;
    local conflicts::Int64 = 0;
    local restarts::Int64 = 1;
    local sum_lbd::Int64 = 0;
    local queue_lbd = Int64[];
    while (true)
        if (unit_propagation(clauses, symbols, model, G, dl))
            if (dl == 0)
                return false;
            end
            conflicts = conflicts + 1;
            local learn, lbd;
            dl, learn, lbd = conflict_analysis(G, dl);
            push!(queue_lbd, lbd);
            sum_lbd = sum_lbd + lbd;
            backjump(symbols, model, G, dl);
            add_clause!(clauses, learn, model);
            for l in disjuncts(learn)
                scores[l] = get(scores, l, 0.0) + 1;
            end
            for l in keys(scores)
                scores[l] = scores[l] * vsids_decay;
            end
            if (restart_strategy(conflicts, restarts, queue_lbd, sum_lbd))
                backjump(symbols, model, G, 0);
                dl = 0;
                empty!(queue_lbd);
                restarts = restarts + 1;
            end
        else
            if (length(symbols) == 0)
                return model;
            end
            dl = dl + 1;
            assign_decision_literal(symbols, model, scores, G, dl);
        end
    end
end

"""
    assign_decision_literal(symbols, model, scores, G, dl)

Assign the unassigned symbol with the highest VSIDS score at the decision level dl, with the
value of its literal of higher score, as a decision node of the implication graph G.
"""
function assign_decision_literal(symbols::Set{Expression}, model::Dict, scores::Dict, G::ImplicationGraph, dl::Int64)
    local P = argmax(collect(symbols), s -> symbol_score(scores, s) + negated_score(scores, s));
    local value::Bool = symbol_score(scores, P) >= negated_score(scores, P);
    delete!(symbols, P);
    model[P] = value;
    add_node!(G, P, value, dl);
    nothing;
end

"""
    unit_propagation(clauses, symbols, model, G, dl)

Assign the literals forced by unit clauses of the two watched literals database (extending
the model and the implication graph G) until a fixpoint; return true if a conflict clause is
found and false otherwise.
"""
function unit_propagation(clauses::TwoWLClauseDatabase, symbols::Set{Expression}, model::Dict, G::ImplicationGraph, dl::Int64)
    function check(c::Expression)
        if (length(model) == 0 || get_first_watched(clauses, c) == get_second_watched(clauses, c))
            return true;
        end
        local w1 = inspect_literal(get_first_watched(clauses, c))[1];
        if (haskey(model, w1))
            return c in (model[w1] ? get_neg_watched(clauses, w1) : get_pos_watched(clauses, w1));
        end
        local w2 = inspect_literal(get_second_watched(clauses, c))[1];
        if (haskey(model, w2))
            return c in (model[w2] ? get_neg_watched(clauses, w2) : get_pos_watched(clauses, w2));
        end
        return false;
    end
    function unit_clause(c::Expression, watching::Expression)
        local w, p = inspect_literal(watching);
        add_node!(G, w, p, dl);
        for symbol in proposition_symbols(c)
            if (symbol != w)
                add_edge!(G, symbol, w, c);
            end
        end
        delete!(symbols, w);
        model[w] = p;
        nothing;
    end
    while (true)
        local bcp::Bool = false;
        for c in clauses.clauses
            if (!check(c))
                continue;
            end
            # a clause needs a visit only when one of its two watched literals is false, since
            # until then no more than n - 2 of its literals can be false
            local first_watched = pl_true(get_first_watched(clauses, c), model=model);
            local second_watched = pl_true(get_second_watched(clauses, c), model=model);
            if (first_watched === nothing && get_first_watched(clauses, c) == get_second_watched(clauses, c))
                unit_clause(c, get_first_watched(clauses, c));
                bcp = true;
                break;
            elseif (first_watched === false && second_watched !== true)
                if (update_second_watched!(clauses, c, model))
                    bcp = true;
                elseif (second_watched === nothing)
                    # the only literal not false is the other watched one, which is free
                    unit_clause(c, get_second_watched(clauses, c));
                    bcp = true;
                    break;
                else
                    # all the literals are false: c is a conflict clause
                    for symbol in proposition_symbols(c)
                        add_edge!(G, symbol, "K", c);
                    end
                    return true;
                end
            elseif (second_watched === false && first_watched !== true)
                if (update_first_watched!(clauses, c, model))
                    bcp = true;
                elseif (first_watched === nothing)
                    unit_clause(c, get_first_watched(clauses, c));
                    bcp = true;
                    break;
                else
                    for symbol in proposition_symbols(c)
                        add_edge!(G, symbol, "K", c);
                    end
                    return true;
                end
            end
        end
        if (!bcp)
            return false;
        end
    end
end

"""
    conflict_analysis(G, dl)

Analyse the conflict of the implication graph G at the decision level dl with the first UIP
scheme: resolve the conflict clause with the antecedents of its literals implied after the
first unique implication point, and return the tuple (backjump_level, learnt_clause, lbd),
where lbd is the literal block distance (the number of decision levels) of the learnt clause.
"""
function conflict_analysis(G::ImplicationGraph, dl::Int64)
    local conflict_clause = first(values(G.predecessors["K"]));
    local P = nothing;
    for (node, (value, level)) in G.nodes
        if (level == dl && length(G.predecessors[node]) == 0)
            P = node;
            break;
        end
    end
    local first_uip = immediate_dominator(G, P, "K");
    remove_node!(G, "K");
    local conflict_side = descendants(G, first_uip);
    while (true)
        local levels = [G.nodes[l][2] for l in proposition_symbols(conflict_clause)];
        if (count(==(dl), levels) == 1 && first_uip in proposition_symbols(conflict_clause))
            return ((length(levels) == 1) ? 0 : sort(levels, rev=true)[2]), conflict_clause, length(Set(levels));
        end
        for l in intersect(Set(proposition_symbols(conflict_clause)), conflict_side)
            local antecedent = first(values(G.predecessors[l]));
            conflict_clause = pl_binary_resolution(conflict_clause, antecedent);
            levels = [G.nodes[l][2] for l in proposition_symbols(conflict_clause)];
            if (count(==(dl), levels) == 1 && first_uip in proposition_symbols(conflict_clause))
                return ((length(levels) == 1) ? 0 : sort(levels, rev=true)[2]), conflict_clause, length(Set(levels));
            end
        end
    end
end

"""
    pl_binary_resolution(c_i, c_j)

Resolve the two clauses on their complementary pairs of literals and return the resolvent.
"""
function pl_binary_resolution(c_i::Expression, c_j::Expression)
    for d_i in disjuncts(c_i)
        for d_j in disjuncts(c_j)
            if (d_i == Expression("~", d_j) || Expression("~", d_i) == d_j)
                return pl_binary_resolution(associate("|", Tuple(removeall(disjuncts(c_i), d_i))),
                                            associate("|", Tuple(removeall(disjuncts(c_j), d_j))));
            end
        end
    end
    return associate("|", Tuple(d for d in unique(vcat(disjuncts(c_i), disjuncts(c_j))) if (d != Expression("FALSE"))));
end

"""
    backjump(symbols, model, G, dl)

Undo the assignments made above the decision level dl, which become unassigned again.
"""
function backjump(symbols::Set{Expression}, model::Dict, G::ImplicationGraph, dl::Int64)
    local delete = [node for (node, (value, level)) in G.nodes if (level > dl)];
    for node in delete
        remove_node!(G, node);
        delete!(model, node);
        push!(symbols, node);
    end
    nothing;
end

"""
    walksat(clauses; p=0.5, max_flips=10000, rng=RandomDeviceInstance)

Apply the WalkSAT algorithm (Fig. 7.18) to the given 'clauses', with the random choices made
by 'rng'. walksat() will return a model that satisfies the clauses if possible and returns
'nothing' on failure.
"""
function walksat(clauses::Array{Expression, 1}; p::Float64=0.5, max_flips::Int64=10000, rng::AbstractRNG=RandomDeviceInstance)
    local symbols::Set{Expression} = Set{Expression}(reduce(vcat,
                                                            collect(collect(symbol for symbol in proposition_symbols(clause))
                                                                    for clause in clauses); init=Expression[]));
    local model::Dict{Expression, Bool} = Dict(collect(Pair(symbol, rand(rng, [true, false]))
                                                        for symbol in symbols));
    for i in 1:max_flips
        satisfied = Array{Expression, 1}();
        unsatisfied = Array{Expression, 1}();
        for clause in clauses
            push!(if_(pl_true(clause, model=model), satisfied, unsatisfied), clause);
        end
        if (length(unsatisfied) == 0)
            return model;
        end
        clause = rand(rng, unsatisfied);
        # a false clause without symbols (e.g., FALSE) is made true by no flip
        if (isempty(proposition_symbols(clause)))
            return nothing;
        end
        if (p > rand(rng))
            symbol = rand(rng, proposition_symbols(clause));
        else
            symbol = argmax(proposition_symbols(clause),
                            (function(e)
                                model[e] = !model[e];
                                count = length((collect(c for c in clauses if (pl_true(c, model=model)))));
                                model[e] = !model[e];
                                return count;
                            end));
        end
        model[symbol] = !model[symbol];
    end
    nothing;
end

#=

    HybridWumpusAgentProgram is the hybrid agent for the wumpus world of 'dimrow' x 'dimrow' squares

    (Fig. 7.20): it keeps a WumpusKnowledgeBase, deduces from it where it is, which squares are

    safe and which may hold the wumpus, and plans its routes by A* search on the safe squares.

    Its position is the tuple (x, y, orientation), with the orientation "UP", "DOWN", "LEFT" or

    "RIGHT", and its percepts are vectors of names, as given by WumpusEnvironment.

=#
mutable struct HybridWumpusAgentProgram <: AgentProgram
    isTracing::Bool
    kb::AbstractKnowledgeBase
    t::Int64
    plan::Vector{String}
    current_position::Tuple{Int64, Int64, String}
    dimrow::Int64

    function HybridWumpusAgentProgram(dimrow::Int64=4; trace::Bool=false)
        return new(trace, WumpusKnowledgeBase(dimrow), 0, String[], (1, 1, "RIGHT"), dimrow);
    end
end

"""
    plan_route(current, goals, allowed, dimrow)

Return the actions that lead from the position 'current' to one of the 'goals' ((x, y) squares,
or (x, y, orientation) positions) moving only through the 'allowed' squares, found by A*
search; return an empty array if there is no such route.
"""
function plan_route(current::Tuple, goals::AbstractVector, allowed::AbstractVector, dimrow::Int64)
    if (isempty(goals))
        return String[];
    end
    local node = astar_search(PlanRoute(current, goals, allowed, dimrow));
    return (node === nothing) ? String[] : String[a for a in solution(node)];
end

"""
    plan_shot(current, goals, allowed, dimrow)

Return the actions that lead from 'current' through the 'allowed' squares to a position that
faces one of the squares 'goals' where the wumpus may be, followed by "Shoot".
"""
function plan_shot(current::Tuple, goals::AbstractVector, allowed::AbstractVector, dimrow::Int64)
    local shooting_positions = Set{Tuple{Int64, Int64, String}}();
    for (x, y) in goals
        for i in 1:dimrow
            (i < x) && push!(shooting_positions, (i, y, "RIGHT"));
            (i > x) && push!(shooting_positions, (i, y, "LEFT"));
            (i < y) && push!(shooting_positions, (x, i, "UP"));
            (i > y) && push!(shooting_positions, (x, i, "DOWN"));
        end
    end
    # the agent cannot shoot from a square where the wumpus may be
    filter!(p -> !((p[1], p[2]) in goals), shooting_positions);
    local route = plan_route(current, collect(shooting_positions), allowed, dimrow);
    if (isempty(route) && !(current in shooting_positions))
        return String[];
    end
    return vcat(route, "Shoot");
end

function wumpus_action_sentence(action::String, t::Int64)
    return Dict("Forward"=>move_forward, "Shoot"=>shoot, "TurnLeft"=>turn_left, "TurnRight"=>turn_right,
                "Grab"=>(t -> Expression("Grab", Expression(string(t)))),
                "Climb"=>(t -> Expression("Climb", Expression(string(t)))))[action](t);
end

function execute(ap::HybridWumpusAgentProgram, percept::AbstractVector)
    local kb = ap.kb;
    local t = ap.t;
    local n = ap.dimrow;
    local squares = [(i, j) for i in 1:n for j in 1:n];
    make_percept_sentence(kb, percept, t);
    add_temporal_sentences(kb, t);
    local here = findfirst(s -> ask_if_true(kb, location(s[1], s[2], t)), squares);
    if (!(here === nothing))
        local x, y = squares[here];
        for (sentence, orientation) in ((facing_north, "UP"), (facing_south, "DOWN"), (facing_west, "LEFT"), (facing_east, "RIGHT"))
            if (ask_if_true(kb, sentence(t)))
                ap.current_position = (x, y, orientation);
                break;
            end
        end
    end
    local safe = [s for s in squares if ask_if_true(kb, ok_to_move(s[1], s[2], t))];
    if (ask_if_true(kb, percept_glitter(t)))
        ap.plan = vcat("Grab", plan_route(ap.current_position, [(1, 1)], safe, n), "Climb");
    end
    if (isempty(ap.plan))
        local unvisited = [s for s in squares if !any(ask_if_true(kb, location(s[1], s[2], k)) for k in 0:t)];
        ap.plan = plan_route(ap.current_position, [s for s in unvisited if (s in safe)], safe, n);
    end
    if (isempty(ap.plan) && ask_if_true(kb, have_arrow(t)))
        local possible_wumpus = [s for s in squares if !ask_if_true(kb, logic_not(wumpus(s[1], s[2])))];
        ap.plan = plan_shot(ap.current_position, possible_wumpus, safe, n);
    end
    if (isempty(ap.plan))
        local not_unsafe = [s for s in squares if !ask_if_true(kb, logic_not(ok_to_move(s[1], s[2], t)))];
        ap.plan = plan_route(ap.current_position, not_unsafe, safe, n);
    end
    if (isempty(ap.plan))
        ap.plan = vcat(plan_route(ap.current_position, [(1, 1)], safe, n), "Climb");
    end
    local action = popfirst!(ap.plan);
    make_action_sentence(kb, wumpus_action_sentence(action, t), t);
    ap.t = t + 1;
    if (ap.isTracing)
        @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(percept), action);
    end
    return action;
end

#=

    A hybrid wumpus agent with a 1-CNF belief state (Exercise 7.35).

=#

"""
    wumpus_neighbours(square, dimrow)

Return the squares next to 'square' in a 'dimrow' x 'dimrow' cave.
"""
function wumpus_neighbours(square::Tuple{Int64, Int64}, dimrow::Int64)
    local x, y = square;
    return [(a, b) for (a, b) in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            if (1 <= a <= dimrow && 1 <= b <= dimrow)];
end

"""
    wumpus_models(dimrow, literals)

Return the models of a conjunction of literals over P(x, y), W(x, y), B(x, y) and S(x, y)
together with the atemporal wumpus physics (B(x, y) iff a pit is next to [x, y], S(x, y) iff
the wumpus is next to it, exactly one wumpus), by model checking on the symbols that the
literals constrain; 'literals' maps each symbol to its value. Return the tuple (pits,
pit_models, wumpus_squares): pit_models lists the consistent truth values of the pits in the
squares listed in pits (the unknown pits next to a breeze), every other pit being false if a
literal says so and unconstrained otherwise, and wumpus_squares are the squares where the
wumpus can be. Throw an ArgumentError if the literals are inconsistent.
"""
function wumpus_models(dimrow::Int64, literals::Dict)
    local squares = [(x, y) for x in 1:dimrow for y in 1:dimrow];
    local known = Dict{Tuple{Int64, Int64}, Bool}(s=>literals[pit(s...)] for s in squares if haskey(literals, pit(s...)));
    local breezes = [(s, literals[breeze(s...)]) for s in squares if haskey(literals, breeze(s...))];
    for (s, b) in breezes
        if (!b)
            for n in wumpus_neighbours(s, dimrow)
                if (get(known, n, false))
                    throw(ArgumentError("wumpus_models(): inconsistent literals"));
                end
                known[n] = false;
            end
        end
    end
    local constraints = [wumpus_neighbours(s, dimrow) for (s, b) in breezes if b];
    local pits = sort(unique([n for c in constraints for n in c if !haskey(known, n)]));
    local pit_models = Vector{Vector{Bool}}();
    for bits in 0:(2^length(pits) - 1)
        local values = [((bits >> (i - 1)) & 1) == 0 for i in 1:length(pits)];
        local model = merge(known, Dict(zip(pits, values)));
        if (all(any(get(model, n, false) for n in c) for c in constraints))
            push!(pit_models, values);
        end
    end
    local wumpus_squares = [s for s in squares if (get(literals, wumpus(s...), nothing) !== false &&
                            all(get(literals, wumpus(t...), nothing) !== true for t in squares if t != s))];
    for s in squares
        if (haskey(literals, stench(s...)))
            wumpus_squares = [w for w in wumpus_squares if ((w in wumpus_neighbours(s, dimrow)) == literals[stench(s...)])];
        end
    end
    if (isempty(pit_models) || isempty(wumpus_squares))
        throw(ArgumentError("wumpus_models(): inconsistent literals"));
    end
    return pits, pit_models, wumpus_squares;
end

"""
    wumpus_entailed_literals(dimrow, literals)

Return the literals over P(x, y) and W(x, y) that a conjunction of literals over P, W, B and S
entails together with the wumpus physics (section 7.7.3), i.e., the 1-CNF belief state that
follows from them, as a Dict from the symbols to their values.
"""
function wumpus_entailed_literals(dimrow::Int64, literals::Dict)
    local pits, pit_models, wumpus_squares = wumpus_models(dimrow, literals);
    local result = Dict{Expression, Bool}(s=>v for (s, v) in literals if (s.operator == "P"));
    for x in 1:dimrow, y in 1:dimrow
        if (get(literals, breeze(x, y), nothing) === false)
            for n in wumpus_neighbours((x, y), dimrow)
                result[pit(n...)] = false;
            end
        end
    end
    for (i, s) in enumerate(pits)
        local values = unique(m[i] for m in pit_models);
        if (length(values) == 1)
            result[pit(s...)] = values[1];
        end
    end
    for x in 1:dimrow, y in 1:dimrow
        if (!((x, y) in wumpus_squares))
            result[wumpus(x, y)] = false;
        elseif (length(wumpus_squares) == 1)
            result[wumpus(x, y)] = true;
        end
    end
    return result;
end

#=

    AbstractOneCNFWumpusAgentProgram is the supertype of the hybrid wumpus agents whose belief

    state is in 1-CNF; they share the fields of OneCNFWumpusAgentProgram and differ in

    choose_risk().

=#
abstract type AbstractOneCNFWumpusAgentProgram <: AgentProgram end;

#=

    OneCNFWumpusAgentProgram is a hybrid wumpus agent (Fig. 7.20) for the WumpusEnvironment whose

    belief state is in 1-CNF (Exercise 7.35), a conjunction of literals over the pits P(x, y) and

    the wumpus W(x, y): after each percept the agent keeps exactly the literals that the old belief

    state, the percept and the wumpus physics entail (wumpus_entailed_literals()). Such a belief

    state cannot hold a disjunction like P(3, 1) | P(2, 2); with extra_symbols=true the agent also

    keeps the literals B(x, y) and S(x, y) of what it perceived, which stand for the disjunctions of

    the physics, and then knows everything that the full knowledge base entails. The agent knows

    where it is by dead reckoning, grabs the gold when it sees it, explores the unvisited squares it

    proves safe, otherwise takes a risk on an unvisited square next to a visited one that it cannot

    prove unsafe (chosen by choose_risk()), and otherwise climbs out of the cave; it never shoots.

    It records what it perceived in each square in observations, and the squares it took risks on

    (with the candidates) in risks.

=#
mutable struct OneCNFWumpusAgentProgram <: AbstractOneCNFWumpusAgentProgram
    dimrow::Int64
    extra_symbols::Bool
    belief::Dict{Expression, Bool}
    location::Tuple{Int64, Int64}
    heading::Int64                      # the index of the heading in WUMPUS_HEADINGS
    visited::Set{Tuple{Int64, Int64}}
    observations::Dict{Tuple{Int64, Int64}, Tuple{Bool, Bool}}
    risks::Vector{Any}
    plan::Vector{String}

    function OneCNFWumpusAgentProgram(dimrow::Int64=4; extra_symbols::Bool=false)
        return new(dimrow, extra_symbols, Dict{Expression, Bool}(), (1, 1), 1, Set([(1, 1)]),
                    Dict{Tuple{Int64, Int64}, Tuple{Bool, Bool}}(), [], String[]);
    end
end

# east, north, west and south, in the order of turn_heading(): TurnLeft moves forward in it
const WUMPUS_HEADINGS = [(1, 0), (0, 1), (-1, 0), (0, -1)];

cave_squares(ap::AbstractOneCNFWumpusAgentProgram) = [(x, y) for x in 1:ap.dimrow for y in 1:ap.dimrow];

"""
    safe(ap::AbstractOneCNFWumpusAgentProgram, square)

Return true if the belief state entails that 'square' has no pit and no wumpus.
"""
safe(ap::AbstractOneCNFWumpusAgentProgram, square::Tuple{Int64, Int64}) =
    (get(ap.belief, pit(square...), nothing) === false) && (get(ap.belief, wumpus(square...), nothing) === false);

"""
    unsafe(ap::AbstractOneCNFWumpusAgentProgram, square)

Return true if the belief state entails a pit or the wumpus in 'square'.
"""
unsafe(ap::AbstractOneCNFWumpusAgentProgram, square::Tuple{Int64, Int64}) =
    (get(ap.belief, pit(square...), nothing) === true) || (get(ap.belief, wumpus(square...), nothing) === true);

"""
    tell(ap::AbstractOneCNFWumpusAgentProgram, percept)

Update the belief state with the percept (a vector of names, as given by WumpusEnvironment) of
the current square, and return true if it holds "Glitter".
"""
function tell(ap::AbstractOneCNFWumpusAgentProgram, percept::AbstractVector)
    local b, s = ("Breeze" in percept), ("Stench" in percept);
    local literals = Dict{Expression, Bool}(ap.belief);
    merge!(literals, Dict(breeze(ap.location...)=>b, stench(ap.location...)=>s,
                            pit(ap.location...)=>false, wumpus(ap.location...)=>false));
    try
        ap.belief = wumpus_entailed_literals(ap.dimrow, literals);
    catch err
        # the percepts contradict the physics, e.g., the agent is not where it believes to be
        (err isa ArgumentError) || rethrow();
        return false;
    end
    ap.observations[ap.location] = (b, s);
    if (ap.extra_symbols)
        merge!(ap.belief, Dict(k=>v for (k, v) in literals if (k.operator in ("B", "S"))));
    end
    return ("Glitter" in percept);
end

"""
    route(ap::AbstractOneCNFWumpusAgentProgram, goals, allowed)

Return the "TurnLeft", "TurnRight" and "Forward" actions along a shortest path from the current
square to one of the squares 'goals' through the squares 'allowed', or an empty vector.
"""
function route(ap::AbstractOneCNFWumpusAgentProgram, goals, allowed)
    local frontier = [ap.location];
    local parents = Dict{Tuple{Int64, Int64}, Any}(ap.location=>nothing);
    while (!isempty(frontier))
        local square = popfirst!(frontier);
        if (square in goals)
            local path = Tuple{Int64, Int64}[];
            while (square != ap.location)
                pushfirst!(path, square);
                square = parents[square];
            end
            return actions_along(ap, path);
        end
        for n in wumpus_neighbours(square, ap.dimrow)
            if (!haskey(parents, n) && (n in allowed || n in goals))
                parents[n] = square;
                push!(frontier, n);
            end
        end
    end
    return String[];
end

function actions_along(ap::AbstractOneCNFWumpusAgentProgram, path::AbstractVector)
    local actions = String[];
    local square, heading = ap.location, ap.heading;
    for next in path
        local target = findfirst(==((next[1] - square[1], next[2] - square[2])), WUMPUS_HEADINGS);
        local turns = mod(target - heading, 4);
        append!(actions, (turns < 3) ? fill("TurnLeft", turns) : ["TurnRight"]);
        push!(actions, "Forward");
        square, heading = next, target;
    end
    return actions;
end

"""
    choose_risk(ap::OneCNFWumpusAgentProgram, candidates)

Return the square to risk among the 'candidates', the first one.
"""
choose_risk(ap::OneCNFWumpusAgentProgram, candidates::AbstractVector) = candidates[1];

function execute(ap::AbstractOneCNFWumpusAgentProgram, percept::AbstractVector)
    local glitter = tell(ap, percept);
    local safe_squares = union(Set(s for s in cave_squares(ap) if safe(ap, s)), ap.visited);
    if (glitter)
        ap.plan = vcat("Grab", route(ap, [(1, 1)], safe_squares), "Climb");
    end
    if (isempty(ap.plan))
        ap.plan = route(ap, [s for s in safe_squares if !(s in ap.visited)], safe_squares);
    end
    if (isempty(ap.plan))
        local candidates = [s for s in cave_squares(ap) if (!(s in ap.visited) && !unsafe(ap, s) &&
                            any(n in ap.visited for n in wumpus_neighbours(s, ap.dimrow)))];
        if (!isempty(candidates))
            local target = choose_risk(ap, candidates);
            push!(ap.risks, (target, candidates));
            ap.plan = route(ap, [target], safe_squares);
        end
    end
    if (isempty(ap.plan))
        ap.plan = vcat(route(ap, [(1, 1)], safe_squares), "Climb");
    end
    local action = popfirst!(ap.plan);
    if (action == "Forward")
        local dx, dy = WUMPUS_HEADINGS[ap.heading];
        local x, y = ap.location[1] + dx, ap.location[2] + dy;
        if (1 <= x <= ap.dimrow && 1 <= y <= ap.dimrow)
            ap.location = (x, y);
            push!(ap.visited, ap.location);
        end
    elseif (action == "TurnLeft")
        ap.heading = mod1(ap.heading + 1, 4);
    elseif (action == "TurnRight")
        ap.heading = mod1(ap.heading - 1, 4);
    end
    return action;
end

function translate_to_sat(initial, transition::Dict, goal, time::Int64, state_dict::Dict, action_dict::Dict)
    local clauses::Array{Expression, 1} = Array{Expression, 1}();
    local states::AbstractVector = collect(keys(transition));
    local state_count_iterator = Base.Iterators.countfrom();
    local state_number::Int64 = -1;
    for state in states
        for t in 0:time
            state_number = iterate(state_count_iterator, state_number)[2];
            state_dict[(state, t)] = Expression(@sprintf("State_%lli", state_number));
        end
    end
    push!(clauses, state_dict[(initial, 0)]);
    if (goal isa Function)
        # any state where the goal test holds is a goal state
        push!(clauses, associate("|", Tuple(state_dict[(state, time)] for state in states if (goal(state)))));
    else
        push!(clauses, state_dict[(goal, time)]);
    end
    local transition_count_iterator = Base.Iterators.countfrom();
    local transition_number = -1;
    for state in states
        for action in keys(transition[state])
            state_val_key = transition[state][action];
            for t in 0:(time - 1)
                transition_number = iterate(transition_count_iterator, transition_number)[2];
                action_dict[(state, action, t)] = Expression(@sprintf("Transition_%lli", transition_number));
                push!(clauses, Expression("==>", action_dict[(state, action, t)], state_dict[(state, t)]));
                push!(clauses, Expression("==>", action_dict[(state, action, t)], state_dict[(state_val_key, (t + 1))]));
            end
        end
    end
    for t in 0:time
        push!(clauses, associate("|", Tuple((collect(state_dict[(state, t)] for state in states)...,))));
        for (i, state) in enumerate(states)
            for state_val_key in states[(i+1):end]
                push!(clauses, Expression("|",
                                            Expression("~", state_dict[(state, t)]),
                                            Expression("~", state_dict[(state_val_key, t)])));
            end
        end
    end
    for t in 0:(time - 1)
        local transitions_t::AbstractVector = collect(transition_t for transition_t in keys(action_dict) if (transition_t[3] == t));
        push!(clauses, associate("|", Tuple((collect(action_dict[transition_t] for transition_t in transitions_t)...,))));
        for (i, transition_t) in enumerate(transitions_t)
            for transition_t_alternative in transitions_t[(i + 1):end]
                push!(clauses, Expression("|",
                                            Expression("~", action_dict[transition_t]),
                                            Expression("~", action_dict[transition_t_alternative])));
            end
        end
    end
    return associate("&", Tuple((clauses...,)));
end

function extract_solution(model::Dict, action_dict::Dict)
    # Collect transitions that are true in the SAT 'model' solution.
    local transitions::AbstractVector = collect(transition for transition in keys(action_dict) if (model[action_dict[transition]]));
    sort!(transitions, lt=(function(t1, t2)
                                return isless(t1[3], t2[3]);
                            end));
    return collect(action for (state, action, time) in transitions);
end

"""
    sat_plan(initial, transition, goal, t_max)

Apply the SATPlan algorithm (Fig. 7.22) to the given planning problem, returning a solution or 'nothing'
when the algorithm fails. The planning problem is converted to conjunctive normal form logic sentence in
order to be solved as a satisfication problem.

The 'initial' and 'goal' states should have the same type, or 'goal' is a goal test function
of a state.
"""
function sat_plan(initial, transition::Dict, goal, t_max::Int64; sat_solver::Function=dpll_satisfiable)
    local states::Dict = Dict();
    local actions::Dict = Dict();
    for t in 0:t_max
        empty!(states);
        empty!(actions);
        local cnf::Expression = translate_to_sat(initial, transition, goal, t, states, actions);
        local model = sat_solver(cnf);
        if (model != false)
            return extract_solution(model, actions);
        end
    end
    nothing;
end

function is_logic_symbol(s::String)
    if (length(s) == 0)
        return false;
    else
        return isletter(s[1]);
    end
end

function is_logic_variable_symbol(s::String)
    return (is_logic_symbol(s) && islowercase(s[1]));
end

function is_logic_variable(e::Expression)
    return ((length(e.arguments) == 0) && islowercase(e.operator[1]))
end

"""
    is_logic_proposition_symbol(s)

Return if the given 's' is an initial uppercase String that is not 'TRUE' or 'FALSE'.
"""
function is_logic_proposition_symbol(s::String)
    return (is_logic_symbol(s) && isuppercase(s[1]) && (s != "TRUE") && (s != "FALSE"));
end

#=

    The Python implementation of expr() uses of eval() and overloaded binary/unary infix
    operators to evaluate a String as an Expression.

    This Julia implementation of expr() parses the given String into an expression tree of
    tokens, before returning the parsed Expression.

    Consecutive operators should be delimited with with a space or parentheses.

=#

"""
    expr(s::String)

Parse the given String as an Expression and return the parsed Expression.
"""
function expr(s::String)
    local tokens::AbstractVector = identify_tokens(s);
    tokens = parenthesize_by_precedence(tokens);
    tokens = parenthesize_tokens(tokens);
    tokens = parenthesize_arguments(tokens);
    local root_node::ExpressionNode = construct_expression_tree(tokens);
    root_node = prune_nodes(root_node);
    return evaluate_expression_tree(root_node);
end

function expr(e::Expression)
    return e;
end

function subexpressions(e::Expression)
    local answer::AbstractVector = [e];
    for arg in e.arguments
        answer = vcat(answer, subexpressions(arg));
    end
    return answer;
end

function subexpressions(e::Int)
    local answer::AbstractVector = [Expression(string(e))];
    return answer;
end


function variables(e::Expression)
    return Set(x for x in subexpressions(e) if is_logic_variable(x));
end

function proposition_symbols(e::Expression)
    if (is_logic_proposition_symbol(e.operator))
        return [e];
    else
        symbols::Set{Expression} = Set{Expression}();
        for argument in e.arguments
            argument_symbols = proposition_symbols(argument);
            for symbol in argument_symbols
                push!(symbols, symbol);
            end
        end
        return collect(symbols);
    end
end

function is_logic_definite_clause(e::Expression)
    if (is_logic_symbol(e.operator))
        return true;
    elseif (e.operator == "==>")
        antecedent, consequent = e.arguments;
        return (is_logic_symbol(consequent.operator) &&
                all(collect(is_logic_symbol(arg.operator) for arg in conjuncts(antecedent))));
    else
        return false;
    end
end

function parse_logic_definite_clause(e::Expression)
    if (!is_logic_definite_clause(e))
        error("parse_logic_definite_clause: The expression given is not a definite clause!");
    else
        if (is_logic_symbol(e.operator))
            return Array{Expression, 1}([]), e;
        else
            antecedent, consequent = e.arguments;
            return conjuncts(antecedent), consequent;
        end
    end
end

"""
    tt_entails(kb::Expression, alpha::Expression)

Use the truth-table enumeration algorithm (Fig. 7.10) on the sentence 'alpha'
and a conjunction of clauses 'kb'. Return true or false based on whether 'kb' entails
'alpha'.
"""
function tt_entails(kb::Expression, alpha::Expression)
    if (length(variables(alpha)) != 0)
        error("tt_entails(): Found logic variables in 'alpha' Expression!");
    end
    return tt_check_all(kb, alpha, proposition_symbols(Expression("&", kb, alpha)), Dict());
end

function tt_check_all(kb::Expression, alpha::Expression, symbols::AbstractVector, model::Dict)
    if (length(symbols) == 0)
        eval_kb = pl_true(kb, model=model)
        if (typeof(eval_kb) <: Nothing)
            return true;
        elseif (eval_kb == false)
            return true;
        else
            result = pl_true(alpha, model=model);
            if (typeof(result) <: Bool)
                return result;
            else
                error("tt_check_all(): pl_true() returned an unexpected ", typeof(result), " type!");
            end
        end
    else
        P = symbols[1];
        rest::AbstractVector = symbols[2:end];
        return (tt_check_all(kb, alpha, rest, extend(model, P, true)) &&
                tt_check_all(kb, alpha, rest, extend(model, P, false)));
    end
end

function tt_true(alpha::Expression)
    return tt_entails(Expression("TRUE"), alpha);
end

function tt_true(alpha::String)
    return tt_entails(Expression("TRUE"), expr(alpha));
end

function pl_true(e::Expression; model::Dict=Dict())
    if (e == Expression("TRUE"))
        return true;
    elseif (e == Expression("FALSE"))
        return false;
    elseif (is_logic_proposition_symbol(e.operator))
        return get(model, e, nothing);
    elseif (e.operator == "~")
        subexpression = pl_true(e.arguments[1], model=model);
        if (typeof(subexpression) <: Nothing)
            return nothing;
        else
            return !subexpression;
        end
    elseif (e.operator == "|")
        result = false;
        for argument in e.arguments
            subexpression = pl_true(argument, model=model);
            if (subexpression == true)
                return true;
            end
            if (typeof(subexpression) <: Nothing)
                result = nothing;
            end
        end
        return result;
    elseif (e.operator == "&")
        result = true;
        for argument in e.arguments
            subexpression = pl_true(argument, model=model);
            if (subexpression == false)
                return false;
            end
            if (typeof(subexpression) <: Nothing)
                result = nothing;
            end
        end
        return result;
    end
    local p::Expression;
    local q::Expression;
    if (length(e.arguments) == 2)
        p, q = e.arguments;
    else
        error("PropositionalLogicError: Expected 2 arguments in expression ", repr(e),
                " got ", length(e.arguments), " arguments!");
    end
    if (e.operator == "==>")
        return pl_true(Expression("|", Expression("~", p), q), model=model);
    elseif (e.operator == "<==")
        return pl_true(Expression("|", p, Expression("~", q)), model=model);
    end;
    p_t = pl_true(p, model=model);
    if (typeof(p_t) <: Nothing)
        return nothing;
    end
    q_t = pl_true(q, model=model);
    if (typeof(q_t) <: Nothing)
        return nothing;
    end
    if (e.operator == "<=>")
        return p_t == q_t;
    elseif (e.operator == "^")
        return p_t != q_t;
    else
        error("PropositionalLogicError: Illegal operator detected in expression ", repr(e), "!")
    end
end

"""
    eliminate_implications(e)

Eliminate any implications in the given Expression by using the definition of biconditional introduction,
material implication, and converse implication with De Morgan's Laws and return the modified Expression.
"""
function eliminate_implications(e::Expression)
    if ((length(e.arguments) == 0) || is_logic_symbol(e.operator))
        return e;
    end
    local arguments = map(eliminate_implications, e.arguments);
    local a::Expression = first(arguments);
    local b::Expression = last(arguments);
    if (e.operator == "==>")
        return Expression("|", b, Expression("~", a));
    elseif (e.operator == "<==")
        return Expression("|", a, Expression("~", b));
    elseif (e.operator == "<=>")
        return Expression("&", Expression("|", a, Expression("~", b)), Expression("|", b, Expression("~", a)));
    elseif (e.operator == "^")
        if (length(arguments) != 2)
            #If the length of 'arguments' is 1, last(arguments)
            #gives us the same Expression for 'b' as 'a'.
            error("EliminateImplicationsError: XOR should be applied to 2 arguments, found ",
                length(arguments), " arguments!");
        end
        return Expression("|", Expression("&", a, Expression("~", b)), Expression("&", Expression("~", a), b));
    else
        if (!(e.operator in ("&", "|", "~")))
            error("EliminateImplicationsError: Found an unexpected operator '", e.operator, "'!");
        end
        return Expression(e.operator, arguments...,);
    end
end

function move_not_inwards_negate_argument(e::Expression)
    return move_not_inwards(Expression("~", e));
end

"""
    move_not_inwards(e)

Apply De Morgan's laws to the given Expression and return the modified Expression.
"""
function move_not_inwards(e::Expression)
    if (e.operator == "~")
        local a::Expression = e.arguments[1];
        if (a.operator == "~")
            return move_not_inwards(a.arguments[1]);
        elseif (a.operator == "&")
            return associate("|", map(move_not_inwards_negate_argument, a.arguments));
        elseif (a.operator == "|")
            return associate("&", map(move_not_inwards_negate_argument, a.arguments));
        else
            return e;
        end
    elseif (is_logic_symbol(e.operator) || (length(e.arguments) == 0))
        return e;
    else
        return Expression(e.operator, map(move_not_inwards, e.arguments)...,);
    end
end

function distribute_and_over_or(e::Expression)
    if (e.operator == "|")
        local a::Expression = associate("|", e.arguments);
        if (a.operator != "|")
            return distribute_and_over_or(a);
        elseif (length(a.arguments) == 0)
            return Expression("FALSE");
        elseif (length(a.arguments) == 1)
            return distribute_and_over_or(a.arguments[1]);
        end
        conjunction = findfirst((function(arg)
                            return (arg.operator == "&");
                        end), a.arguments);
        if (conjunction === nothing)  #(&) operator was not found in a.arguments
            return a;
        else
            conjunction = a.arguments[conjunction];
        end
        others = Tuple((collect(a for a in a.arguments if (!(a == conjunction)))...,));
        rest = associate("|", others);
        return associate("&", Tuple((collect(distribute_and_over_or(Expression("|", conjunction_arg, rest))
                                    for conjunction_arg in conjunction.arguments)...,)));
    elseif (e.operator == "&")
        return associate("&", map(distribute_and_over_or, e.arguments));
    else
        return e;
    end
end

function expand_prefix_nary_expression(operator::String, arguments::AbstractVector)
    if (length(arguments) == 1)
        return arguments[1];
    else
        current = first(arguments);
        rest = arguments[2:end];
        return Expression(operator, current, expand_prefix_nary_expression(operator, rest));
    end
end

function associate(operator::String, arguments::Tuple)
    dissociated_arguments = dissociate(operator, arguments);
    if (length(dissociated_arguments) == 0)
        if (operator == "&")
            return Expression("TRUE");
        elseif (operator == "|")
            return Expression("FALSE");
        elseif (operator == "+")
            return Expression("0");
        elseif (operator == "*")
            return Expression("1");
        else
            error("AssociateError: Found unexpected operator '", operator, "'!");
        end
    elseif (length(dissociated_arguments) == 1)
        return dissociated_arguments[1];
    else
        return Expression(operator, Tuple((dissociated_arguments...,)));
    end
end

function dissociate_collect(operator::String, arguments::Tuple{Vararg{Expression}}, result_array::AbstractVector)
    for argument in arguments
        if (argument.operator == operator)
            dissociate_collect(operator, argument.arguments, result_array);
        else
            push!(result_array, argument);
        end
    end
    nothing;
end

function dissociate(operator::String, arguments::Tuple{Vararg{Expression}})
    local result = Array{Expression, 1}([]);
    dissociate_collect(operator, arguments, result);
    return result;
end

function conjuncts(e::Expression)
    return dissociate("&", (e,));
end

function disjuncts(e::Expression)
    return dissociate("|", (e,));
end

"""
    to_conjunctive_normal_form(s)

Convert the given propositional logical sentence 's' to its equivalent
conjunctive normal form.
"""
function to_conjunctive_normal_form(sentence::Expression)
    return distribute_and_over_or(move_not_inwards(eliminate_implications(sentence)));
end

function to_conjunctive_normal_form(sentence::String)
    return distribute_and_over_or(move_not_inwards(eliminate_implications(expr(sentence))));
end

function pl_resolve(c_i::Expression, c_j::Expression)
    local clauses = Array{Expression, 1}([]);
    for d_i in disjuncts(c_i)
        for d_j in disjuncts(c_j)
            if ((d_i == Expression("~", d_j)) || (Expression("~", d_i) == d_j))
                d_new = Tuple((collect(Set{Expression}(append!(removeall(disjuncts(c_i), d_i), removeall(disjuncts(c_j), d_j))))...,));
                push!(clauses, associate("|", d_new));
            end
        end
    end
    return clauses;
end

"""
    pl_resolution(kb, alpha)

Apply a simple propositional logic resolution algorithm (Fig. 7.12) on the given knowledge base
and propositional logic sentence (query). Return a boolean indicating if the sentence follows
the clauses that exist in the given knowledge base.
"""
function pl_resolution(kb::T, alpha::Expression) where {T <: AbstractKnowledgeBase}
    local clauses::AbstractVector = append!(copy(kb.clauses), conjuncts(to_conjunctive_normal_form(Expression("~", alpha))));
    local new_set = Set{Expression}();
    while (true)
        n = length(clauses);
        pairs = collect((clauses[i], clauses[j]) for i in 1:n for j in i+1:n);
        for (c_i, c_j) in pairs
            local resolvents = pl_resolve(c_i, c_j);
            if (Expression("FALSE") in resolvents)
                return true;
            end
            union!(new_set, Set{Expression}(resolvents));
        end
        if (issubset(new_set, Set{Expression}(clauses)))
            return false;
        end
        for c in new_set
            if (!(c in clauses))
                push!(clauses, c);
            end
        end
    end
end

function occurrence_check(key, x, substitutions::Dict)
    if (key == x)
        return true;
    else
        return false;
    end
end

function occurrence_check(key::Expression, x::T, substitutions::Dict) where {T <: Union{Tuple, Vector}}
    if (key == x)
        return true;
    else
        if (length(collect(true for element in x if (occurrence_check(key, element, substitutions)))) == 0)
            return false;
        else
            return true;
        end
    end
end

function occurrence_check(key::Expression, x::Expression, substitutions::Dict)
    if (key == x)
        return true;
    elseif (is_logic_variable(x) && (x in keys(substitutions)))
        return occurrence_check(key, substitutions[x], substitutions);
    else
        return (occurrence_check(key, x.operator, substitutions) ||
                occurrence_check(key, x.arguments, substitutions));
    end
end

function unify_variable(key::Expression, x::Expression, substitutions::Dict)
    if (key in keys(substitutions))
        return unify(substitutions[key], x, substitutions);
    elseif (x in keys(substitutions))
        return unify(key, substitutions[x], substitutions);
    elseif (occurrence_check(key, x, substitutions))
        return nothing;
    else
        return extend(substitutions, key, x);
    end
end

"""
    unify(e1, e2, substitutions)

Return a dictionary of substitutions that make 'e1' equal to 'e2' using the unification algorithm (Fig. 9.1)
and return 'nothing' on failure.
"""
unify(e1, e2, substitutions::Nothing) = nothing;
unify(e1::Expression, e2::String, substitutions::Dict) = nothing;

function unify(e1::String, e2::String, substitutions::Dict)
    if (e1 == e2)
        return substitutions;
    else
        return nothing;
    end
end

function unify(e1::Expression, e2::Expression, substitutions::Dict)
    if (e1 == e2)
        return substitutions;
    elseif (is_logic_variable(e1))
        return unify_variable(e1, e2, substitutions);
    elseif (is_logic_variable(e2))
        return unify_variable(e2, e1, substitutions);
    else
        return unify(e1.arguments, e2.arguments, unify(e1.operator, e2.operator, substitutions));
    end
end

function unify(a1::S, a2::T, substitutions::Dict) where {S <: Union{Vector, Tuple}, T <: Union{Vector, Tuple}}
    if (a1 == a2)
        return substitutions;
    else
        if (length(a1) == length(a2))
            return unify(a1[2:end], a2[2:end], unify(a1[1], a2[1], substitutions));
        else
            return nothing;
        end
    end
end

"""
    extend(dict, key, val)

Make a copy of the given dict and overwrite any existing value corresponding
to the 'key' as 'val' and return the new dictionary.
"""
function extend(dict::Dict, key, val)
    local new_dict::Dict = copy(dict);
    new_dict[key] = val;
    return new_dict;
end

function substitute(dict::Dict, e)
    if (typeof(e) <: Vector)
        return collect(substitute(dict, element) for element in e);
    elseif (typeof(e) <: Tuple)
        return (collect(substitute(dict, element) for element in e)...,);
    else
        return e;
    end
end

function substitute(dict::Dict, e::Expression)
    if (is_logic_variable_symbol(e.operator))
        return get(dict, e, e);
    else
        return Expression(e.operator, collect(substitute(dict, argument) for argument in e.arguments)...,);
    end
end

# This number is used to generate new variables in standardize_variables().
standardize_variables_counter = [Base.Iterators.countfrom(BigInt(1)), BigInt(-1)];

function standardize_variables(e, counter::AbstractVector; dict::Union{Nothing, Dict}=nothing)
    return e;
end

function standardize_variables(e::Expression, counter::AbstractVector; dict::Union{Nothing, Dict}=nothing)
    if (typeof(dict) <: Nothing)
        dict = Dict();
    end
    if (is_logic_variable_symbol(e.operator))
        if (haskey(dict, e))
            return dict[e]
        else
            counter[2] = iterate(counter[1], counter[2])[2];
            local val::Expression = Expression(@sprintf("v_%s", repr(counter[2])));
            dict[e] = val;
            return val;
        end
    else
        return Expression(e.operator, collect(standardize_variables(argument, counter, dict=dict) for argument in e.arguments)...,);
    end
end

"""
    fol_fc_ask(kb, alpha)

Apply the simple forward-chaining algorithm (Fig. 9.3) to the knowledge base of first-order
definite clauses and the atomic sentence 'alpha': the rules are fired on the known facts until
no new fact is inferred. Return the array of the substitutions that unify 'alpha' with a fact,
known or inferred (empty if there is none). The knowledge base itself is not changed.
"""
function fol_fc_ask(kb::FirstOrderLogicKnowledgeBase, alpha::Expression)
    local rules = [parse_logic_definite_clause(c) for c in kb.clauses if (c.operator == "==>")];
    local facts = Expression[c for c in kb.clauses if (c.operator != "==>")];
    # the substitutions that make each premise equal to some fact
    function premise_substitutions(premises::AbstractVector, theta::Dict)
        if (isempty(premises))
            return [theta];
        end
        local thetas = Dict[];
        for fact in facts
            local theta_prime = unify(substitute(theta, premises[1]), fact, copy(theta));
            if (!(theta_prime === nothing))
                append!(thetas, premise_substitutions(premises[2:end], theta_prime));
            end
        end
        return thetas;
    end
    while (true)
        local new = Expression[];
        for (p, q) in rules
            for theta in premise_substitutions(p, Dict())
                local q_prime = substitute(theta, q);
                if (!any(unify(q_prime, fact, Dict()) !== nothing for fact in vcat(facts, new)))
                    push!(new, q_prime);
                end
            end
        end
        if (isempty(new))
            break;
        end
        append!(facts, new);
    end
    return [phi for phi in (unify(alpha, fact, Dict()) for fact in facts) if (phi !== nothing)];
end

function fol_bc_and(kb::FirstOrderLogicKnowledgeBase, goals::Array{Expression, 1}, theta::Nothing, standardize_variables_counter_ref::AbstractVector)
    return ();
end

function fol_bc_and(kb::FirstOrderLogicKnowledgeBase, goals::Array{Expression, 1}, theta::Dict, standardize_variables_counter_ref::AbstractVector)
    if (length(goals) == 0)
        return (theta,);
    else
        first, rest = goals[1], goals[2:end];
        thetas = ();
        for theta_prime in fol_bc_or(kb, substitute(theta, first), theta, standardize_variables_counter_ref)
            for theta_prime_prime in fol_bc_and(kb, rest, theta_prime, standardize_variables_counter_ref)
                thetas = Tuple((thetas..., theta_prime_prime));
            end
        end
        return thetas;
    end

end

function fol_bc_or(kb::FirstOrderLogicKnowledgeBase, goal::Expression, theta::Dict, standardize_variables_counter_ref::AbstractVector)
    thetas = ();
    for rule in fetch_rules_for_goal(kb, goal)
        lhs, rhs = parse_logic_definite_clause(standardize_variables(rule, standardize_variables_counter_ref));
        for theta_prime in fol_bc_and(kb, lhs, unify(rhs, goal, theta), standardize_variables_counter_ref)
            thetas = Tuple((thetas..., theta_prime));
        end
    end
    return thetas;
end

"""
    fol_bc_ask(kb, query)

Use a simple backward-chaining algorithm (Fig. 9.6) for first-order knowledge bases 
on the given knowledge base and atomic sentence 'query' to return an array of
dictionaries of substitutions.
"""
function fol_bc_ask(kb::FirstOrderLogicKnowledgeBase, query::Expression)
    return fol_bc_or(kb, query, Dict(), standardize_variables_counter);
end

"""
    unify_mm(x, y, substitutions=Dict())

Return a dictionary of substitutions that make 'x' equal to 'y' using the rule-based
unification algorithm of Martelli and Montanari ("An Efficient Unification Algorithm", ACM
Transactions on Programming Languages and Systems 4, 1982) and return 'nothing' on failure.
The substitutions are a set of equations, rewritten by deletion (rule b), orientation (rule
a), term reduction (rule c) and variable elimination (rule d) until none applies.
"""
function unify_mm(x::Expression, y::Expression, substitutions::Dict=Dict())
    local set_eq = extend(substitutions, x, y);
    local s = copy(set_eq);
    while (true)
        local trans::Int64 = 0;
        for (x, y) in set_eq
            if (x == y)
                # x = y is deleted (rule b)
                delete!(s, x);
            elseif (!is_logic_variable(x) && is_logic_variable(y))
                # x is not a variable and y is: rewrite x = y as y = x (rule a)
                if (get(s, y, nothing) === nothing)
                    s[y] = x;
                    delete!(s, x);
                else
                    # y is already mapped, so eliminate it (rule d may apply later)
                    s[x] = vars_elimination(y, s);
                end
            elseif (!is_logic_variable(x) && !is_logic_variable(y))
                # neither is a variable: fail if the root function symbols differ, else
                # apply term reduction (rule c)
                if (x.operator == y.operator && length(x.arguments) == length(y.arguments))
                    term_reduction(x, y, s);
                    delete!(s, x);
                else
                    return nothing;
                end
            else
                # x is a variable and y a term: fail if x occurs in y, else apply variable
                # elimination to y (rule d)
                if (occurrence_check(x, y, s))
                    return nothing;
                end
                s[x] = vars_elimination(y, s);
                if (y == get(s, x, nothing))
                    trans = trans + 1;
                end
            end
        end
        if (trans == length(set_eq))
            # no transformation has been applied: stop with success
            return s;
        end
        set_eq = copy(s);
    end
end

unify_mm(x, y, substitutions::Nothing) = nothing;

"""
    term_reduction(x, y, s)

Replace in 's' the equation F(x_1, ..., x_n) = F(y_1, ..., y_n) by the equations
x_1 = y_1, ..., x_n = y_n (rule c of the Martelli and Montanari unification).
"""
function term_reduction(x::Expression, y::Expression, s::Dict)
    for i in 1:length(x.arguments)
        if (haskey(s, x.arguments[i]))
            s[s[x.arguments[i]]] = y.arguments[i];
        else
            s[x.arguments[i]] = y.arguments[i];
        end
    end
    nothing;
end

"""
    vars_elimination(x, s)

Return 'x' with every variable mapped in 's' replaced by its term (rule d of the Martelli
and Montanari unification).
"""
function vars_elimination(x::Expression, s::Dict)
    if (is_logic_variable(x))
        return get(s, x, x);
    end
    return Expression(x.operator, Tuple(vars_elimination(argument, s) for argument in x.arguments));
end

#=

    First-order resolution (Section 9.5) with factoring, the set of support and unit

    preference strategies, and, for equality, demodulation and paramodulation (Section 9.5.5).

=#

"""
    full_substitute(theta, x)

Apply the substitution theta to x until no bound variable is left (unify may return chains
of bindings).
"""
function full_substitute(theta::Dict, x::Expression)
    while (true)
        local y = substitute(theta, x);
        if (y == x)
            return y;
        end
        x = y;
    end
end

function negate_literal(literal::Expression)
    return (literal.operator == "~") ? literal.arguments[1] : Expression("~", literal);
end

function literal_atom(literal::Expression)
    return (literal.operator == "~") ? literal.arguments[1] : literal;
end

is_negative_literal(literal::Expression) = (literal.operator == "~");

"""
    make_clause(literals)

Return the clause of the given literals without duplicates, in the given order, or FALSE
(the empty clause) when there are none.
"""
function make_clause(literals::AbstractVector)
    return associate("|", Tuple(unique(Vector{Expression}(literals))));
end

is_empty_clause(clause::Expression) = (clause == Expression("FALSE"));

"""
    canonical_clause(clause)

Return a string that is the same for the clauses equal up to the order of their literals
and the names of their variables.
"""
function canonical_clause(clause::Expression)
    local names = Dict{Expression, Expression}();
    function rename(x::Expression)
        if (is_logic_variable(x))
            return get!(names, x, Expression("V" * string(length(names))));
        end
        return Expression(x.operator, Tuple(rename(argument) for argument in x.arguments));
    end
    return join(sort([string(rename(l)) for l in sort(disjuncts(clause), by=string)]), " | ");
end

function is_tautology(clause::Expression)
    local literals = Set(disjuncts(clause));
    return any(negate_literal(l) in literals for l in literals);
end

#=

    Conversion of first-order sentences to conjunctive normal form (section 9.5.1). The quantifiers

    are written as All(x, P) and Exists(x, P), e.g., expr("All(x, Exists(y, Loves(x, y)))").

=#
is_quantifier(e::Expression) = ((e.operator in ("All", "Exists")) && (length(e.arguments) == 2));

function fol_eliminate_implications(e::Expression)
    if (is_quantifier(e))
        return Expression(e.operator, e.arguments[1], fol_eliminate_implications(e.arguments[2]));
    elseif (!(e.operator in ("==>", "<==", "<=>", "^", "&", "|", "~")))
        return e;
    end
    local arguments = map(fol_eliminate_implications, e.arguments);
    local a::Expression, b::Expression = first(arguments), last(arguments);
    if (e.operator == "==>")
        return Expression("|", Expression("~", a), b);
    elseif (e.operator == "<==")
        return Expression("|", a, Expression("~", b));
    elseif (e.operator == "<=>")
        return Expression("&", Expression("|", Expression("~", a), b), Expression("|", a, Expression("~", b)));
    elseif (e.operator == "^")
        return Expression("|", Expression("&", a, Expression("~", b)), Expression("&", Expression("~", a), b));
    end
    return Expression(e.operator, arguments...);
end

function fol_move_not_inwards(e::Expression)
    if (e.operator == "~")
        local a = e.arguments[1];
        if (a.operator == "~")
            return fol_move_not_inwards(a.arguments[1]);
        elseif (a.operator in ("&", "|"))
            return Expression((a.operator == "&") ? "|" : "&", (fol_move_not_inwards(Expression("~", x)) for x in a.arguments)...);
        elseif (is_quantifier(a))
            # not all x P is there exists x not P, and not exists x P is for all x not P
            return Expression((a.operator == "All") ? "Exists" : "All", a.arguments[1], fol_move_not_inwards(Expression("~", a.arguments[2])));
        end
        return e;
    elseif (is_quantifier(e))
        return Expression(e.operator, e.arguments[1], fol_move_not_inwards(e.arguments[2]));
    elseif (e.operator in ("&", "|"))
        return Expression(e.operator, map(fol_move_not_inwards, e.arguments)...);
    end
    return e;
end

# rename the variables of the quantifiers so that each quantifier has its own variable
function fol_standardize_quantifiers(e::Expression, renaming::Dict, used::Set{Expression})
    if (is_quantifier(e))
        local x = e.arguments[1];
        local y, k = x, 1;
        while (y in used)
            y, k = Expression(x.operator * string(k)), k + 1;
        end
        push!(used, y);
        return Expression(e.operator, y, fol_standardize_quantifiers(e.arguments[2], merge(renaming, Dict(x=>y)), used));
    elseif (is_logic_variable(e))
        return get(renaming, e, e);
    end
    return Expression(e.operator, (fol_standardize_quantifiers(a, renaming, used) for a in e.arguments)...);
end

"""
    skolemize(e)

Remove the existential quantifiers of the sentence 'e' (with the negations moved inwards and the
quantifiers standardized apart) by Skolemization, replacing each of their variables by a new
Skolem function F1, F2, ... of the universally quantified variables in whose scope it is (a
Skolem constant if there are none), and drop the universal quantifiers.
"""
function skolemize(e::Expression, universal::AbstractVector=Expression[], skolem::Vector{Int64}=[0], renaming::Dict=Dict())
    if (is_quantifier(e) && e.operator == "All")
        return skolemize(e.arguments[2], vcat(universal, e.arguments[1]), skolem, renaming);
    elseif (is_quantifier(e))
        skolem[1] = skolem[1] + 1;
        local term = Expression("F" * string(skolem[1]), universal...);
        return skolemize(e.arguments[2], universal, skolem, merge(renaming, Dict(e.arguments[1]=>term)));
    elseif (is_logic_variable(e))
        return get(renaming, e, e);
    end
    return Expression(e.operator, (skolemize(a, universal, skolem, renaming) for a in e.arguments)...);
end

"""
    fol_to_conjunctive_normal_form(e)

Convert the first-order sentence 'e' to conjunctive normal form (section 9.5.1): eliminate the
implications, move the negations inwards, standardize the variables, Skolemize, drop the universal
quantifiers and distribute the disjunctions over the conjunctions.
"""
function fol_to_conjunctive_normal_form(e::Expression)
    e = fol_move_not_inwards(fol_eliminate_implications(e));
    e = skolemize(fol_standardize_quantifiers(e, Dict(), Set{Expression}()));
    return distribute_and_over_or(e);
end

"""
    subsumes(c_i, c_j)

Return true if the clause c_i subsumes the clause c_j (section 9.5.6), i.e., if some substitution
of the variables of c_i maps each of its literals to a literal of c_j; e.g., P(x) subsumes P(A)
and P(A) | Q(B).
"""
function subsumes(c_i::Expression, c_j::Expression)
    local literals_i = disjuncts(c_i);
    local literals_j = disjuncts(c_j);
    function extend_match(k::Int64, theta::Dict)
        if (k > length(literals_i))
            return true;
        end
        for l in literals_j
            local theta_prime = match_pattern(literals_i[k], l, theta);
            if (!(theta_prime === nothing) && extend_match(k + 1, theta_prime))
                return true;
            end
        end
        return false;
    end
    return length(literals_i) <= length(literals_j) && extend_match(1, Dict());
end

"""
    subsumption(clauses)

Return the clauses without those subsumed by another one (of two clauses that subsume each other,
the first is kept).
"""
function subsumption(clauses::AbstractVector)
    local kept = Expression[];
    for (k, c) in enumerate(clauses)
        if (!any(subsumes(d, c) && !(subsumes(c, d) && (k < m)) for (m, d) in enumerate(clauses) if (m != k)))
            push!(kept, c);
        end
    end
    return kept;
end

"""
    fol_resolvents(c_i, c_j)

Return all the binary resolvents of the two clauses, after renaming the variables of c_j
apart from those of c_i.
"""
function fol_resolvents(c_i::Expression, c_j::Expression)
    c_j = standardize_variables(c_j, standardize_variables_counter);
    local literals_i = disjuncts(c_i);
    local literals_j = disjuncts(c_j);
    local resolvents = Expression[];
    for (i, l_i) in enumerate(literals_i)
        for (j, l_j) in enumerate(literals_j)
            if (is_negative_literal(l_i) != is_negative_literal(l_j))
                local theta = unify(literal_atom(l_i), literal_atom(l_j), Dict());
                if (theta !== nothing)
                    local rest = vcat([l for (k, l) in enumerate(literals_i) if (k != i)],
                                    [l for (k, l) in enumerate(literals_j) if (k != j)]);
                    push!(resolvents, make_clause([full_substitute(theta, l) for l in rest]));
                end
            end
        end
    end
    return resolvents;
end

"""
    fol_factors(clause)

Return the factors of the clause: two literals of the same sign that unify become one.
"""
function fol_factors(clause::Expression)
    local literals = disjuncts(clause);
    local factors = Expression[];
    for i in 1:length(literals)
        for j in (i + 1):length(literals)
            if (is_negative_literal(literals[i]) == is_negative_literal(literals[j]))
                local theta = unify(literals[i], literals[j], Dict());
                if (theta !== nothing)
                    push!(factors, make_clause([full_substitute(theta, l) for l in literals]));
                end
            end
        end
    end
    return factors;
end

"""
    subterms(x)

Return the pairs (path, subterm) of every compound term or constant inside the arguments of
x, where a path is a tuple of argument indices.
"""
function subterms(x::Expression, path::Tuple=())
    local result = [];
    for (k, argument) in enumerate(x.arguments)
        if (!is_logic_variable(argument))
            push!(result, ((path..., k), argument));
            append!(result, subterms(argument, (path..., k)));
        end
    end
    return result;
end

function replace_at(x::Expression, path::Tuple, new::Expression)
    if (length(path) == 0)
        return new;
    end
    return Expression(x.operator, Tuple((i == path[1]) ? replace_at(a, path[2:end], new) : a
                                        for (i, a) in enumerate(x.arguments)));
end

"""
    match_pattern(pattern, term, theta=Dict())

Return the substitution for the variables of 'pattern' only that makes it equal to 'term'
(one-way unification), or 'nothing'.
"""
function match_pattern(pattern::Expression, term::Expression, theta::Union{Nothing, Dict}=Dict())
    if (theta === nothing)
        return nothing;
    elseif (is_logic_variable(pattern))
        if (haskey(theta, pattern))
            return (theta[pattern] == term) ? theta : nothing;
        end
        return extend(theta, pattern, term);
    elseif (pattern.operator != term.operator || length(pattern.arguments) != length(term.arguments))
        return nothing;
    end
    for (p, t) in zip(pattern.arguments, term.arguments)
        theta = match_pattern(p, t, theta);
        if (theta === nothing)
            return nothing;
        end
    end
    return theta;
end

"""
    demodulate(equation, clause)

Demodulation (Section 9.5.5): rewrite, until none is left, every subterm of the clause that
is an instance of the left side of the unit equation Equal(x, z) with the matching instance
of its right side.
"""
function demodulate(equation::Expression, clause::Expression)
    local x, z = equation.arguments;
    local changed::Bool = true;
    while (changed)
        changed = false;
        local new_literals = Expression[];
        for l in disjuncts(clause)
            local a = literal_atom(l);
            for (path, t) in subterms(a)
                local theta = match_pattern(x, t);
                if (theta !== nothing)
                    a = replace_at(a, path, substitute(theta, z));
                    changed = true;
                    break;
                end
            end
            push!(new_literals, is_negative_literal(l) ? Expression("~", a) : a);
        end
        clause = make_clause(new_literals);
    end
    return clause;
end

"""
    paramodulate(c_1, c_2)

Paramodulation (Section 9.5.5): for every literal Equal(x, z) of c_1 and every subterm of c_2
that unifies with x, return the clause of the other literals of c_1 and of c_2 with that
subterm replaced by z, under the unifier; equality being symmetric, Equal(x, z) is also used
to replace z by x.
"""
function paramodulate(c_1::Expression, c_2::Expression)
    c_2 = standardize_variables(c_2, standardize_variables_counter);
    local literals_1 = disjuncts(c_1);
    local literals_2 = disjuncts(c_2);
    local results = Expression[];
    for (e, equation) in enumerate(literals_1)
        if (equation.operator != "Equal")
            continue;
        end
        local others = [l for (k, l) in enumerate(literals_1) if (k != e)];
        for (x, z) in (equation.arguments, reverse(equation.arguments))
            for (i, l) in enumerate(literals_2)
                local a = literal_atom(l);
                for (path, t) in subterms(a)
                    local theta = unify(x, t, Dict());
                    if (theta !== nothing)
                        local new_a = replace_at(a, path, z);
                        local new_literal = is_negative_literal(l) ? Expression("~", new_a) : new_a;
                        local rest = vcat(others, [(k == i) ? new_literal : m for (k, m) in enumerate(literals_2)]);
                        push!(results, make_clause([full_substitute(theta, m) for m in rest]));
                    end
                end
            end
        end
    end
    return results;
end

"""
    fol_resolution(clauses, query; equality=false, max_clauses=5000)

Prove the query from the clauses by refutation (Section 9.5): add the clause of the negated
query (whose variables are existential, so universal once negated) and resolve until the
empty clause appears. The set of support strategy resolves only with a clause derived from
the negated query, shortest first (unit preference), and every new clause is factored. With
equality, paramodulation and the resolution of ~Equal(s, t) with unifiable s and t are
added. The set of support is complete only when the other clauses are satisfiable, so when
it is saturated the clauses are resolved among themselves, since a contradictory knowledge
base entails every query. Return true when the empty clause is derived, false when the
clauses are saturated or more than max_clauses have been generated.
"""
function fol_resolution(clauses::AbstractVector, query::Expression; equality::Bool=false, max_clauses::Int64=5000)
    # the input clauses are factored too, or a refutation that needs a factor of them is missed
    local usable = Expression[d for c in clauses for d in vcat([c], fol_factors(c)) if (!is_tautology(d))];
    local seen = Set{String}(canonical_clause(c) for c in usable);
    local negated = make_clause([negate_literal(c) for c in conjuncts(query)]);
    local support = Expression[negated];
    append!(support, [d for d in fol_factors(negated) if (!(canonical_clause(d) in seen))]);
    union!(seen, Set(canonical_clause(d) for d in support));
    local outcome = given_clause_resolution(copy(usable), support, seen, equality, max_clauses);
    if (outcome == :saturated && !isempty(usable))
        # the set of support found no refutation: look for one in the clauses alone
        outcome = given_clause_resolution(Expression[], usable, Set{String}(canonical_clause(c) for c in usable),
                                        equality, max_clauses);
    end
    return outcome == :refuted;
end

# resolve each clause of the set of support, shortest first, with the usable clauses; return
# :refuted when the empty clause is derived, :saturated when the support is exhausted, and
# :limit when more than max_clauses clauses have been seen
function given_clause_resolution(usable::Vector{Expression}, support::Vector{Expression}, seen::Set{String},
                                equality::Bool, max_clauses::Int64)
    while (length(support) != 0)
        sort!(support, by=(c -> length(disjuncts(c))));
        local given = popfirst!(support);
        local new = Expression[];
        for other in vcat(usable, [given])
            append!(new, fol_resolvents(given, other));
            if (equality)
                append!(new, paramodulate(given, other));
                append!(new, paramodulate(other, given));
            end
        end
        if (equality)
            local literals = disjuncts(given);
            for (i, l) in enumerate(literals)
                if (is_negative_literal(l) && l.arguments[1].operator == "Equal")
                    local theta = unify(l.arguments[1].arguments[1], l.arguments[1].arguments[2], Dict());
                    if (theta !== nothing)
                        push!(new, make_clause([full_substitute(theta, m) for (k, m) in enumerate(literals) if (k != i)]));
                    end
                end
            end
        end
        push!(usable, given);
        for c in new
            if (is_empty_clause(c))
                return :refuted;
            end
            for d in vcat([c], fol_factors(c))
                local key = canonical_clause(d);
                if (!(key in seen) && !is_tautology(d))
                    push!(seen, key);
                    push!(support, d);
                end
            end
        end
        if (length(seen) > max_clauses)
            return :limit;
        end
    end
    return :saturated;
end

#=

    LogicVariable is a variable of compiled Prolog code (Section 9.4.4): binding it is

    destructive, and the global trail records it so that backtracking can undo the binding.

    Prolog lists are tuples: the empty list is () and a non-empty list is the cons cell

    (".", head, tail).

=#
mutable struct LogicVariable
    binding::Any        # 'nothing' while the variable is unbound

    function LogicVariable()
        return new(nothing);
    end
end

const LOGIC_TRAIL = Vector{LogicVariable}();    # the global trail of bound variables

prolog_cons(head, tail) = (".", head, tail);

"""
    prolog_list(items::AbstractVector; tail=())

Return the Prolog list of the given items, ending with 'tail'.
"""
function prolog_list(items::AbstractVector; tail=())
    for item in reverse(items)
        tail = prolog_cons(item, tail);
    end
    return tail;
end

"""
    deref(term)

Follow the bindings of a variable to the term it stands for.
"""
function deref(term)
    while ((typeof(term) <: LogicVariable) && !(term.binding === nothing))
        term = term.binding;
    end
    return term;
end

"""
    unify_trail(x, y)

Unify the two terms by binding variables in place, recording each binding on the global trail.
On failure some bindings may remain: the caller resets the trail.
"""
function unify_trail(x, y)
    x, y = deref(x), deref(y);
    if ((x === y) || (!(typeof(x) <: LogicVariable) && !(typeof(y) <: LogicVariable) && (x == y)))
        return true;
    elseif (typeof(x) <: LogicVariable)
        x.binding = y;
        push!(LOGIC_TRAIL, x);
        return true;
    elseif (typeof(y) <: LogicVariable)
        y.binding = x;
        push!(LOGIC_TRAIL, y);
        return true;
    elseif ((typeof(x) <: Tuple) && (typeof(y) <: Tuple) && (length(x) == length(y)))
        return all(unify_trail(a, b) for (a, b) in zip(x, y));
    end
    return false;
end

"""
    reset_trail(mark::Int64)

Undo the bindings made since the global trail had length 'mark'.
"""
function reset_trail(mark::Int64)
    while (length(LOGIC_TRAIL) > mark)
        pop!(LOGIC_TRAIL).binding = nothing;
    end
    nothing;
end

"""
    append(ax, y, az, continuation::Function)

Call 'continuation' once for every way of satisfying Append(ax, y, az), by the compiled form
(Fig. 9.8) of the Prolog predicate Append([], Y, Y) and Append([A|X], Y, [A|Z]) :- Append(X, Y, Z).
"""
function append(ax, y, az, continuation::Function)
    local trail::Int64 = length(LOGIC_TRAIL);
    if (unify_trail(ax, ()) && unify_trail(y, az))
        continuation();
    end
    reset_trail(trail);
    local a::LogicVariable, x::LogicVariable, z::LogicVariable = LogicVariable(), LogicVariable(), LogicVariable();
    if (unify_trail(ax, prolog_cons(a, x)) && unify_trail(az, prolog_cons(a, z)))
        append(x, y, z, continuation);
    end
    nothing;
end

"""
    resolve_term(term)

Return the term with every bound variable replaced by its value, and the Prolog lists that
end with () turned back into arrays.
"""
function resolve_term(term)
    term = deref(term);
    if (term == ())
        return [];
    elseif ((typeof(term) <: Tuple) && (length(term) == 3) && (term[1] == "."))
        local items::AbstractVector = [];
        while ((typeof(term) <: Tuple) && (length(term) == 3) && (term[1] == "."))
            push!(items, resolve_term(term[2]));
            term = deref(term[3]);
        end
        return (term == ()) ? items : vcat(items, [resolve_term(term)]);
    end
    return term;
end

"""
    append_solutions(ax, y, az)

Return all the solutions of Append(ax, y, az) as (ax, y, az) tuples of arrays; arrays are
taken as Prolog lists, and LogicVariables as unknowns.
"""
function append_solutions(ax, y, az)
    ax, y, az = ((typeof(t) <: AbstractVector) ? prolog_list(t) : t for t in (ax, y, az));
    local solutions::AbstractVector = [];
    local mark::Int64 = length(LOGIC_TRAIL);
    append(ax, y, az, (function()
                            push!(solutions, (resolve_term(ax), resolve_term(y), resolve_term(az)));
                        end));
    reset_trail(mark);
    return solutions;
end

function is_number(n::String)   # Not to be confused with isnumeric() from Julia's Base library.
    if (length(n) == 0)
        return false;
    else
        if (all(isnumeric, strip(n)))
            return true;
        else
            local period_count = count((function(c::Char)
                                            return c == '.';
                                        end), n);
            if (period_count == 1)
                local decimal_index::UInt64 = UInt64(something(findfirst('.', n), 0));
                if (decimal_index == UInt64(0))
                    error("is_number(): Could not find decimal point!");
                else
                    return (all(isnumeric, n[1:(decimal_index - UInt64(1))]) && all(isnumeric, n[(decimal_index + UInt64(1)):end]))
                end
            else
                return false
            end
        end
    end
end

#=

    The functions differentiate(), simplify(), and differentiate_simplify() are not in the book.

    These functions apply symbolic differentiation on Expressions.

    Symbolic differentiation used to be part of AI.

    Now this topic is considered a separate field, Symbolic Algebra.

=#
function differentiate(y::Expression, x::Expression)
    if (x == y)
        return Expression("1");
    elseif (length(y.arguments) == 0)
        return Expression("0");
    else
        local u::Expression = y.arguments[1];
        local operator::String = y.operator;
        local v::Expression = reverse(y.arguments)[1];
        if (operator == "+")
            return Expression("+", differentiate(u, x), differentiate(v, x));
        elseif ((operator == "-") && (length(y.arguments) == 1))
            return Expression("-", differentiate(u, x));
        elseif (operator == "-")
            return Expression("-", differentiate(u, x), differentiate(v, x));
        elseif (operator == "*")
            return Expression("+",
                            Expression("*", u, differentiate(v, x)),
                            Expression("*", v, differentiate(u, x)));
        elseif (operator == "/")
            return Expression("/",
                            Expression("-",
                                        Expression("*", v, differentiate(u, x)),
                                        Expression("*", u, differentiate(v, x))),
                            Expression("*", v, v));
        elseif ((operator == "^") && is_number(v.operator))
            return Expression("*",
                                Expression("*", v, Expression("^", u, Expression("-", v, Expression("1")))),
                                differentiate(u, x));
        elseif (operator == "^")
            return Expression("+",
                                Expression("*",
                                            Expression("*", v, Expression("^", u, Expression("-", v, Expression("1")))),
                                            differentiate(u, x)),
                                Expression("*",
                                            Expression("*",
                                                        Expression("^", u, v),
                                                        Expression("log", u)),
                                            differentiate(v, x)));
        elseif (operator == "log")
            return Expression("/", differentiate(u, x), u);
        else
            error("differentiate(): Unknown operator ", operator, " in differentiate(", repr(y), repr(x), ")!");
        end
    end
end

function simplify(x::Expression)
    if (is_number(x.operator))
        return x
    elseif (length(x.arguments) == 0)
        return x;
    end
    local arguments::Tuple = map(simplify, x.arguments);
    local u::Expression = arguments[1];
    local operator::String = x.operator;
    local v::Expression = reverse(arguments)[1];
    if (operator == "+")
        if (v == Expression("0"))
            return u;
        elseif (u == Expression("0"))
            return v;
        elseif (u == v)
            return Expression("*", Expression("2"), u);
        elseif ((u == Expression("-", v)) || (v == Expression("-", u)))
            return Expression("0");
        end
    elseif ((operator == "-") && (length(arguments) == 1))
        if ((u.operator == "-") && (length(u.arguments) == 1))
            return u.arguments[1];
        end
    elseif (operator == "-")
        if (v == Expression("0"))
            return u;
        elseif (u == Expression("0"))
            return Expression("-", v);
        elseif (u == v)
            return Expression("0");
        end
    elseif (operator == "*")
        if ((u == Expression("0")) || (v == Expression("0")))
            return Expression("0");
        elseif (u == Expression("1"))
            return v;
        elseif (v == Expression("1"))
            return u;
        elseif (u == v)
            return Expression("^", u, Expression("2"));
        end
    elseif (operator == "/")
        if (u == Expression("0"))
            return Expression("0");
        elseif (v == Expression("0"))
            return Expression("Inf");
        elseif (u == v)
            return Expression("1");
        elseif ((u == Expression("-", v)) || (v == Expression("-", u)))
            return Expression("-", Expression("1"));
        end
    elseif (operator == "^")
        if (u == Expression("0"))
            return Expression("0");
        elseif (v == Expression("0"))
            return Expression("1");
        elseif (u == Expression("1"))
            return Expression("1");
        elseif (v == Expression("1"))
            return u;
        end
    elseif (operator == "log")
        if (u == Expression("1"))
            return Expression("0");
        end
    else
        error("simplify(): Found unknown operator ", operator, "!");
    end
    return Expression(operator, arguments...,);
end

function differentiate_simplify(y::Expression, x::Expression)
    return simplify(differentiate(y, x));
end

mutable struct ExpressionNode
    value::Union{Nothing, String}
    parent::Union{Nothing, ExpressionNode}
    children::Array{ExpressionNode, 1}

    function ExpressionNode(;val::Union{Nothing, String}=nothing, parent::Union{Nothing, ExpressionNode}=nothing)
        return new(val, parent, []);
    end
end

function identify_tokens(s::String)
    local existing_parenthesis::Int64 = 0;
    local queue::Array{String, 1} = Array{String, 1}([]);
    local current_string::Array{Char, 1} = Array{Char, 1}([]);
    local isOperator::Bool = false;
    for character in s
        if (character == '(')
            existing_parenthesis = existing_parenthesis + 1;

            if (strip(String(current_string)) != "")
                push!(queue, strip(String(current_string)));
            end
            push!(queue, "(");

            if (isOperator)
                isOperator = false;
            end
            current_string = Array{Char, 1}([]);
        elseif (character == ')')
            existing_parenthesis = existing_parenthesis - 1;

            if (strip(String(current_string)) != "")
                push!(queue, strip(String(current_string)));
            end
            push!(queue, ")");

            if (isOperator) #operators can't be leaves
                error("ConstructExpressionTreeError: Detected operator at leaf level!");
            end

            current_string = Array{Char, 1}([]);
        elseif (character == ',')
            if (strip(String(current_string)) == "")
                if (queue[length(queue)] == ")")    #do nothing
                else
                    error("ConstructExpressionTreeError: Invalid n-Tuple detected!");
                end
            else
                push!(queue, strip(String(current_string)));
            end

            push!(queue, ",");

            current_string = Array{Char, 1}([]);
        elseif (character == ' ')   #white space is considered
            if (isOperator)
                push!(queue, strip(String(current_string)));
                current_string = Array{Char, 1}([]);
                isOperator = false;
            end

            push!(current_string, character);
        elseif (character in ('+', '-', '*', '/', '\\', '=', '<', '>', '\$', '|', '%', '^', '~', '&', '?'))
            if (!isOperator)
                if (strip(String(current_string)) != "")
                    push!(queue, strip(String(current_string)));
                end
                current_string = Array{Char, 1}([]);
            end
            push!(current_string, character);
            isOperator = true;
        else    #found new symbol  
            if (isOperator) #first character of new token
                push!(queue, strip(String(current_string)));
                current_string = Array{Char, 1}([]);
                isOperator = false;
            end
            push!(current_string, character);
        end


        if (existing_parenthesis < 0)
            error("ConstructExpressionTreeError: Invalid parentheses syntax detected!");
        end
    end
    #Check for a possible token at the end of the String.
    if (strip(String(current_string)) != "")
        push!(queue, strip(String(current_string)));
    end

    if (existing_parenthesis != 0)
        error("ConstructExpressionTreeError: Invalid number of parentheses!");
    end
    return queue;
end

is_operator_token(token::String) = any(c -> c in token, ('+', '-', '*', '/', '\\', '=', '<', '>', '\$', '|', '%', '^', '~', '&', '?'));

# the binary operators by precedence, from the loosest to the tightest, as in aima-python: |, ==>,
# <== and <=> (and the comparisons) at the level of |, then &, the additive and the multiplicative
# operators; ^ (the power) binds tighter than the unary ~ and -, and associates to the right
const binary_precedence_levels = [("&",), ("+", "-"), ("*", "/", "%", "\\")];

operator_level(token::String) = something(findfirst(level -> token in level, binary_precedence_levels), 0) + 1;

"""
    parenthesize_by_precedence(tokens)

Return the tokens of an expression with every application of a binary operator enclosed in
parentheses according to the precedence of the operators, so that the left-to-right construction
of the expression tree that follows gives A | (B & C) for A | B & C and a + (b * c) for a + b * c,
as Python (and so aima-python) reads them.
"""
function parenthesize_by_precedence(tokens::AbstractVector)
    local position = Ref(1);
    peek() = (position[] <= length(tokens)) ? tokens[position[]] : nothing;
    next!() = (t = tokens[position[]]; position[] = position[] + 1; t);
    local parse_binary, parse_unary, parse_power, parse_atom;
    # the binary operators of a level and of the tighter ones, left associative
    parse_binary = function(level::Int64)
        level > length(binary_precedence_levels) + 1 && return parse_unary();
        local left = parse_binary(level + 1);
        while (true)
            local t = peek();
            if (t === nothing || !is_operator_token(t) || t == "^" || operator_level(t) != level)
                return left;
            end
            next!();
            left = vcat(["("], left, [t], parse_binary(level + 1), [")"]);
        end
    end
    parse_unary = function()
        local t = peek();
        if (t !== nothing && (t == "~" || t == "-"))
            next!();
            return vcat(["(", t], parse_unary(), [")"]);
        end
        return parse_power();
    end
    parse_power = function()
        local base = parse_atom();
        if (peek() == "^")
            next!();
            return vcat(["("], base, ["^"], parse_unary(), [")"]);
        end
        return base;
    end
    parse_atom = function()
        local t = next!();
        if (t == "(")
            local inner = parse_binary(1);
            next!();    # the closing parenthesis
            return inner;   # already a single unit: a name, a call or an enclosed application
        end
        if (peek() == "(")      # a function or predicate applied to its arguments
            next!();
            local call = [t, "("];
            if (peek() != ")")
                while (true)
                    # an argument is not enclosed in parentheses of its own, which the
                    # construction of the tree does not expect inside a call
                    local argument = parse_binary(1);
                    if (length(argument) > 1 && argument[1] == "(" && argument[end] == ")")
                        argument = argument[2:(end - 1)];
                    end
                    append!(call, argument);
                    (peek() == ",") || break;
                    push!(call, next!());
                end
            end
            next!();
            push!(call, ")");
            return call;
        end
        return [t];
    end
    # an expression that this grammar does not cover is left to the parser as it is
    local result = try
        parse_binary(1);
    catch
        return tokens;
    end
    return (position[] == length(tokens) + 1) ? result : tokens;
end

# Parenthesize any arguments that are not enclosed by parentheses
function parenthesize_arguments(tokens::AbstractVector) 
    local existing_parenthesis::Int64 = 0;
    local comma_indices::Array{Int64, 1} = Array{Int64, 1}();
    # keep track of opening and closing parentheses indices
    # keep track of comma indices at the same tree level
    # this function runs after parenthesize_tokens()
    for index in 1:length(tokens)
        if (tokens[index] == ",")
            push!(comma_indices, index);
        end
    end
    for i in reverse(1:length(comma_indices))
        ####println("index to modify: ", comma_indices[i], " token: ", tokens[comma_indices[i]],
        ####        " comma indices: ", comma_indices, " tokens: ", tokens...,);
        no_parentheses = false; #boolean indicating if the current argument is enclosed in parentheses
        # ,=>    #the order of indices to search rightward
        existing_parenthesis = 0;
        for index in (comma_indices[i] + 1):length(tokens)
            if (tokens[index] == "(")
                existing_parenthesis = existing_parenthesis + 1;
            elseif (tokens[index] == ")")
                existing_parenthesis = existing_parenthesis - 1;
                if (index == (comma_indices[i] + 1))
                    error("ConstructExpressionTreeError: Found ')', expected argument!");
                end
            elseif (tokens[index] == ",")
                if (existing_parenthesis == 0)  #found following comma in same tree level
                    # Add parentheses
                    if (no_parentheses)
                        insert!(tokens, index, ")");
                        insert!(tokens, (comma_index + 1), "(");
                    end
                    break;
                end
            else
                if (existing_parenthesis == 0)  #the current argument is not enclosed in parentheses
                    no_parentheses = true;
                end
            end

            if (existing_parenthesis == -1) #found end of arguments for infix function
                ####println("index: ", index, " token: ", tokens[index], " no_parentheses: ", no_parentheses);
                # Add parentheses
                if (no_parentheses)
                    insert!(tokens, index, ")");
                    insert!(tokens, (comma_indices[i] + 1), "(");
                end
                break;
            end
        end

        # Update indices after previous insertions.
        comma_indices = Array{Int64, 1}();
        for index in 1:length(tokens)
            if (tokens[index] == ",")
                push!(comma_indices, index);
            end
        end

        no_parentheses = false; #boolean indicating if the current argument is enclosed in parentheses
        #<=,    # reverse the order of indices to search leftward
        existing_parenthesis = 0;
        ####println("comma indices: ", comma_indices, " tokens: ", tokens...,);
        for index in reverse(1:(comma_indices[i] - 1))
            if (tokens[index] == "(")
                existing_parenthesis = existing_parenthesis + 1;
                if (index == (comma_indices[i] - 1))
                    error("ConstructExpressionTreeError: Found '(', expected argument!");
                end
            elseif (tokens[index] == ")")
                existing_parenthesis = existing_parenthesis - 1;
            elseif (tokens[index] == ",")
                if (existing_parenthesis == 0)  #found following comma in same tree level
                    # Add parentheses
                    if (no_parentheses)
                        insert!(tokens, comma_indices[i], ")");
                        insert!(tokens, (index + 1), "(");
                    end
                    break;
                end
            else
                if (existing_parenthesis == 0)  #the current argument is not enclosed in parentheses
                    no_parentheses = true;
                end
            end

            if (existing_parenthesis == 1) #found end of arguments for infix function
                ####println("index: ", index, " token: ", tokens[index], " no_parentheses: ", no_parentheses);
                # Add parentheses
                if (no_parentheses)
                    insert!(tokens, comma_indices[i], ")");
                    insert!(tokens, index, "(");
                end
                break;
            end
        end
    end
    return tokens;
end

function parenthesize_tokens(tokens::AbstractVector)
    local existing_parenthesis::Int64 = 0;
    local add_parentheses_at::Array{Int64, 1} = Array{Int64, 1}([]);   #-1 if nothing should be done
    #Find next prefix operator without a following '('
    for index in 1:length(tokens)
        if (any((function(c::Char)
                        return c in tokens[index];
                    end),
                    ('+', '-', '*', '/', '\\', '=', '<', '>', '\$', '|', '%', '^', '~', '&', '?')))
            #Check if '(' exists already
            if (((index + 1) != length(tokens) + 1) && (tokens[index + 1] != "("))
                push!(add_parentheses_at, index);
            end
        end
    end
    for last_entry_index in reverse(add_parentheses_at)
        ####println("index to modify: ", last_entry_index, " token: ", tokens[last_entry_index],
        ####        " tokens: ", tokens...,);
        modified_tokens::Bool = false;
        for index in (last_entry_index + 1):length(tokens)
            if (tokens[index] == "(")
                existing_parenthesis = existing_parenthesis + 1;
            elseif (tokens[index] == ")")
                existing_parenthesis = existing_parenthesis - 1;
            end
            if (existing_parenthesis == 0)
                if (((index + 1) < length(tokens)) &&   #'(' should not exist at the end of the expression
                    (tokens[index + 1] != "("))
                    insert!(tokens, index + 1, ")");
                    insert!(tokens, last_entry_index + 1, "(");
                    modified_tokens = true;
                    break;
                elseif (index == length(tokens))
                    insert!(tokens, index + 1, ")");
                    insert!(tokens, last_entry_index + 1, "(");
                    modified_tokens = true;
                    break;
                end
            elseif (existing_parenthesis == -1) #reached higher tree level (')'), ('(') should exist
                insert!(tokens, index, ")");
                insert!(tokens, last_entry_index + 1, "(");
                existing_parenthesis = 0;
                modified_tokens = true;
                break;
            end
        end
        if (!modified_tokens)
            error("ConstructExpressionTreeError: Could not add parentheses to the expression!");
        end
    end
    return tokens;
end

function construct_expression_tree(tokens::AbstractVector)
    local existing_parenthesis::Int64 = 0;
    local current_node::ExpressionNode = ExpressionNode();
    local root_node::ExpressionNode = current_node;
    local unary_depth::Int64 = 0;   #when operator exists and we traverse to a new child node
    for token in tokens
        if (token == "(")
            existing_parenthesis = existing_parenthesis + 1;

            #Create new level and visit it
            new_node = ExpressionNode(parent=current_node);
            push!(current_node.children, new_node);
            current_node = new_node;
        elseif (token == ")")
            existing_parenthesis = existing_parenthesis - 1;
            if (!(current_node.parent === nothing))
                current_node = current_node.parent;
            else
                error("ConstructExpressionTreeError: The root node does not have a parent!");
            end
        elseif (token == ",")
            if (!(current_node.value === nothing) && (current_node.value != ","))
                notFound = true;
                
                new_intermediate_node = ExpressionNode(val=token, parent=current_node.parent);
                for (i, c) in enumerate(current_node.parent.children)
                    if (c == current_node)
                        deleteat!(current_node.parent.children, i);
                        insert!(current_node.parent.children, i, new_intermediate_node);
                        notFound = false;
                        break;
                    end
                end
                if (notFound)
                    error("ConstructExpressionTreeError: could not find existing child node!");
                end
                

                current_node.parent = new_intermediate_node;
                push!(new_intermediate_node.children, current_node);
                current_node = new_intermediate_node;
            else
                current_node.value = ",";
            end
        elseif (any((function(c::Char)
                        return c in token;
                    end),
                    ('+', '-', '*', '/', '\\', '=', '<', '>', '\$', '|', '%', '^', '~', '&', '?')))
            #Check if operator exists already
            if ((current_node.value === nothing))
                current_node.value = token;
            else
                if (!any((function(c::Char)
                        return c in token;
                    end),
                    ('+', '-', '*', '/', '\\', '=', '<', '>', '\$', '|', '%', '^', '~', '&', '?')))
                    if ((current_node.parent === nothing))
                        new_root_node = ExpressionNode(val=token);
                        push!(new_root_node.children, current_node);
                        current_node.parent = new_root_node;
                        current_node = new_root_node;
                    else
                        notFound = true;
                        new_intermediate_node = ExpressionNode(val=token, parent=current_node.parent);

                        for (i, c) in enumerate(current_node.parent.children)
                            if (c == current_node)
                                deleteat!(current_node.parent.children, i);
                                insert!(current_node.parent.children, i, new_intermediate_node);
                                notFound = false;
                                break;
                            end
                        end
                        if (notFound)
                            error("ConstructExpressionTreeError: Could not find existing child node!");
                        end

                        current_node.parent = new_intermediate_node;
                        push!(new_intermediate_node.children, current_node);
                        current_node = new_intermediate_node;
                    end
                else
                    if ((current_node.parent === nothing))
                        new_root_node = ExpressionNode(val=token);
                        current_node.parent = new_root_node;
                        push!(new_root_node.children, current_node);
                        current_node = new_root_node;
                    else
                        notFound = true;
                        new_intermediate_node = ExpressionNode(val=token, parent=current_node.parent);

                        for (i, c) in enumerate(current_node.parent.children)
                            if (c == current_node)
                                deleteat!(current_node.parent.children, i);
                                insert!(current_node.parent.children, i, new_intermediate_node);
                                notFound = false;
                                break;
                            end
                        end
                        if (notFound)
                            error("ConstructExpressionTreeError: Could not find existing child node!");
                        end

                        current_node.parent = new_intermediate_node;
                        push!(new_intermediate_node.children, current_node);
                        current_node = new_intermediate_node;
                    end
                end
            end
        else    #Not a special operator
            if ((current_node.value === nothing))
                current_node.value = token;
            else
                new_node = ExpressionNode(val=token, parent=current_node);
                push!(current_node.children, new_node);
            end
        end


        if (existing_parenthesis < 0)
            error("ConstructExpressionTreeError: Invalid parentheses syntax detected!");
        end
    end

    while (!(root_node.parent === nothing))
        root_node = root_node.parent;
    end

    if (existing_parenthesis != 0)
        error("ConstructExpressionTreeError: Invalid number of parentheses!");
    end
    return root_node;
end

function prune_nodes(node::ExpressionNode)
    # remove valueless nodes that have 1 child
    for child in node.children
        prune_nodes(child);
    end
    if ((node.value === nothing))
        if (length(node.children) == 1)
            if ((node.parent === nothing))
                new_root_node = pop!(node.children);
                new_root_node.parent = nothing;
                return new_root_node;
            else
                notFound = true;
                new_node = pop!(node.children);

                for (i, c) in enumerate(node.parent.children)
                    if (c == node)
                        deleteat!(current_node.parent.children, i);
                        insert!(current_node.parent.children, i, new_node);
                        notFound = false;
                        break;
                    end
                end
                if (notFound)
                    error("ConstructExpressionTreeError: Could not find existing child node!");
                end

                new_node.parent = current_node.parent;
                return new_node;
            end
        else
            error("ConstructExpressionTreeError: Found ", length(node.children), " children in valueless ExpressionNode!");
        end
    end
    return node;
end

function evaluate_expression_tree(node::ExpressionNode)
    local queue::AbstractVector = [];
    for child in node.children
        if (child.value != ",")
            push!(queue, evaluate_expression_tree(child));
        else #Use current operator for childrens' children
            for child_child in child.children
                push!(queue, evaluate_expression_tree(child_child));
            end
        end
    end
    if (length(node.children) == 0)
        return Expression(node.value);
    else
        return Expression(node.value, queue...,);
    end
end

# A simple inference in a wumpus world (Fig. 7.13)

wumpus_world_inference = expr("(B11 <=> (P12 | P21))  &  ~B11");

# A PropositionalDefiniteKnowledgeBase representation of (Fig 7.16) to be used with
# the propositional logic forward-chaining algorithm pl_fc_entails() (Fig 7.15).

horn_clauses_kb = PropositionalDefiniteKnowledgeBase();

for clause in map(expr, map(String, split("P==>Q; (L&M)==>P; (B&L)==>M; (A&P)==>L; (A&B)==>L; A;B", ";")))
    tell(horn_clauses_kb, clause);
end

test_fol_kb = FirstOrderLogicKnowledgeBase(map(expr, ["Farmer(Mac)",
                                                        "Rabbit(Pete)",
                                                        "Mother(MrsMac, Mac)",
                                                        "Mother(MrsRabbit, Pete)",
                                                        "(Rabbit(r) & Farmer(f)) ==> Hates(f, r)",
                                                        "(Mother(m, c)) ==> Loves(m, c)",
                                                        "(Mother(m, r) & Rabbit(r)) ==> Rabbit(m)",
                                                        "(Farmer(f)) ==> Human(f)",
                                                        # "(Human(h) & Mother(m, h)) ==> Human(m)" # results in infinite recursion
                                                        "(Mother(m, h) & Human(h)) ==> Human(m)"]));

crime_kb = FirstOrderLogicKnowledgeBase(map(expr, ["(American(x) & Weapon(y) & Sells(x, y, z) & Hostile(z)) ==> Criminal(x)",
                                                    "Owns(Nono, M1)",
                                                    "Missile(M1)",
                                                    "(Missile(x) & Owns(Nono, x)) ==> Sells(West, x, Nono)",
                                                    "Missile(x) ==> Weapon(x)",
                                                    "Enemy(x, America) ==> Hostile(x)",
                                                    "American(West)",
                                                    "Enemy(Nono, America)"]));

function pretty_set(s::Set{Expression})
    return @sprintf("Set(%s)", repr(sort(collect(s),
                                        lt=(function(e1::Expression, e2::Expression)
                                                return isless(e1.operator, e2.operator);
                                            end))));
end

function constant_symbols(e::Expression)
    if (is_logic_proposition_symbol(e.operator) && (length(e.arguments) == 0))
        return Set([e]);
    else
        local arguments_constants_array::AbstractVector = [];
        for argument in e.arguments
            for symbol in constant_symbols(argument)
                push!(arguments_constants_array, symbol);
            end
        end
        return Set(arguments_constants_array);
    end
end

function predicate_symbols(e::Expression)
    if (length(e.arguments) == 0)
        return Set();
    end
    local predicate_set::Set;
    if (is_logic_proposition_symbol(e.operator))
        predicate_set = Set([(e.operator, length(e.arguments))]);
    else
        predicate_set = Set();
    end
    local arguments_symbols_array::AbstractVector = [];
    for argument in e.arguments
        for symbol in predicate_symbols(argument)
            push!(arguments_symbols_array, symbol);
        end
    end
    predicate_set = union(predicate_set, Set(arguments_symbols_array));
    return predicate_set;
end


#=

    The propositions of the wumpus world (section 7.7): the squares and the time steps are

    arguments of the proposition symbols, e.g., P(2, 1) for a pit in [2, 1] and L(1, 1, 0) for

    the agent in [1, 1] at time 0.

=#
wumpus_proposition(name::String, args...) = Expression(name, map(a -> Expression(string(a)), args));

wumpus(x, y) = wumpus_proposition("W", x, y);
pit(x, y) = wumpus_proposition("P", x, y);
breeze(x, y) = wumpus_proposition("B", x, y);
stench(x, y) = wumpus_proposition("S", x, y);
location(x, y) = wumpus_proposition("L", x, y);
location(x, y, t) = wumpus_proposition("L", x, y, t);
ok_to_move(x, y, t) = wumpus_proposition("OK", x, y, t);
for (f, name) in ((:facing_east, "FacingEast"), (:facing_west, "FacingWest"), (:facing_north, "FacingNorth"),
                (:facing_south, "FacingSouth"), (:wumpus_alive, "WumpusAlive"), (:have_arrow, "HaveArrow"),
                (:percept_stench, "Stench"), (:percept_breeze, "Breeze"), (:percept_glitter, "Glitter"),
                (:percept_bump, "Bump"), (:percept_scream, "Scream"), (:move_forward, "Forward"),
                (:shoot, "Shoot"), (:turn_left, "TurnLeft"), (:turn_right, "TurnRight"))
    @eval $f(t) = wumpus_proposition($name, t);
end

logic_not(e::Expression) = Expression("~", e);
logic_and(es::Vararg{Expression}) = associate("&", es);
logic_or(es::AbstractVector) = associate("|", Tuple(es));
logic_implies(a::Expression, b::Expression) = Expression("==>", a, b);
logic_equiv(a::Expression, b::Expression) = Expression("<=>", a, b);

#=

    WumpusKnowledgeBase is the propositional knowledge base of the wumpus world of 'dimrow' x 'dimrow'

    squares (section 7.7): the atemporal physics of the pits, the breezes, the wumpus and the stenches,

    and the state at time 0, extended over time by add_temporal_sentences() with the successor-state

    axioms of the location, the orientation, the arrow and the wumpus.

=#
struct WumpusKnowledgeBase <: AbstractKnowledgeBase
    clauses::Array{Expression, 1}
    dimrow::Int64

    function WumpusKnowledgeBase(dimrow::Int64)
        local kb = new(Expression[], dimrow);
        tell(kb, logic_not(wumpus(1, 1)));
        tell(kb, logic_not(pit(1, 1)));
        local neighbors(x, y) = [(a, b) for (a, b) in ((x - 1, y), (x, y + 1), (x + 1, y), (x, y - 1))
                                if (1 <= a <= dimrow && 1 <= b <= dimrow)];
        for y in 1:dimrow, x in 1:dimrow
            tell(kb, logic_equiv(breeze(x, y), logic_or([pit(a, b) for (a, b) in neighbors(x, y)])));
            tell(kb, logic_equiv(stench(x, y), logic_or([wumpus(a, b) for (a, b) in neighbors(x, y)])));
        end
        # there is at least one wumpus, and at most one
        tell(kb, logic_or([wumpus(x, y) for x in 1:dimrow for y in 1:dimrow]));
        for i in 1:dimrow, j in 1:dimrow, u in 1:dimrow, v in 1:dimrow
            if (i != u || j != v)
                tell(kb, Expression("|", logic_not(wumpus(i, j)), logic_not(wumpus(u, v))));
            end
        end
        # the state at time 0
        tell(kb, location(1, 1, 0));
        for i in 1:dimrow, j in 1:dimrow
            tell(kb, logic_implies(location(i, j, 0), logic_equiv(percept_breeze(0), breeze(i, j))));
            tell(kb, logic_implies(location(i, j, 0), logic_equiv(percept_stench(0), stench(i, j))));
            tell(kb, logic_equiv(ok_to_move(i, j, 0), logic_and(logic_not(pit(i, j)), logic_not(logic_and(wumpus(i, j), wumpus_alive(0))))));
            if (i != 1 || j != 1)
                tell(kb, logic_not(location(i, j, 0)));
            end
        end
        for e in (wumpus_alive(0), have_arrow(0), facing_east(0),
                logic_not(facing_north(0)), logic_not(facing_south(0)), logic_not(facing_west(0)))
            tell(kb, e);
        end
        return kb;
    end
end

function tell(kb::WumpusKnowledgeBase, e::Expression)
    append!(kb.clauses, conjuncts(to_conjunctive_normal_form(e)));
    nothing;
end

"""
    make_action_sentence(kb::WumpusKnowledgeBase, action::Expression, time)

Tell the knowledge base that the action was taken at the time, and none of the other actions.
"""
function make_action_sentence(kb::WumpusKnowledgeBase, action::Expression, time)
    for a in (move_forward(time), shoot(time), turn_left(time), turn_right(time))
        tell(kb, (a == action) ? a : logic_not(a));
    end
    nothing;
end

"""
    make_percept_sentence(kb::WumpusKnowledgeBase, percepts, time)

Tell the knowledge base which of the percepts "Glitter", "Bump", "Stench", "Breeze" and "Scream"
hold at the time ('percepts' is a collection of their names, or 'nothing').
"""
function make_percept_sentence(kb::WumpusKnowledgeBase, percepts, time)
    local names = (percepts === nothing) ? String[] : (percepts isa String) ? [percepts] : collect(percepts);
    for (name, sentence) in (("Glitter", percept_glitter), ("Bump", percept_bump), ("Stench", percept_stench),
                            ("Breeze", percept_breeze), ("Scream", percept_scream))
        tell(kb, (name in names) ? sentence(time) : logic_not(sentence(time)));
    end
    nothing;
end

"""
    add_temporal_sentences(kb::WumpusKnowledgeBase, time::Int64)

Tell the knowledge base the successor-state axioms (section 7.7.1) that relate the time to the
previous one: the location, its percepts and safety, the orientation, the arrow and the wumpus.
"""
function add_temporal_sentences(kb::WumpusKnowledgeBase, time::Int64)
    time == 0 && return nothing;
    local t = time - 1;
    local n = kb.dimrow;
    for i in 1:n, j in 1:n
        tell(kb, logic_implies(location(i, j, time), logic_equiv(percept_breeze(time), breeze(i, j))));
        tell(kb, logic_implies(location(i, j, time), logic_equiv(percept_stench(time), stench(i, j))));
        # the agent is in [i, j] if it was there and did not move (or bumped), or it moved there
        local s = Expression[logic_and(location(i, j, t), Expression("|", logic_not(move_forward(t)), percept_bump(time)))];
        (i != 1) && push!(s, logic_and(location(i - 1, j, t), facing_east(t), move_forward(t)));
        (i != n) && push!(s, logic_and(location(i + 1, j, t), facing_west(t), move_forward(t)));
        (j != 1) && push!(s, logic_and(location(i, j - 1, t), facing_north(t), move_forward(t)));
        (j != n) && push!(s, logic_and(location(i, j + 1, t), facing_south(t), move_forward(t)));
        tell(kb, logic_equiv(location(i, j, time), logic_or(s)));
        tell(kb, logic_equiv(ok_to_move(i, j, time), logic_and(logic_not(pit(i, j)), logic_not(logic_and(wumpus(i, j), wumpus_alive(time))))));
    end
    local unchanged(f) = logic_and(f(t), logic_not(turn_left(t)), logic_not(turn_right(t)));
    tell(kb, logic_equiv(facing_east(time), logic_or([logic_and(facing_north(t), turn_right(t)),
                                                    logic_and(facing_south(t), turn_left(t)), unchanged(facing_east)])));
    tell(kb, logic_equiv(facing_west(time), logic_or([logic_and(facing_north(t), turn_left(t)),
                                                    logic_and(facing_south(t), turn_right(t)), unchanged(facing_west)])));
    tell(kb, logic_equiv(facing_north(time), logic_or([logic_and(facing_east(t), turn_left(t)),
                                                    logic_and(facing_west(t), turn_right(t)), unchanged(facing_north)])));
    tell(kb, logic_equiv(facing_south(time), logic_or([logic_and(facing_west(t), turn_left(t)),
                                                    logic_and(facing_east(t), turn_right(t)), unchanged(facing_south)])));
    tell(kb, logic_implies(move_forward(t), logic_and(logic_not(turn_right(t)), logic_not(turn_left(t)))));
    tell(kb, logic_equiv(have_arrow(time), logic_and(have_arrow(t), logic_not(shoot(t)))));
    tell(kb, logic_equiv(wumpus_alive(time), logic_and(wumpus_alive(t), logic_not(percept_scream(time)))));
    nothing;
end

"""
    ask_if_true(kb::WumpusKnowledgeBase, query::Expression)

Return whether the knowledge base entails the query, i.e., whether the knowledge base with the
negated query is unsatisfiable (by DPLL).
"""
function ask_if_true(kb::WumpusKnowledgeBase, query::Expression)
    return dpll_satisfiable(associate("&", Tuple(vcat(kb.clauses, conjuncts(to_conjunctive_normal_form(logic_not(query))))))) === false;
end
