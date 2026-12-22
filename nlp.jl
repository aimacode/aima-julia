
export Rules, Lexicon, Grammar,
        rewrites_for, is_category, cnf_rules, rewrite, generate_random_sentence,
        ProbabilityRules, ProbabilityLexicon, ProbabilityGrammar,
        to_cnf_grammar, Chart, parse_sentence, cyk_parse, inside_probability,
        ParseTree, parse_treebank, tree_words, tree_traces, sentence_tree,
        subspan, TextParsingProblem, astar_search_parsing, beam_search_parsing,
        Page, load_page_html, determine_inlinks, find_outlinks, init_pages, only_wikipedia_urls,
        expand_pages, relevant_pages, normalize_pages,
        ConvergenceDetector, detect_convergence, get_inlinks, get_outlinks, HITS;

"""
    Rules(rules_array::Array{T}) where {T <: Pair}

Return a Dict of mappings for symbols (lexical categories) to alternative sequences.
"""
function Rules(rules_array::Array{T, 1}) where {T <: Pair}
    local rules::Dict = Dict();
    for (lhs, rhs) in rules_array
        rules[lhs] = collect(map(String, split(strip(ss))) for ss in map(String, split(rhs, ['|'])));
    end
    return rules;
end

"""
    Lexicon(rules_array::Array{T}) where {T <: Pair}

Return a Dict of mappings for symbols (lexical categories) to alternative words.

The lexicon is the list of allowable words.
"""
function Lexicon(rules_array::Array{T, 1}) where {T <: Pair}
    local rules::Dict = Dict();
    for (lhs, rhs) in rules_array
        rules[lhs] = collect(strip(ss) for ss in map(String, split(rhs, "|")));
    end
    return rules;
end

#=

    Grammar consists of a set of rules and a lexicon.

=#
struct Grammar
    name::String
    rules::Dict
    lexicon::Dict
    categories::Dict

    function Grammar(name::String, rules::Dict, lexicon::Dict)
        local ng::Grammar = new(name, rules, lexicon, Dict());
        for (category, words) in ng.lexicon
            for word in words
                ng.categories[word] = push!(get!(ng.categories, word, Array{String, 1}()), category);
            end
        end
        return ng;
    end
end

"""
    rewrites_for(g::Grammar, cat::String)

Return an Array of possible rhs's that category 'cat' can be rewritten as.
"""
function rewrites_for(g::Grammar, cat::String)
    return get(g.rules, cat, Array{String, 1}());
end

"""
    is_category(g::Grammar, word::String, cat::String)

Return whether the given word 'word' is of category 'cat'.
"""
function is_category(g::Grammar, word::String, cat::String)
    return (cat in get(g.categories, word, []));      # an unknown word has no category
end

"""
    cnf_rules(g::Grammar)

Return the rules of grammar 'g' as an Array of Tuples (X, Y, Z) such that X -> Y Z.
"""
function cnf_rules(g::Grammar)
    local cnf::AbstractVector = [];
    for (x, rules) in g.rules
        for (y, z) in rules
            push!(cnf, (x, y, z));
        end
    end
    return cnf;
end

"""
    rewrite(g::Grammar, tokens::AbstractVector, into::AbstractVector)

Return the resulting array of words by replacing each token in 'tokens' with a random word.
"""
function rewrite(g::Grammar, tokens::AbstractVector, into::AbstractVector)
    for token in tokens
        if (token in keys(g.rules))
            rewrite(g, rand(RandomDeviceInstance, g.rules[token]), into);
        elseif (token in keys(g.lexicon))
            push!(into, rand(RandomDeviceInstance, g.lexicon[token]));
        else
            push!(into, token);
        end
    end
    return into;
end

"""
    generate_random_sentence(g::Grammar, categories::String)
    generate_random_sentence(g::Grammar)

Return a randomly generated sentence as a String by using the given categories 'categories'.
"""
function generate_random_sentence(g::Grammar, categories::String)
    return join(rewrite(g, split(categories), []), " ");
end

function generate_random_sentence(g::Grammar)
    return generate_random_sentence(g, "S");
end

"""
    ProbabilityRules(rules_array::Array{T}) where {T <: Pair}

Return a Dict of mappings for symbols (lexical categories) to alternative sequences with probabilities.
"""
function ProbabilityRules(rules_array::Array{T, 1}) where {T <: Pair}
    local rules::Dict = Dict();
    for (lhs, rhs) in rules_array
        rules[lhs] = [];
        local rhs_split::AbstractVector = collect(map(String, split(strip(ss))) for ss in map(String, split(rhs, ['|'])));
        for rule in rhs_split
            local rule_probability::Float64 = parse(Float64, rule[end][2:(end - 1)]);
            local rule_tuple::Tuple = (rule[1:(end - 1)], rule_probability);
            push!(rules[lhs], rule_tuple);
        end
    end
    return rules;
end

"""
    ProbabilityLexicon(rules_array::Array{T}) where {T <: Pair}

Return a Dict of mappings for symbols (lexical categories) to alternative words with probabilities.

The lexicon is the list of allowable words.
"""
function ProbabilityLexicon(rules_array::Array{T, 1}) where {T <: Pair}
    local rules::Dict = Dict();
    for (lhs, rhs) in rules_array
        rules[lhs] = [];
        local rhs_split::AbstractVector = collect(map(String, split(strip(word))) for word in map(String, split(rhs, ['|'])));
        for rule in rhs_split
            local word_probability::Float64 = parse(Float64, rule[end][2:(end - 1)]);
            local rule_word::String = rule[1];
            local rule_tuple::Tuple = (rule_word, word_probability);
            push!(rules[lhs], rule_tuple);
        end
    end
    return rules;
end

#=

    ProbabilityGrammar consists of a set of rules and a lexicon.

=#
struct ProbabilityGrammar
    name::String
    rules::Dict
    lexicon::Dict
    categories::Dict

    function ProbabilityGrammar(name::String, rules::Dict, lexicon::Dict)
        local npg::ProbabilityGrammar = new(name, rules, lexicon, Dict());
        for (category, words) in npg.lexicon
            for (word, p) in words
                npg.categories[word] = push!(get!(npg.categories, word, []), (category, p));
            end
        end
        return npg;
    end
end

"""
    rewrites_for(pg::ProbabilityGrammar, cat::String)

Return an Array of possible rhs's that category 'cat' can be rewritten as.
"""
function rewrites_for(pg::ProbabilityGrammar, cat::String)
    return get(pg.rules, cat, []);
end

"""
    is_category(pg::ProbabilityGrammar, word::String, cat::String)

Return whether the given word 'word' is of category 'cat'.
"""
function is_category(pg::ProbabilityGrammar, word::String, cat::String)
    return (cat in map(first, get(pg.categories, word, [])));
end

"""
    cnf_rules(pg::ProbabilityGrammar)

Return the rules of grammar 'pg' as an Array of Tuples (X, Y, Z, p) such that X -> Y Z [p].
"""
function cnf_rules(pg::ProbabilityGrammar)
    local cnf::AbstractVector = [];
    for (x, rules) in pg.rules
        for ((y, z), p) in rules
            push!(cnf, (x, y, z, p));
        end
    end
    return cnf;
end

"""
    rewrite(pg::ProbabilityGrammar, tokens::AbstractVector, into::AbstractVector)

Return the resulting array of words by replacing each token in 'tokens' with a random word.
"""
function rewrite(pg::ProbabilityGrammar, tokens::AbstractVector, into::AbstractVector)
    local p::Float64;

    for token in tokens
        if (token in keys(pg.rules))
            local non_terminal_symbols::AbstractVector;
            non_terminal_symbols, p = weighted_choice(pg.rules[token]);
            into[2] = into[2] * p;
            rewrite(pg, non_terminal_symbols, into);
        elseif (token in keys(pg.lexicon))
            local terminal_symbol::String;
            terminal_symbol, p = weighted_choice(pg.lexicon[token]);
            push!(into[1], terminal_symbol);
            into[2] = into[2] * p;
        else
            push!(into[1], token);
        end
    end
    return into;
end

"""
    generate_random_sentence(pg::ProbabilityGrammar, categories::String)
    generate_random_sentence(pg::ProbabilityGrammar)

Return a randomly generated sentence as a String by using the given categories 'categories'.
"""
function generate_random_sentence(pg::ProbabilityGrammar, categories::String)
    local rewritten_sentence::AbstractVector;
    local p::Float64;
    rewritten_sentence, p = rewrite(pg, split(categories), [[], 1.0]);
    return (join(rewritten_sentence, " "), p);
end

function generate_random_sentence(pg::ProbabilityGrammar)
    return generate_random_sentence(pg, "S");
end

"""
    to_cnf_grammar(grammar::Union{Grammar, ProbabilityGrammar}; start::String="S")

Return the grammar converted into Chomsky Normal Form (Exercise 23.10), where every rule is
X -> Y Z or X -> word and the start symbol never occurs on a right-hand side, by the five steps
of the exercise: (a) a new start symbol S' takes the place of S everywhere and S -> S' is added;
(b) rules with an empty right-hand side are not supported (the grammars of the book have none);
(c) a word inside a longer right-hand side is replaced by a new symbol W_word with W_word -> word;
(d) each unit rule X -> Y is replaced by X -> rhs for every rule Y -> rhs, multiplying the
probabilities (a cycle of unit rules only adds derivations that already exist in a Grammar, and
is an error in a ProbabilityGrammar); (e) each X -> Y Z ... is split into X -> Y Z' and
Z' -> Z ..., where the new symbol is named after the symbols it stands for. The symbols that the
start symbol can no longer reach are dropped. The result has the type of the argument and
generates the same sentences (with the same probabilities, for a ProbabilityGrammar).
"""
function to_cnf_grammar(grammar::Union{Grammar, ProbabilityGrammar}; start::String="S")
    local probabilistic::Bool = (grammar isa ProbabilityGrammar);
    local rules = Tuple{String, Vector{String}, Float64}[];
    for lhs in sort(collect(keys(grammar.rules))), alternative in grammar.rules[lhs]
        local rhs, p = probabilistic ? alternative : (alternative, 1.0);
        push!(rules, (String(lhs), map(String, rhs), Float64(p)));
    end
    local lexicon = Tuple{String, String, Float64}[];
    for category in sort(collect(keys(grammar.lexicon))), entry in grammar.lexicon[category]
        local word, p = probabilistic ? entry : (entry, 1.0);
        push!(lexicon, (String(category), String(word), Float64(p)));
    end
    local names = Set{String}(vcat(map(String, collect(keys(grammar.rules))), map(String, collect(keys(grammar.lexicon)))));
    function fresh(name::String)
        while (name in names)
            name = name * "'";
        end
        push!(names, name);
        return name;
    end
    # (a) a new start symbol, which then occurs only on the left-hand side of S -> S'
    local new_start::String = fresh(start * "'");
    local rename = (s -> (s == start) ? new_start : s);
    rules = [(rename(lhs), map(rename, rhs), p) for (lhs, rhs, p) in rules];
    lexicon = [(rename(category), word, p) for (category, word, p) in lexicon];
    push!(rules, (start, [new_start], 1.0));
    # (b) no empty right-hand sides
    if (any(isempty(rhs) for (_, rhs, _) in rules))
        error("to_cnf_grammar(): rules with an empty right-hand side are not supported!");
    end
    # (c) words only in rules of the form X -> word
    local categories = union(Set(lhs for (lhs, _, _) in rules), Set(category for (category, _, _) in lexicon));
    local word_symbols = Dict{String, String}();
    local step_c = Tuple{String, Vector{String}, Float64}[];
    for (lhs, rhs, p) in rules
        if ((length(rhs) == 1) && !(rhs[1] in categories))
            push!(lexicon, (lhs, rhs[1], p));
            continue;
        end
        for s in rhs
            if (!(s in categories) && !haskey(word_symbols, s))
                word_symbols[s] = fresh("W_" * s);
                push!(lexicon, (word_symbols[s], s, 1.0));
            end
        end
        push!(step_c, (lhs, [get(word_symbols, s, s) for s in rhs], p));
    end
    rules = step_c;
    # (d) no unit rules X -> Y: X takes the rules and the words of every Y it reaches
    local units = Dict{String, Vector{Tuple{String, Float64}}}();
    for (lhs, rhs, p) in rules
        if (length(rhs) == 1)
            push!(get!(units, lhs, Tuple{String, Float64}[]), (rhs[1], p));
        end
    end
    function reach(X::String, p::Float64, chain::Set{String}, out::AbstractVector)
        for (Y, q) in get(units, X, Tuple{String, Float64}[])
            if (Y in chain)
                if (probabilistic)
                    error("to_cnf_grammar(): a cycle of unit rules through ", Y, "!");
                end
                continue;
            end
            push!(out, (Y, p * q));
            reach(Y, p * q, union(chain, Set([Y])), out);
        end
        return out;
    end
    local merged = Dict{Tuple{String, Vector{String}}, Float64}();
    local words = Dict{Tuple{String, String}, Float64}();
    for X in unique(vcat([lhs for (lhs, _, _) in rules], [category for (category, _, _) in lexicon]))
        for (Y, q) in vcat([(X, 1.0)], reach(X, 1.0, Set([X]), Tuple{String, Float64}[]))
            for (lhs, rhs, p) in rules
                if ((lhs == Y) && (length(rhs) > 1))
                    merged[(X, rhs)] = get(merged, (X, rhs), 0.0) + q * p;
                end
            end
            for (category, word, p) in lexicon
                if (category == Y)
                    words[(X, word)] = get(words, (X, word), 0.0) + q * p;
                end
            end
        end
    end
    # (e) binary right-hand sides, sharing the new symbol of a common tail
    local tails = Dict{Vector{String}, String}();
    local binary = Dict{Tuple{String, Vector{String}}, Float64}();
    function tail_symbol(tail::Vector{String})
        if (!haskey(tails, tail))
            tails[tail] = fresh(join(tail, "_"));
            local key = (tails[tail], (length(tail) == 2) ? tail : [tail[1], tail_symbol(tail[2:end])]);
            binary[key] = get(binary, key, 0.0) + 1.0;
        end
        return tails[tail];
    end
    for (lhs, rhs) in sort(collect(keys(merged)))
        local key = (lhs, (length(rhs) == 2) ? rhs : [rhs[1], tail_symbol(rhs[2:end])]);
        binary[key] = get(binary, key, 0.0) + merged[(lhs, rhs)];
    end
    # keep only what the start symbol reaches
    local reachable, frontier = Set([start]), [start];
    while (!isempty(frontier))
        local X = pop!(frontier);
        for (lhs, rhs) in keys(binary)
            if (lhs == X)
                for s in rhs
                    if (!(s in reachable))
                        push!(reachable, s);
                        push!(frontier, s);
                    end
                end
            end
        end
    end
    local new_rules, new_lexicon = Dict(), Dict();
    for (lhs, rhs) in sort(collect(keys(binary)))
        if (lhs in reachable)
            push!(get!(new_rules, lhs, []), probabilistic ? (rhs, binary[(lhs, rhs)]) : rhs);
        end
    end
    for (category, word) in sort(collect(keys(words)))
        if (category in reachable)
            push!(get!(new_lexicon, category, []), probabilistic ? (word, words[(category, word)]) : word);
        end
    end
    return probabilistic ? ProbabilityGrammar(grammar.name * " (CNF)", new_rules, new_lexicon) :
                            Grammar(grammar.name * " (CNF)", new_rules, new_lexicon);
end

"""
    subspan(N::Int64)

Return the tuples (i, j, k) of the spans (i, k) of a sentence of N words with i <= j < k, by
increasing length, as the CYK algorithm visits them.
"""
function subspan(N::Int64)
    return [(i, j, i + len - 1) for len in 2:N for i in 1:(N + 1 - len) for j in i:(i + len - 2)];
end

#=

    TextParsingProblem is the bottom-up parsing of the words 'initial' into the goal symbol by the

    grammar: an action replaces a word with one of its categories or, once only categories are

    left, a span of categories with the left-hand side of a rule that produces it.

=#
struct TextParsingProblem <: AbstractProblem
    initial::Vector{String}
    grammar::Grammar
    goal::String
    combinations::Dict{String, Vector{String}}

    function TextParsingProblem(initial::AbstractVector, grammar::Grammar; goal::String="S")
        local combinations = Dict{String, Vector{String}}();
        for lhs in sort(collect(keys(grammar.rules)))
            for rhs in grammar.rules[lhs]
                push!(get!(combinations, join(rhs, " "), String[]), lhs);
            end
        end
        return new(map(String, initial), grammar, goal, combinations);
    end
end

function actions(problem::TextParsingProblem, state::Vector{String})
    local successors = Vector{String}[];
    for (i, word) in enumerate(state)
        for X in get(problem.grammar.categories, word, String[])
            local s = copy(state);
            s[i] = X;
            push!(successors, s);
        end
    end
    if (isempty(successors))
        for first_index in 1:length(state), last_index in first_index:length(state)
            for c in get(problem.combinations, join(state[first_index:last_index], " "), String[])
                push!(successors, vcat(state[1:(first_index - 1)], [c], state[(last_index + 1):end]));
            end
        end
    end
    return successors;
end

get_result(problem::TextParsingProblem, state::Vector{String}, action::Vector{String}) = action;

goal_test(problem::TextParsingProblem, state::Vector{String}) = (state == [problem.goal]);

heuristic(problem::TextParsingProblem, node::Node) = Float64(length(node.state));

"""
    astar_search_parsing(words::AbstractVector, grammar::Grammar)

Return the goal symbol "S" if the A* search parses the words bottom-up into a sentence of the
grammar, with f = g + h both measured by the number of symbols left, or 'false'.
"""
function astar_search_parsing(words::AbstractVector, grammar::Grammar)
    local problem = TextParsingProblem(words, grammar);
    local frontier = PQueue();
    push!(frontier, (2 * length(problem.initial), problem.initial));
    local explored = Set{Vector{String}}([problem.initial]);
    while (length(frontier) != 0)
        local state = pop!(frontier);
        for new_state in actions(problem, state)
            if (goal_test(problem, new_state))
                return problem.goal;
            end
            if (!(new_state in explored))
                push!(explored, new_state);
                push!(frontier, (2 * length(new_state), new_state));
            end
        end
    end
    return false;
end

"""
    beam_search_parsing(words::AbstractVector, grammar::Grammar; b::Int64=3)

Return the goal symbol "S" if the beam search, which keeps the 'b' shortest states at each
step, parses the words bottom-up into a sentence of the grammar, or 'false'.
"""
function beam_search_parsing(words::AbstractVector, grammar::Grammar; b::Int64=3)
    local problem = TextParsingProblem(words, grammar);
    local frontier = [problem.initial];
    while (!isempty(frontier))
        local new_frontier = Vector{String}[];
        for state in frontier
            if (goal_test(problem, state))
                return problem.goal;
            end
            for new_state in actions(problem, state)
                if (new_state != state && !(new_state in new_frontier))
                    push!(new_frontier, new_state);
                end
            end
        end
        frontier = sort(new_frontier, by=(s -> (length(s), s)))[1:min(b, length(new_frontier))];
    end
    return false;
end

# Create a submodule to contain the following example grammars.
# These grammars are defined in the module path "aima.nlp".

module nlp

using ..aima;

epsilon_0 = Grammar("ε_0",
                    Rules(      # Grammar for ε_0 (Fig. 22.4 2nd edition)
                        ["S"=>"NP VP | S Conjunction S",
                        "NP"=>"Pronoun | Name | Noun | Article Noun | Digit Digit | NP PP | NP RelClause",
                        "VP"=>"Verb | VP NP | VP Adjective | VP PP | VP Adverb",
                        "PP"=>"Preposition NP",
                        "RelClause"=>"That VP"]),
                    Lexicon(    # Lexicon for ε_0 (Fig. 22.3 2nd edition)
                        ["Noun"=>"stench | breeze | glitter | nothing | wumpus | pit | pits | gold | east",
                        "Verb"=>"is | see | smell | shoot | fell | stinks | go | grab | carry | kill | turn | feel",
                        "Adjective"=>"right | left | east | south | back | smelly",
                        "Adverb"=>"here | there | nearby | ahead | right | left | east | south | back",
                        "Pronoun"=>"me | you | I | it",
                        "Name"=>"John | Mary | Boston | Aristotle",
                        "Article"=>"the | a | an",
                        "Preposition"=>"to | in | on | near",
                        "Conjunction"=>"and | or | but",
                        "Digit"=>"0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9",
                        "That"=>"that"
                        ]));

# An example grammar for testing
epsilon_ = Grammar("ε_",
                    Rules(["S"=>"NP VP",
                            "NP"=>"Art N | Pronoun",
                            "VP"=>"V NP"]),
                    Lexicon(["Art"=>"the | a",
                            "N"=>"man | woman | table | shoelace | saw",
                            "Pronoun"=>"I | you | it",
                            "V"=>"saw | liked | feel"]));

# An example grammar for testing
epsilon_np_ = Grammar("ε_NP_",
                    Rules(["NP"=>"Adj NP | N"]),
                    Lexicon(["Adj"=>"happy | handsome | hairy", "N"=>"man"]));

# ε_probability is a probabilistic grammar found in the Python notebook.
# The rules (Fig 23.2 3rd edition) for the language 'ε_probability' use the probabilities from the Python notebook.
epsilon_probability = ProbabilityGrammar("ε_probability", 
                                        ProbabilityRules(["S"=>"NP VP [0.6] | S Conjunction S [0.4]",
                                                        "NP"=>("Pronoun [0.2] | Name [0.05] | Noun [0.2] | "*
                                                                "Article Noun [0.15] | Article Adjs Noun [0.1] | "*
                                                                "Digit [0.05] | NP PP [0.15] | NP RelClause [0.1]"),
                                                        "VP"=>("Verb [0.3] | VP NP [0.2] | VP Adjective [0.25] | "*
                                                                "VP PP [0.15] | VP Adverb [0.1]"),
                                                        "Adjs"=>"Adjective [0.5] | Adjective Adjs [0.5]",
                                                        "PP"=>"Preposition NP [1]",
                                                        "RelClause"=>"RelPro VP [1]"]),
                                        ProbabilityLexicon(["Verb"=>"is [0.5] | say [0.3] | are [0.2]",
                                                            "Noun"=>"robot [0.4] | sheep [0.4] | fence [0.2]",
                                                            "Adjective"=>"good [0.5] | new [0.2] | sad [0.3]",
                                                            "Adverb"=>"here [0.6] | lightly [0.1] | now [0.3]",
                                                            "Pronoun"=>"me [0.3] | you [0.4] | he [0.3]",
                                                            "RelPro"=>"that [0.5] | who [0.3] | which [0.2]",
                                                            "Name"=>"john [0.4] | mary [0.4] | peter [0.2]",
                                                            "Article"=>"the [0.5] | a [0.25] | an [0.25]",
                                                            "Preposition"=>"to [0.4] | in [0.3] | at [0.3]",
                                                            "Conjuction"=>"and [0.5] | or [0.2] | but [0.3]",
                                                            "Digit"=>"0 [0.35] | 1 [0.35] | 2 [0.3]"])); 

epsilon_chomsky = Grammar("ε_chomsky",
                        Rules(["S"=>"NP VP",
                                "NP"=>"Article Noun | Adjective Noun",
                                "VP"=>"Verb NP | Verb Adjective"]),
                        Lexicon(["Article"=>"the | a | an",
                                "Noun"=>"robot | sheep | fence",
                                "Adjective"=>"good | new | sad",
                                "Verb"=>"is | say | are"]));

epsilon_probability_chomsky = ProbabilityGrammar("ε_probability_chomsky",
                                                ProbabilityRules(["S"=>"NP VP [1]",
                                                                "NP"=>"Article Noun [0.6] | Adjective Noun [0.4]",
                                                                "VP"=>"Verb NP [0.5] | Verb Adjective [0.5]"]),
                                                ProbabilityLexicon(["Article"=>"the [0.5] | a [0.25] | an [0.25]",
                                                                    "Noun"=>"robot [0.4] | sheep [0.4] | fence [0.2]",
                                                                    "Adjective"=>"good [0.5] | new [0.2] | sad [0.3]",
                                                                    "Verb"=>"is [0.5] | say [0.3] | are [0.2]"]));

end

#=

    Chart is a data structure used in the process of analyzing a string

    of words to uncover the phrase structure.

=#
mutable struct Chart
    trace::Bool
    grammar::Grammar
    chart::AbstractVector

    function Chart(g::Grammar; trace::Bool= false)
        return new(trace, g);
    end
end

"""
    parse_sentence(chart::Chart, words::String, categories::String)
    parse_sentence(chart::Chart, words::String)
    parse_sentence(chart::Chart, words::Array{String, 1}, categories::String)
    parse_sentence(chart::Chart, words::Array{String, 1})

Return an array of parses given the sentence 'words' and categories 'categories'.
"""
function parse_sentence(chart::Chart, words::String, categories::String)
    local words_array::Array{String, 1} = map(String, split(words));
    return parse_sentence(chart, words_array, categories);
end

function parse_sentence(chart::Chart, words::String)
    local words_array::Array{String, 1} = map(String, split(words));
    return parse_sentence(chart, words_array, "S");
end

function parse_sentence(chart::Chart, words::Array{String, 1}, categories::String)
    parse_words(chart, words, categories);
    # the complete edges of the category that span all the words, from 1 to length(words) + 1
    return collect([i, j, categories, found, []]
                    for (i, j, lhs, found, expects) in chart.chart[length(words) + 1]
                    if ((i == 1) && (lhs == categories) && isempty(expects)));
end

function parse_sentence(chart::Chart, words::Array{String, 1})
    return parse_sentence(chart, words, "S");
end

"""
    parse_words(chart::Chart, words::Array{String, 1}, categories::String)
    parse_words(chart::Chart, words::Array{String, 1})

Return an array of words given the array of 'words' and categories 'categories'.
"""
function parse_words(chart::Chart, words::Array{String, 1}, categories::String)
    chart.chart = collect([] for i in 1:(length(words) + 1));
    add_edge(chart, [1, 1, "S_", [], [categories]]);
    for i in 1:length(words)
        scanner(chart, i, words[i]);
    end
    return chart.chart;
end

function parse_words(chart::Chart, words::Array{String, 1})
    return parse_words(chart, words, "S");
end

"""
    add_edge(chart::Chart, edge::AbstractVector)

Add the given edge 'edge' to the chart 'chart'.
"""
function add_edge(chart::Chart, edge::AbstractVector)
    local start_index::Int64;
    local end_index::Int64;
    local lhs::String;
    local found::AbstractVector;
    local expects::AbstractVector;

    start_index, end_index, lhs, found, expects = edge;
    if (!(edge in chart.chart[end_index]))
        push!(chart.chart[end_index], edge);
        if (chart.trace)
            println("Chart: added ", edge);
        end
        if (length(expects) == 0)
            extender(chart, edge);
        else
            predictor(chart, edge);
        end
    end
    return nothing;
end

"""
    scanner(chart::Chart, index::Int64, word::String)

Extend the edge for given index 'index' if the given word 'word' and its category are expected.
"""
function scanner(chart::Chart, index::Int64, word::String)
    for (i, j, A, alpha, Bb) in chart.chart[index]
        if ((length(Bb) != 0) && (is_category(chart.grammar, word, Bb[1])))
            add_edge(chart, [i, (j + 1), A, vcat(alpha, [(Bb[1], word)]), Bb[2:end]]);
        end
    end
    return nothing;
end

"""
    predictor(chart::Chart, edge::AbstractVector)

Add edges with rules for 'B' that may help in extending the given edge 'edge'.
"""
function predictor(chart::Chart, edge::AbstractVector)
    local i::Int64;
    local j::Int64;
    local A::String;
    local alpha::AbstractVector;
    local Bb::AbstractVector;

    i, j, A, alpha, Bb = edge;
    local B::String = Bb[1];
    if (haskey(chart.grammar.rules, B))
        for rhs in rewrites_for(chart.grammar, B)
            add_edge(chart, [j, j, B, [], rhs]);
        end
    end
    return nothing;
end

"""
    extender(chart::Chart, edge::AbstractVector)

Extend whatever edge can be extended from the given edge 'edge' to the chart 'chart'.
"""
function extender(chart::Chart, edge::AbstractVector)
    local m::Int64;
    local n::Int64;
    local B::String;
    local found::AbstractVector;
    local expects::AbstractVector;

    m, n, B, found, expects = edge;
    for (i, j, A, alpha, B1b) in chart.chart[m]
        if ((length(B1b) != 0) && (B == B1b[1]))
            add_edge(chart, [i, n, A, vcat(alpha, [edge]), B1b[2:end]]);
        end
    end
    return nothing;
end

"""
    cyk_parse(words::Array{String, 1}, grammar::ProbabilityGrammar)

Return the resulting table as a Dict by applying the CYK algorithm (Fig. 23.5) on the
given sequence of words 'words' and grammar 'grammar'.
"""
function cyk_parse(words::Array{String, 1}, grammar::ProbabilityGrammar)
    local N::Int64 = length(words);
    local P::Dict = Dict();

    for (i, word) in enumerate(words)
        for (X, p) in get!(grammar.categories, word, [])
            P[(X, i, 1)] = p;
        end
    end

    for l in 2:N
        for start_index in 1:(N - l + 1)
            for len1 in 1:(l - 1)
                local len2::Int64 = l - len1;
                for (X, Y, Z, p) in cnf_rules(grammar)
                    P[(X, start_index, l)] = max(get!(P, (X, start_index, l), 0.0),
                                                (get!(P, (Y, start_index, len1), 0.0)
                                                * get!(P, (Z, start_index + len1, len2), 0.0) * p));
                end
            end
        end
    end
    return P;
end

"""
    inside_probability(words::Array{String, 1}, grammar::ProbabilityGrammar; start::String="S")

Return the probability P(words) that 'grammar' assigns to the sentence 'words', summed over all its
parse trees with root 'start', by the inside algorithm (section 23.3): the dynamic program of
cyk_parse() with a sum in place of the max, so that P[(X, i, l)] is the probability that X derives
the l words from the i-th on. A grammar that is not in Chomsky Normal Form is first converted with
to_cnf_grammar(), which keeps the probability of every sentence.
"""
function inside_probability(words::Array{String, 1}, grammar::ProbabilityGrammar; start::String="S")
    if (!all((length(rhs) == 2) && all(haskey(grammar.rules, s) || haskey(grammar.lexicon, s) for s in rhs)
                for alternatives in values(grammar.rules) for (rhs, _) in alternatives))
        grammar = to_cnf_grammar(grammar, start=start);
    end
    local N::Int64 = length(words);
    local P::Dict = Dict();
    for (i, word) in enumerate(words)
        for (X, p) in get(grammar.categories, word, [])
            P[(X, i, 1)] = get(P, (X, i, 1), 0.0) + p;
        end
    end
    local rules::AbstractVector = cnf_rules(grammar);
    for l in 2:N
        for start_index in 1:(N - l + 1)
            for len1 in 1:(l - 1)
                local len2::Int64 = l - len1;
                for (X, Y, Z, p) in rules
                    P[(X, start_index, l)] = (get(P, (X, start_index, l), 0.0)
                                                + (get(P, (Y, start_index, len1), 0.0)
                                                * get(P, (Z, start_index + len1, len2), 0.0) * p));
                end
            end
        end
    end
    return get(P, (start, 1, N), 0.0);
end

#=

    ParseTree is a parse-tree node with a root label and an array of leaves, which are either

    words (strings) or subtrees.

=#
struct ParseTree
    root::String
    leaves::AbstractVector

    function ParseTree(root::String, leaves::Vararg{Any})
        return new(root, collect(Any, leaves));
    end
end

"""
    parse_treebank(text::String)

Read a tree in the bracketed notation of the Penn Treebank, e.g., "(S (NP-2 Her eyes) (VP were ...))",
into a ParseTree whose leaves are the words and the subtrees.
"""
function parse_treebank(text::String)
    local tokens::Array{String, 1} = map(String, split(replace(replace(text, "(" => " ( "), ")" => " ) ")));
    if (length(tokens) < 3 || tokens[2] == ")")
        error("parse_treebank(): The text holds no tree with a root!");
    end
    local read_tree::Function = (function(i::Int64)
                                    if (tokens[i] != "(")
                                        error("parse_treebank(): A tree starts with (!");
                                    end
                                    local root::String = tokens[i + 1];
                                    local children::AbstractVector = [];
                                    i = i + 2;
                                    while (tokens[i] != ")")
                                        if (tokens[i] == "(")
                                            local child::ParseTree;
                                            child, i = read_tree(i);
                                            push!(children, child);
                                        else
                                            push!(children, tokens[i]);
                                            i = i + 1;
                                        end
                                    end
                                    return ParseTree(root, children...), i + 1;
                                end);
    local tree::ParseTree, last_index::Int64 = read_tree(1);
    if (last_index != length(tokens) + 1)
        error("parse_treebank(): Found text after the end of the tree!");
    end
    return tree;
end

"""
    tree_words(tree::ParseTree)

Return the words of the given tree, left to right, without the traces such as "*-1".
"""
function tree_words(tree::ParseTree)
    local words::Array{String, 1} = Array{String, 1}();
    for leaf in tree.leaves
        if (typeof(leaf) <: ParseTree)
            append!(words, tree_words(leaf));
        elseif (!startswith(leaf, "*"))
            push!(words, leaf);
        end
    end
    return words;
end

"""
    tree_traces(tree::ParseTree)

Return a dictionary that maps the index of every trace (the n in "*-n") to the words of the
constituent labelled with "-n", the phrase that moved there.
"""
function tree_traces(tree::ParseTree)
    local labelled::Dict{String, Array{String, 1}} = Dict{String, Array{String, 1}}();
    local traces::Set{String} = Set{String}();
    local visit::Function = (function(t::ParseTree)
                                local i::Union{Nothing, Int64} = findlast(isequal('-'), t.root);
                                if (!(i === nothing) && (i > 1) && (i < length(t.root)) && all(isdigit, t.root[(i + 1):end]))
                                    labelled[t.root[(i + 1):end]] = tree_words(t);
                                end
                                for leaf in t.leaves
                                    if (typeof(leaf) <: ParseTree)
                                        visit(leaf);
                                    elseif (startswith(leaf, "*-"))
                                        push!(traces, leaf[3:end]);
                                    end
                                end
                                nothing;
                            end);
    visit(tree);
    return Dict{String, Array{String, 1}}(n=>labelled[n] for n in traces if haskey(labelled, n));
end

# The annotated Penn Treebank tree (Fig. 23.8) of "Her eyes were glazed as if she didn't hear
# or even see him.": the traces *-2 and *-1 stand for the moved phrases [NP-2 Her eyes] and [NP-1 him].
sentence_tree = parse_treebank("""
(S (NP-2 Her eyes)
   (VP were
       (VP glazed
           (NP *-2)
           (SBAR-ADV as if
               (S (NP she)
                  (VP did n't
                      (VP (VP hear (NP *-1))
                          or
                          (VP (ADVP even) see (NP *-1))
                          (NP-1 him)))))))
   .)
""");

#=

    Page consists of an address, an array of inlinks, an array of outlinks, a hub score, and an authority score.

=#
mutable struct Page
    address::String
    inlinks::AbstractVector
    outlinks::AbstractVector
    hub::Float64
    authority::Float64

    function Page(address::String; inlinks::AbstractVector=[], outlinks::AbstractVector=[], hub::Int64=0, authority::Int64=0)
        return new(address, inlinks, outlinks, hub, authority);
    end
end

"""
    load_page_html(addresses::AbstractVector)

Return a Dict of page content for the given URLs 'addresses' by downloading the HTML pages.
"""
function load_page_html(addresses::AbstractVector)
    local content::Dict = Dict();
    for address in addresses
        local tmp_file::Tuple = mktemp(pwd());
        close(tmp_file[2]);
        rm(tmp_file[1]);
        download(address, tmp_file[1]);
        local raw_html::String = String(read(tmp_file[1]));
        rm(tmp_file[1]);
        local html::String = replace(raw_html, @r_str("<head>(.*)</head>", "s")=>"");
        content[address] = html;
    end
    return content;
end

"""
    determine_inlinks(page::Page, pages_index::Dict)

Return an Array of inlinks for the given page 'page'.
"""
function determine_inlinks(page::Page, pages_index::Dict)
    local inlinks::AbstractVector = [];
    for (address, index_page) in pages_index
        if (page.address == index_page.address)
            continue;
        elseif (page.address in index_page.outlinks)
            push!(inlinks, address);
        end
    end
    return inlinks;
end

"""
    find_outlinks(page::Page, pages_content::Dict)
    find_outlinks(page::Page, pages_content::Dict, handle_urls::Function)

Return an Array of outlinks to other pages for the given page 'page'.

If the argument 'handle_urls' is given, the resulting array is returned
after the function is applied to the array of outlinks.
"""
function find_outlinks(page::Page, pages_content::Dict)
    local urls::AbstractVector = Array{String, 1}();
    for regex_m in eachmatch(r"href=['\"]?([^'\" >]+)", pages_content[page.address])
        push!(urls, String(regex_m.captures[1]));
    end
    return urls;
end

function find_outlinks(page::Page, pages_content::Dict, handle_urls::Function)
    local urls::AbstractVector = Array{String, 1}();
    for regex_m in eachmatch(r"href=['\"]?([^'\" >]+)", pages_content[page.address])
        push!(urls, String(regex_m.captures[1]));
    end
    return handle_urls(urls);
end

"""
    init_pages(addresses::AbstractVector)

Return a Dict of pages from the given array of URLs 'addresses'.
"""
function init_pages(addresses::AbstractVector)
    local pages::Dict = Dict();
    for address in addresses
        pages[address] = Page(address);
    end
    return pages;
end

"""
    only_wikipedia_urls(urls::AbstractVector)

Return an Array of wikipedia URLs where relative wiki URLs are converted to their absolute URL.
"""
function only_wikipedia_urls(urls::AbstractVector)
    local wiki_urls::AbstractVector = collect(url for url in urls if (startswith(url, "/wiki/")));
    return collect(("https://en.wikipedia.org" * url) for url in wiki_urls);
end

"""
    expand_pages(pages::Dict, pages_index::Dict)

Return the Dict of expanded pages by adding in every page that links to
or is linked from one of the relevant pages.
"""
function expand_pages(pages::Dict, pages_index::Dict)
    local expanded::Dict = Dict();
    for (address, page) in pages
        if (!haskey(expanded, address))
            expanded[address] = page;
        end
        for inlink in page.inlinks
            if (!haskey(expanded, inlink))
                expanded[inlink] = pages_index[inlink];
            end
        end
        for outlink in page.outlinks
            if (!haskey(expanded, outlink))
                expanded[outlink] = pages_index[outlink];
            end
        end
    end
    return expanded;
end

"""
    relevant_pages(query::String, pages_index::Dict, pages_content::Dict)

Return a Dict of pages that contain all of the query words in 'query'.
These pages are found by intersecting the hit lists of the query words.
"""
function relevant_pages(query::String, pages_index::Dict, pages_content::Dict)
    local hit_intersection::Set = Set(collect(keys(pages_index)));
    local query_words::AbstractVector = map(String, split(query));
    for query_word in query_words
        local hit_list::Set = Set();
        for address in keys(pages_index)
            if (occursin(lowercase(query_word), lowercase(pages_content[address])))
                push!(hit_list, address);
            end
        end
        hit_intersection = intersect(hit_intersection, hit_list);
    end
    return Dict(collect((address, pages_index[address]) for address in hit_intersection));
end

"""
    normalize_pages(pages::Dict)

Divide the scores of each page in 'pages' by the sum of all the squares of all pages' scores
(separately for both the authority and hubs scores). 
"""
function normalize_pages(pages::Dict)
    local summed_hub::Float64 = sum(collect(page.hub^2 for page in values(pages)));
    local summed_authority::Float64 = sum(collect(page.authority^2 for page in values(pages)));
    local sqrt_summed_hub::Float64 = sqrt(summed_hub);
    local sqrt_summed_authority::Float64 = sqrt(summed_authority);
    # scores that are all 0 (pages without links) stay 0 instead of becoming 0 / 0
    for address in keys(pages)
        (sqrt_summed_hub > 0) && (pages[address].hub = pages[address].hub / sqrt_summed_hub);
        (sqrt_summed_authority > 0) && (pages[address].authority = pages[address].authority / sqrt_summed_authority);
    end
    return nothing;
end

#=

    ConvergenceDetector contains the hub history and authorities history for a set of pages.

=#
struct ConvergenceDetector
    hub_history::AbstractVector
    authority_history::AbstractVector

    function ConvergenceDetector()
        return new([], []);
    end
end

"""
    detect_convergence(cd::ConvergenceDetector, pages_index::Dict)

Return a boolean indicating if both the 'hub' and 'authority' values of the pages
in 'pages_index' have converged.
"""
function detect_convergence(cd::ConvergenceDetector, pages_index::Dict)
    local current_hubs::AbstractVector = collect(page.hub for page in values(pages_index));
    local current_authorities::AbstractVector = collect(page.authority for page in values(pages_index));
    if (length(cd.hub_history) != 0)
        local diffs_hub::AbstractVector = collect(abs(x - y) for (x, y) in zip(current_hubs, cd.hub_history[end]));
        local diffs_authority::AbstractVector = collect(abs(x - y) for (x, y) in zip(current_authorities, cd.authority_history[end]));
        local average_delta_hub::Float64 = sum(diffs_hub)/length(pages_index);
        local average_delta_authority::Float64 = sum(diffs_authority)/length(pages_index);
        if ((average_delta_hub < 0.01) && (average_delta_authority < 0.01))
            return true;
        end
    end
    if (length(cd.hub_history) > 2)
        deleteat!(cd.hub_history, 1);
        deleteat!(cd.authority_history, 1);
    end
    push!(cd.hub_history, current_hubs);
    push!(cd.authority_history, current_authorities);
    return false;
end

"""
    get_inlinks(page::Page, pages_index::Dict)

Return an Array of addresses where each address is in both the page's inlinks
and index of pages 'pages_index'.
"""
function get_inlinks(page::Page, pages_index::Dict)
    if (length(page.inlinks) == 0)
        page.inlinks = determine_inlinks(page, pages_index);
    end
    return collect(address for (address, p) in pages_index if (address in page.inlinks));
end

"""
    get_outlinks(page::Page, pages_index::Dict, pages_content::Dict)

Return an Array of addresses where each address is in both the page's outlinks
and index of pages 'pages_index'.
"""
function get_outlinks(page::Page, pages_index::Dict, pages_content::Dict)
    if (length(page.outlinks) == 0)
        page.outlinks = find_outlinks(page, pages_content);
    end
    return collect(address for (address, p) in pages_index if (address in page.outlinks));
end

"""
    HITS(query::String, pages_index::Dict, pages_content::Dict)

Return the computed hubs and authorities with respect to the query as a Dict by using the
HITS algorithm (Fig. 22.1) to the given query 'query', index of pages 'pages_index',
and the content of the pages 'pages_content'.
"""
function HITS(query::String, pages_index::Dict, pages_content::Dict)
    local pages::Dict = expand_pages(relevant_pages(query, pages_index, pages_content), pages_index);
    # no page is relevant to the query, so there are no scores to compute
    isempty(pages) && return pages;
    for p in values(pages)
        p.authority = 1.0;
        p.hub = 1.0;
    end
    # a fresh detector for each query, measuring the convergence on the pages of the query
    local convergence::ConvergenceDetector = ConvergenceDetector();
    while (!detect_convergence(convergence, pages))
        local authority::Dict = Dict(collect(Pair(address, p.authority) for (address, p) in pages));
        local hub::Dict = Dict(collect(Pair(address, p.hub) for (address, p) in pages));
        for p in values(pages)
            p.authority = sum((hub[x] for x in get_inlinks(p, pages_index) if haskey(hub, x)), init=0.0);
            p.hub = sum((authority[x] for x in get_outlinks(p, pages_index, pages_content) if haskey(authority, x)), init=0.0);
        end
        normalize_pages(pages);
    end
    return pages;
end

