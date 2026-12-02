using Test;

using Random;

using aima;

# Tests of the exercises of chapter 23 (Natural Language for Communication), 3rd edition.

# the words at the leaves of an edge of the chart, whose found constituents are (category, word)
# pairs or other edges
edge_yield(edge::AbstractVector) = vcat(String[], [(c isa Tuple) ? [c[2]] : edge_yield(c) for c in edge[4]]...);

# whether the chart parser finds the phrase a constituent of the category
parses(g::Grammar, phrase::String, category::String) = !isempty(parse_sentence(Chart(g), map(String, split(phrase)), category));

# all the strings of a and b of the given lengths
ab_strings(lengths) = [collect(map(string, collect(s))) for n in lengths for s in (join(t) for t in Iterators.product(fill("ab", n)...))];

# 23-Natural-Language-For-Communication/ex_6
@testset "ch23_ex6" begin
    local anbn = Grammar("anbn", Rules(["S"=>"A B | A S B"]), Lexicon(["A"=>"a", "B"=>"b"]));
    local palindromes = Grammar("palindromes", Rules(["S"=>"A A | B B | A S A | B S B"]), Lexicon(["A"=>"a", "B"=>"b"]));
    for words in ab_strings(1:6)
        local n = length(words);
        local in_anbn = iseven(n) && all(words[1:(n ÷ 2)] .== "a") && all(words[(n ÷ 2 + 1):end] .== "b");
        @test !isempty(parse_sentence(Chart(anbn), words)) == in_anbn;
        @test !isempty(parse_sentence(Chart(palindromes), words)) == (iseven(n) && words == reverse(words));
    end
    # as in the community answer: the noncontracting grammar for ww, with shadows A, B, end markers AE,
    # BE and hatted letters ah, bh, generates exactly the 30 strings ww up to length 8
    local rules = [(["S"], ["a", "A", "S"]), (["S"], ["b", "B", "S"]), (["S"], ["a", "AE"]), (["S"], ["b", "BE"]),
                    (["AE"], ["ah"]), (["BE"], ["bh"]), (["ah"], ["a"]), (["bh"], ["b"])];
    for X in ("A", "B"), y in ("a", "b")
        push!(rules, ([X, y], [y, X]), ([X, y * "h"], [lowercase(X) * "h", y]));
    end
    @test all(length(rhs) >= length(lhs) for (lhs, rhs) in rules);
    local seen, frontier, generated = Set([["S"]]), [["S"]], Set{String}();
    while (!isempty(frontier))
        local form = pop!(frontier);
        if (all(x in ("a", "b") for x in form))
            push!(generated, join(form));
            continue;
        end
        for (lhs, rhs) in rules, i in 1:(length(form) - length(lhs) + 1)
            if (form[i:(i + length(lhs) - 1)] == lhs)
                local new = vcat(form[1:(i - 1)], rhs, form[(i + length(lhs)):end]);
                if (length(new) <= 8 && !(new in seen))
                    push!(seen, new);
                    push!(frontier, new);
                end
            end
        end
    end
    @test generated == Set(join(w) * join(w) for w in ab_strings(1:4)) && length(generated) == 30;
end

# 23-Natural-Language-For-Communication/ex_7
@testset "ch23_ex7" begin
    local lexicon = Lexicon(["Pronoun"=>"someone", "Verb"=>"walked", "Adv"=>"slowly", "Prep"=>"to",
                            "Article"=>"the", "Noun"=>"supermarket"]);
    local grammars = [Grammar("A", Rules(["S"=>"NP VP", "NP"=>"Pronoun | Article Noun | Noun",
                                        "VP"=>"VP PP | VP Adv Adv | Verb", "PP"=>"Prep NP"]), lexicon),
                    Grammar("B", Rules(["S"=>"NP VP", "NP"=>"Pronoun | Noun | Article NP", "VP"=>"Verb Vmod",
                                        "Vmod"=>"Adv Vmod | Adv", "Adv"=>"PP", "PP"=>"Prep NP"]), lexicon),
                    Grammar("C", Rules(["S"=>"NP VP", "NP"=>"Pronoun | Article NP | Noun", "VP"=>"Verb Adv",
                                        "Adv"=>"Adv Adv | PP", "PP"=>"Prep NP"]), lexicon)];
    local words = ["someone", "walked", "slowly", "to", "the", "supermarket"];
    local generates = Bool[];
    for g in grammars
        local parses = parse_sentence(Chart(g), words);
        # the bottom-up search agrees with the chart parser on whether the grammar generates the sentence
        @test !isempty(parses) == (astar_search_parsing(words, g) == "S");
        @test all(edge_yield(p) == words for p in parses);
        push!(generates, !isempty(parses));
    end
    @test generates == [false, true, true];
    # as in the community answer: one parse tree in B and in C, and the six example sentences of each
    # grammar (three English, three not) with the extended lexicon
    @test [length(parse_sentence(Chart(g), words)) for g in grammars] == [0, 1, 1];
    local extended = Lexicon(["Pronoun"=>"someone | she", "Verb"=>"walked | slept | ran",
                                "Adv"=>"slowly | soundly | very | quickly | quietly", "Prep"=>"to | in | after", "Article"=>"the | a",
                                "Noun"=>"supermarket | dog | dogs | park | station | cat | dinner | garden"]);
    local examples = [["the dog slept in the park", "she ran very quickly to the station",
                        "the cat slept very soundly after dinner", "dog slept in park after the dinner",
                        "she slept soundly very in the park", "a dogs slept in the garden"],
                        ["the dog ran quickly after the cat", "she slept soundly in the garden",
                        "a cat walked in the park after dinner", "the the dog slept in the park",
                        "dog ran quickly to the station", "she slept quickly soundly slowly in the park"],
                        ["a cat slept quietly in the garden", "someone walked to the station after dinner",
                        "she ran to the park very quickly", "a the dog slept in the park",
                        "she ran to the station quickly quickly", "a dogs ran quickly to the station"]];
    for (g, sentences) in zip(grammars, examples)
        local h = Grammar(g.name, g.rules, extended);
        @test all(length(split(x)) >= 6 && parses(h, x, "S") for x in sentences);
    end
    @test !parses(Grammar("B", grammars[2].rules, extended), "she slept", "S");
end

# the number of derivation trees of the words i:j from the category X, by brute force
function count_trees(g::Grammar, words::AbstractVector, X::String, i::Int64, j::Int64)
    local n = (i == j && words[i] in get(g.lexicon, X, String[])) ? 1 : 0;
    for rhs in get(g.rules, X, [])
        if (length(rhs) == 1)
            n += count_trees(g, words, rhs[1], i, j);
        elseif (length(rhs) == 2)
            n += sum((count_trees(g, words, rhs[1], i, k) * count_trees(g, words, rhs[2], k + 1, j) for k in i:(j - 1)), init=0);
        elseif (length(rhs) == 3)
            n += sum((count_trees(g, words, rhs[1], i, k) * count_trees(g, words, rhs[2], k + 1, l) * count_trees(g, words, rhs[3], l + 1, j)
                    for k in i:(j - 2) for l in (k + 1):(j - 1)), init=0);
        end
    end
    return n;
end

# 23-Natural-Language-For-Communication/ex_11
@testset "ch23_ex11" begin
    local g = Grammar("toy", Rules(["S"=>"NP VP", "NP"=>"Noun | NP Conj NP | NP PP", "VP"=>"Verb | VP Conj VP | VP PP",
                                    "PP"=>"Prep NP"]),
                    Lexicon(["Noun"=>"Sally | pools | streams | swims", "Prep"=>"in", "Verb"=>"pools | streams | swims",
                            "Conj"=>"and"]));
    local words = ["Sally", "swims", "in", "streams", "and", "pools"];
    local parses = parse_sentence(Chart(g), words);
    @test all(edge_yield(p) == words for p in parses);
    @test length(parses) == count_trees(g, words, "S", 1, 6) > 1;
    # as in the community answer: two trees, and 22 entries of CYK on the CNF of the grammar, by the
    # start (from 1) and the length of their span
    @test length(parses) == 2;
    local cnf = to_cnf_grammar(g);
    local as_pcfg = ProbabilityGrammar("toy CNF", Dict(lhs=>[(rhs, 1.0) for rhs in alternatives] for (lhs, alternatives) in cnf.rules),
                                        Dict(category=>[(w, 1.0) for w in ws] for (category, ws) in cnf.lexicon));
    local entries = Dict((start, len)=>Set{String}() for start in 1:6 for len in 1:(7 - start));
    for ((X, start, len), q) in cyk_parse(words, as_pcfg)
        (q > 0) && push!(entries[(start, len)], X);
    end
    @test sum(length, values(entries)) == 22;
    @test entries[(1, 1)] == Set(["NP"]) && entries[(3, 1)] == Set(["Prep"]);
    @test entries[(2, 1)] == entries[(4, 1)] == entries[(6, 1)] == Set(["NP", "VP"]);
    @test entries[(1, 2)] == entries[(1, 4)] == entries[(1, 6)] == Set(["S"]);
    @test entries[(3, 2)] == entries[(3, 4)] == Set(["PP"]);
    @test entries[(2, 3)] == entries[(4, 3)] == entries[(2, 5)] == Set(["NP", "VP"]);
    @test length(entries[(5, 2)]) == 2;
    @test all(isempty(entries[k]) for k in [(1, 3), (1, 5), (2, 2), (2, 4), (3, 3), (4, 2)]);
end

# 23-Natural-Language-For-Communication/ex_13
@testset "ch23_ex13" begin
    # the PCFG in Chomsky normal form, where NP -> Noun [0.6] | Pronoun [0.4] is folded into the lexicon
    local p_np = Dict("can"=>0.6 * 0.1, "fish"=>0.6 * 0.3, "I"=>0.4 * 0.4);
    local grammar = ProbabilityGrammar("I can fish",
                                    ProbabilityRules(["S"=>"NP VP [1.0]", "VP"=>"Verb NP [0.8] | Modal Verb [0.2]"]),
                                    ProbabilityLexicon(["NP"=>join(["$w [$(p_np[w])]" for w in ("can", "fish", "I")], " | "),
                                                        "Verb"=>"can [0.01] | fish [0.1]", "Modal"=>"can [0.3]"]));
    # [S [NP I] [VP [Verb can] [NP fish]]] and [S [NP I] [VP [Modal can] [Verb fish]]]
    local p_verb_np = 1.0 * p_np["I"] * 0.8 * 0.01 * p_np["fish"];
    local p_modal_verb = 1.0 * p_np["I"] * 0.2 * 0.3 * 0.1;
    local P = cyk_parse(["I", "can", "fish"], grammar);
    @test P[("S", 1, 3)] ≈ max(p_verb_np, p_modal_verb);
    @test P[("VP", 2, 2)] ≈ max(0.8 * 0.01 * p_np["fish"], 0.2 * 0.3 * 0.1);
    @test p_modal_verb / (p_verb_np + p_modal_verb) > 0.5;
    # as in the community answer: the two priors, their sum, and the posteriors
    local without_modal = ProbabilityGrammar("I can fish", ProbabilityRules(["S"=>"NP VP [1.0]", "VP"=>"Verb NP [0.8]"]), grammar.lexicon);
    local verb_tree = cyk_parse(["I", "can", "fish"], without_modal)[("S", 1, 3)];
    @test P[("S", 1, 3)] ≈ 0.00096 && verb_tree ≈ 0.0002304 && P[("S", 1, 3)] + verb_tree ≈ 0.0011904;
    @test round(P[("S", 1, 3)] / (P[("S", 1, 3)] + verb_tree), digits=3) == 0.806;
    @test round(verb_tree / (P[("S", 1, 3)] + verb_tree), digits=3) == 0.194;
end

# 23-Natural-Language-For-Communication/ex_20
@testset "ch23_ex20" begin
    local words = extract_words(String(read("./aima-data/EN-text/flatland.txt")));
    local cut = floor(Int64, 0.8 * length(words));
    local unigrams = UnigramWordModel(words[1:cut]);
    local bigrams = NgramWordModel(2, words[1:cut]);
    local V = length(unigrams.dict) + 1;
    # the bigram probabilities with add-one smoothing
    local p(w1, w2) = (get(bigrams.dict, (w1, w2), 0) + 1) / (get(unigrams.dict, w1, 0) + V);
    local score(phrase) = prod(p(phrase[i], phrase[i + 1]) for i in 1:(length(phrase) - 1));
    local orders = [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]];
    local phrases = [words[i:(i + 2)] for i in (cut + 1):3:(cut + 600) if length(unique(words[i:(i + 2)])) == 3];
    local recovered = count(phrase -> argmax(o -> score(phrase[o]), orders) == [1, 2, 3], phrases);
    println("phrases of 3 words in the original order: ", recovered, " of ", length(phrases));
    # much better than a random order, right once in 6
    @test recovered / length(phrases) > 2 / 6;
    # as in the community answer, with the first 100000 words of Pride and Prejudice: the best order of
    # an 8-word sentence (the first of the permutations, in Python's order, with the largest score)
    local train = extract_words(String(read("./aima-data/EN-text/pride.txt")))[1:100000];
    local pairs, singles = Dict{Tuple{String, String}, Int64}(), Dict{String, Int64}();
    for i in 1:length(train)
        singles[train[i]] = get(singles, train[i], 0) + 1;
        (i < length(train)) && (pairs[(train[i], train[i + 1])] = get(pairs, (train[i], train[i + 1]), 0) + 1);
    end
    local W = length(singles) + 1;
    local logp(q) = sum(log((get(pairs, (q[i], q[i + 1]), 0) + 1) / (get(singles, q[i], 0) + W)) for i in 1:(length(q) - 1));
    local sentence = split("i have never seen a better programming language");
    local best, best_score = nothing, -Inf;
    local visit;
    visit = function(prefix, rest)
        if (isempty(rest))
            local v = logp(prefix);
            (v > best_score) && ((best, best_score) = (prefix, v));
            return;
        end
        for k in 1:length(rest)
            visit(vcat(prefix, [rest[k]]), vcat(rest[1:(k - 1)], rest[(k + 1):end]));
        end
    end
    visit(String[], sentence);
    @test join(best, " ") == "programming language never seen i have a better";
end

# the probability that 'start' generates the words, for a PCFG given as a Dict lhs => [(rhs, p)]
# whose symbols without rules are words, and whose right-hand sides may be empty; the spans are
# 0-based fence posts, so that the span (i, j) covers the words i + 1 to j
function inside_probability(rules::Dict, start::String, sentence::AbstractVector)
    local nullable = Set{String}();
    while (true)
        local new = Set(lhs for (lhs, alts) in rules for (rhs, _) in alts if all(s in nullable for s in rhs));
        issubset(new, nullable) && break;
        union!(nullable, new);
    end
    local inside_memo = Dict{Tuple{String, Int64, Int64}, Float64}();
    local sequence_memo = Dict{Tuple{Vector{String}, Int64, Int64}, Float64}();
    local inside, sequence;
    inside = function(symbol, i, j)
        haskey(inside_memo, (symbol, i, j)) && return inside_memo[(symbol, i, j)];
        local p = !haskey(rules, symbol) ? ((j == i + 1 && sentence[i + 1] == symbol) ? 1.0 : 0.0) :
                                            sum((q * sequence(rhs, i, j) for (rhs, q) in rules[symbol]), init=0.0);
        inside_memo[(symbol, i, j)] = p;
        return p;
    end
    sequence = function(rhs, i, j)
        isempty(rhs) && return (i == j) ? 1.0 : 0.0;
        haskey(sequence_memo, (rhs, i, j)) && return sequence_memo[(rhs, i, j)];
        local total = 0.0;
        for k in i:j
            (k == i && !(rhs[1] in nullable)) && continue;
            (k == j && !all(s in nullable for s in rhs[2:end])) && continue;
            local first = inside(rhs[1], i, k);
            if (first != 0)
                total = total + first * sequence(rhs[2:end], k, j);
            end
        end
        sequence_memo[(rhs, i, j)] = total;
        return total;
    end
    return inside(start, 0, length(sentence));
end

# the rules of the lines "p: LHS -> a b c" as a Dict lhs => [(rhs, p)]
function pcfg(text::String)
    local rules = Dict{String, Vector{Tuple{Vector{String}, Float64}}}();
    for line in split(strip(text), "\n")
        local p, rule = split(line, ":");
        local lhs, rhs = split(rule, "->");
        push!(get!(rules, String(strip(lhs)), Tuple{Vector{String}, Float64}[]), (map(String, split(rhs)), parse(Float64, p)));
    end
    return rules;
end

# the same grammar for the chart parser: a word in a rule becomes a category of its own
function chart_grammar(rules::Dict)
    local lexicon, syntax = Dict{String, Vector{String}}(), Dict{String, Vector{Vector{String}}}();
    for (lhs, alts) in rules, (rhs, _) in alts
        if (length(rhs) == 1 && !haskey(rules, rhs[1]))
            push!(get!(lexicon, lhs, String[]), rhs[1]);
        else
            local new = String[];
            for s in rhs
                if (!haskey(rules, s))
                    lexicon["W_" * s] = [s];
                    s = "W_" * s;
                end
                push!(new, s);
            end
            push!(get!(syntax, lhs, Vector{String}[]), new);
        end
    end
    return Grammar("test", syntax, lexicon);
end

# 23-Natural-Language-For-Communication/ex_2
@testset "ch23_ex2" begin
    local prior = Dict('A'=>0.6, 'B'=>0.4);
    local A = Dict('A'=>Dict('A'=>0.7, 'B'=>0.3), 'B'=>Dict('A'=>0.2, 'B'=>0.8));
    local O = Dict('A'=>Dict("x"=>0.9, "y"=>0.1), 'B'=>Dict("x"=>0.3, "y"=>0.7));
    # S -> N_s with the prior; N_s -> w N_t emits w and moves to t; N_s -> w emits the last word
    local rules = Dict{String, Vector{Tuple{Vector{String}, Float64}}}("S"=>[(["N_$s"], prior[s]) for s in "AB"]);
    for s in "AB"
        rules["N_$s"] = vcat([([w, "N_$t"], O[s][w] * A[s][t]) for w in ("x", "y") for t in "AB"],
                            [([w], O[s][w]) for w in ("x", "y")]);
    end
    for n in 1:4, sentence in Iterators.product(fill(("x", "y"), n)...)
        local f = [prior['A'] * O['A'][sentence[1]], prior['B'] * O['B'][sentence[1]]];
        for w in sentence[2:end]
            f = [sum(f[i] * A[s][t] for (i, s) in enumerate("AB")) * O[t][w] for t in "AB"];
        end
        @test inside_probability(rules, "S", collect(sentence)) ≈ sum(f);
    end
end

# the probability that 'start' generates a string of exactly n words, for a PCFG with no empty rules
function length_probability(rules::Dict, start::String, n::Int64)
    local memo = Dict{Tuple{Vector{String}, Int64}, Float64}();
    local len, sequence;
    len = (symbol, m) -> !haskey(rules, symbol) ? ((m == 1) ? 1.0 : 0.0) : sum(q * sequence(rhs, m) for (rhs, q) in rules[symbol]);
    sequence = function(rhs, m)
        haskey(memo, (rhs, m)) && return memo[(rhs, m)];
        local v = (length(rhs) == 1) ? len(rhs[1], m) :
                    sum((len(rhs[1], k) * sequence(rhs[2:end], m - k) for k in 1:(m - length(rhs) + 1)), init=0.0);
        return memo[(rhs, m)] = v;
    end
    return len(start, n);
end

const VP_PCFG = """
0.1: VP -> Verb
0.2: VP -> Copula Adjective
0.5: VP -> Verb the Noun
0.2: VP -> VP Adverb
0.5: Verb -> is
0.5: Verb -> shoots
0.8: Copula -> is
0.2: Copula -> seems
0.5: Adjective -> unwell
0.5: Adjective -> well
0.5: Adverb -> well
0.5: Adverb -> badly
0.6: Noun -> duck
0.4: Noun -> well
""";

# 23-Natural-Language-For-Communication/ex_3
@testset "ch23_ex3" begin
    local rules = pcfg(VP_PCFG);
    local g = chart_grammar(rules);
    for phrase in ["shoots the duck well well well", "seems the well well", "shoots the unwell well badly",
                    "is well", "is well well", "seems unwell badly"]
        @test (inside_probability(rules, "VP", split(phrase)) > 0) == parses(g, phrase, "VP");
    end
    @test inside_probability(rules, "VP", split("shoots the duck well well well")) > 0;
    @test inside_probability(rules, "VP", split("seems the well well")) == 0;
    @test inside_probability(rules, "VP", split("shoots the unwell well badly")) == 0;
    # "is well" is a Copula Adjective, or a Verb Adverb
    local is_well = 0.2 * 0.8 * 0.5 + 0.2 * (0.1 * 0.5) * 0.5;
    @test inside_probability(rules, "VP", split("is well well")) ≈ 0.2 * is_well * 0.5;
    # as in the community answer
    @test inside_probability(rules, "VP", split("shoots the duck well well well")) ≈ 1.5e-4;
    @test inside_probability(rules, "VP", split("is well well")) ≈ 0.0085;
    @test length(parse_sentence(Chart(g), map(String, split("is well well")), "VP")) == 2;
    # the probability of a VP of exactly n words, by dynamic programming on the lengths
    local vocabulary = sort(unique([x for alts in values(rules) for (rhs, _) in alts for x in rhs if !haskey(rules, x)]));
    for n in 1:3
        local brute = sum(inside_probability(rules, "VP", collect(t)) for t in Iterators.product(fill(vocabulary, n)...));
        @test length_probability(rules, "VP", n) ≈ brute;
    end
    @test [round(length_probability(rules, "VP", n), digits=6) for n in 1:3] == [0.1, 0.22, 0.544];
    @test length_probability(rules, "VP", 10) ≈ 0.544 * 0.2^7;
end

const NP_PCFG = """
0.6: NP -> Det AdjString Noun
0.4: NP -> Det NounNounCompound
0.5: AdjString -> Adj AdjString
0.5: AdjString ->
1.0: NounNounCompound -> Noun Noun
0.8: Det -> the
0.2: Det -> a
0.5: Adj -> small
0.5: Adj -> green
0.6: Noun -> village
0.4: Noun -> green
""";

# 23-Natural-Language-For-Communication/ex_4
@testset "ch23_ex4" begin
    local rules = pcfg(NP_PCFG);
    local g = chart_grammar(rules);
    for (phrase, possible) in [("a small green village", true), ("a green green green", true),
                                ("a small village green", false), ("the green green", true)]
        @test (inside_probability(rules, "NP", split(phrase)) > 0) == possible;
        @test parses(g, phrase, "NP") == possible;
    end
    local adjective_noun = 0.6 * 0.8 * (0.5 * 0.5 * 0.5) * 0.4;
    local compound = 0.4 * 0.8 * 1.0 * 0.4 * 0.4;
    @test inside_probability(rules, "NP", split("the green green")) ≈ adjective_noun + compound;
    # AdjString can repeat, so arbitrarily long noun phrases have a nonzero probability
    @test inside_probability(rules, "NP", vcat(["the"], fill("small", 8), ["village"])) > 0;
    # as in the community answer
    @test inside_probability(rules, "NP", split("a small green village")) ≈ 0.00225;
    @test inside_probability(rules, "NP", split("a green green green")) ≈ 0.0015;
    @test adjective_noun ≈ 0.024 && compound ≈ 0.0512;
    @test inside_probability(rules, "NP", split("the green green")) ≈ 0.0752;
    @test length(parse_sentence(Chart(g), ["the", "green", "green"], "NP")) == 2;
end

# 23-Natural-Language-For-Communication/ex_12
@testset "ch23_ex12" begin
    local g = Grammar("agreement",
                    Rules(["S"=>"NPplain VPplain | NP3 VP3", "NPplain"=>"PronounPlain",
                            "NP3"=>"PronounThird | Article Noun", "VPplain"=>"VerbPlain NP | VerbPlain",
                            "VP3"=>"VerbThird NP | VerbThird", "NP"=>"PronounObject | Article Noun"]),
                    Lexicon(["PronounPlain"=>"I | you | we | they", "PronounThird"=>"he | she | it",
                            "PronounObject"=>"me | you | him | her | it | us | them",
                            "Article"=>"the | a", "Noun"=>"wumpus | pit", "VerbPlain"=>"smell | shoot",
                            "VerbThird"=>"smells | shoots"]));
    @test parses(g, "I smell the wumpus", "S") && parses(g, "it smells the pit", "S");
    @test !parses(g, "I smells the wumpus", "S") && !parses(g, "it smell the pit", "S");
    # as in the community answer
    @test parses(g, "they shoot it", "S") && parses(g, "he smells me", "S");
    @test !parses(g, "they shoots it", "S") && !parses(g, "he smell me", "S");
end

# the language a^n b^n c^n with the augmented grammar S(n) -> A(n) B(n) C(n), X(1) -> x,
# X(SUCCESSOR(n)) -> x X(n): X(n) covers exactly n copies of x
function anbncn(s::String)
    run(x, t, n) = (length(t) >= n) && (t[1:n] == x^n);
    return any(3 * n == length(s) && run("a", s, n) && run("b", s[(n + 1):end], n) && run("c", s[(2 * n + 1):end], n)
                for n in 1:length(s));
end

# 23-Natural-Language-For-Communication/ex_14
@testset "ch23_ex14" begin
    for n in 1:5
        @test anbncn("a"^n * "b"^n * "c"^n);
        @test !anbncn("a"^n * "b"^(n + 1) * "c"^(n - 1));
        @test !anbncn("a"^n * "c"^n * "b"^n);
    end
    @test anbncn("aabbcc") && !anbncn("aabbbc");    # as in the community answer
    # every other string of the same length is rejected
    for n in 1:3
        @test all(anbncn(join(t)) == (join(t) == "a"^n * "b"^n * "c"^n) for t in Iterators.product(fill("abc", 3 * n)...));
    end
end

# 23-Natural-Language-For-Communication/ex_15
@testset "ch23_ex15" begin
    local g = Grammar("E1 agreement",
                    Rules(["NP"=>"NounPlural | ArticleAny NounPlural | ArticleSg NounSg | AnSg NounSgVowel",
                            "S"=>"NP Verb"]),
                    Lexicon(["NounSg"=>"wumpus | pit", "NounSgVowel"=>"agent", "NounPlural"=>"agents | wumpuses | pits",
                            "ArticleAny"=>"the", "ArticleSg"=>"a | the", "AnSg"=>"an", "Verb"=>"stinks"]));
    for (phrase, ok) in [("agents", true), ("an agent", true), ("agent", false), ("an agents", false),
                        ("a pit", true), ("the agents", true)]
        @test parses(g, phrase, "NP") == ok;
    end
    # as in the community answer, with "the" before a singular noun beginning with a vowel
    local h = Grammar("E1 agreement", Rules(["NP"=>"NounPlural | ArticleAny NounPlural | ArticleSg NounSg | AnSg NounSgVowel | ArticleAny NounSgVowel",
                                            "S"=>"NP Verb"]), g.lexicon);
    for (phrase, ok) in [("the agent", true), ("a agent", false), ("an pit", false), ("a agents", false)]
        @test parses(h, phrase, "NP") == ok;
    end
end

# a random sentence of the grammar from the symbol, or nothing if it gets deeper than 'depth';
# the random choices are uniform choices from rand(rng), which are the same on every Julia version
function generate_bounded(g::Grammar, symbol::String, depth::Int64, rng::AbstractRNG)
    local pick = (v -> v[min(floor(Int64, rand(rng) * length(v)) + 1, length(v))]);
    if (haskey(g.lexicon, symbol) && (!haskey(g.rules, symbol) || rand(rng) < 0.5))
        return [String(pick(g.lexicon[symbol]))];
    end
    if (depth == 0)
        return nothing;
    end
    local out = String[];
    for s in pick(g.rules[symbol])
        local part = generate_bounded(g, s, depth - 1, rng);
        if (part === nothing)
            return nothing;
        end
        append!(out, part);
    end
    return out;
end

# 23-Natural-Language-For-Communication/ex_10
@testset "ch23_ex10" begin
    local e0 = aima.nlp.epsilon_0;
    local cnf = to_cnf_grammar(e0);
    @test all(length(rhs) == 2 && all(haskey(cnf.rules, s) || haskey(cnf.lexicon, s) for s in rhs)
                for alternatives in values(cnf.rules) for rhs in alternatives);
    @test !any("S" in rhs for alternatives in values(cnf.rules) for rhs in alternatives);
    # cyk_parse needs probabilities: 1 for every rule turns it into a recogniser
    local as_pcfg = ProbabilityGrammar("ε_0 CNF", Dict(lhs=>[(rhs, 1.0) for rhs in alternatives] for (lhs, alternatives) in cnf.rules),
                                        Dict(category=>[(w, 1.0) for w in words] for (category, words) in cnf.lexicon));
    # words with the same categories are interchangeable: one of each kind, all strings up to 4
    local kinds = Dict{Set{String}, String}();
    for word in sort(collect(keys(e0.categories)))
        get!(kinds, Set(e0.categories[word]), String(word));
    end
    local original, converted, sentences = Chart(e0), Chart(cnf), 0;
    local agree, recognised = true, true;
    for n in 1:4
        for t in Iterators.product(fill(sort(collect(values(kinds))), n)...)
            local s = collect(String, t);
            local accepted = !isempty(parse_sentence(original, s));
            agree = agree && (!isempty(parse_sentence(converted, s)) == accepted);
            recognised = recognised && ((get(cyk_parse(s, as_pcfg), ("S", 1, n), 0.0) > 0) == accepted);
            sentences = sentences + accepted;
        end
    end
    @test agree && recognised;
    @test sentences > 100;
    # as in the community answer: 15 binary rules, 17 words for NP and 12 for VP
    @test sum(length, values(cnf.rules)) == 15;
    @test sort(cnf.rules["S"]) == sort(cnf.rules["S'"]) == [["NP", "VP"], ["S'", "Conjunction_S'"]];
    @test cnf.rules["Conjunction_S'"] == [["Conjunction", "S'"]];
    @test sort(cnf.rules["NP"]) == [["Article", "Noun"], ["Digit", "Digit"], ["NP", "PP"], ["NP", "RelClause"]];
    @test length(cnf.lexicon["NP"]) == 17 && length(cnf.lexicon["VP"]) == 12;
    @test isempty(intersect(Set(["Pronoun", "Name", "Verb"]), Set(keys(cnf.lexicon))));
    local rng = MersenneTwister(10);
    local longer = [s for s in (generate_bounded(e0, "S", 6, rng) for _ in 1:500) if (s !== nothing && 5 <= length(s) <= 8)];
    @test length(longer) >= 10;
    for s in longer[1:10]
        @test !isempty(parse_sentence(converted, s)) && get(cyk_parse(s, as_pcfg), ("S", 1, length(s)), 0.0) > 0;
    end
end

# 23-Natural-Language-For-Communication/ex_21
@testset "ch23_ex21" begin
    # the phone HMM for [m]; the HMM starts from X_0, so a silent Start state enters Onset
    local states = ["Start", "Onset", "Mid", "End", "Final"];
    local transition = [[0, 1, 0, 0, 0], [0, 0.3, 0.7, 0, 0], [0, 0, 0.9, 0.1, 0], [0, 0, 0, 0.4, 0.6], [0, 0, 0, 0, 1]];
    local emission = Dict("Onset"=>Dict("C1"=>0.5, "C2"=>0.2, "C3"=>0.3), "Mid"=>Dict("C3"=>0.2, "C4"=>0.7, "C5"=>0.1),
                        "End"=>Dict("C4"=>0.1, "C6"=>0.5, "C7"=>0.4));
    local sensor = Dict(string("C", k)=>[get(get(emission, s, Dict()), string("C", k), 0.0) for s in states] for k in 1:7);
    local hmm = HiddenMarkovModel(transition, sensor, [1.0, 0, 0, 0, 0], states=states);
    local ev = ["C1", "C2", "C3", "C4", "C4", "C6", "C7"];
    local index = Dict(s=>i for (i, s) in enumerate(states));
    function joint(path)
        local p, previous = 1.0, "Start";
        for (state, e) in zip(path, ev)
            p = p * transition[index[previous]][index[state]] * sensor[e][index[state]];
            previous = state;
        end
        return p;
    end
    local path, probabilities = viterbi(hmm, ev);
    local best = maximum(joint(p) for p in Iterators.product(fill(states, length(ev))...));
    @test joint(path) == best > 0;
    @test path == ["Onset", "Onset", "Mid", "Mid", "Mid", "End", "End"];
    local expected = (0.5 * 0.2 * 0.2 * 0.7 * 0.7 * 0.5 * 0.4) * (0.3 * 0.7 * 0.9 * 0.9 * 0.1 * 0.4);
    @test isapprox(best, expected) && isapprox(expected, 1.33358e-5, rtol=1e-5);
    # viterbi gives the probability of the best path divided by P(C1) = 0.5
    @test isapprox(probabilities[end] * 0.5, expected);
    # as in the community answer: the Viterbi messages, the 5 possible paths, the second best, the total
    # probability, and the best path ending in Final
    @test [round(m * 0.5, digits=9) for m in probabilities] == [0.5, 0.03, 0.0042, 0.002646, 0.00166698, 0.000083349, 0.000013336];
    local paths = sort([joint(p) for p in Iterators.product(fill(states, length(ev))...) if joint(p) > 0], rev=true);
    @test length(paths) == 5 && round(paths[2], digits=8) == 6.67e-6 && round(sum(paths), digits=7) == 2.13e-5;
    @test round(best * 0.6, digits=8) == 8.00e-6;
end

# 23-Natural-Language-For-Communication/ex_19
@testset "ch23_ex19" begin
    # d_i = START(f_i) - END(f_{i-1}) - 1, for the French spans (start, end) of the phrases f_1, ..., f_n
    # in the order of the English phrases
    distortions(spans) = [first(sp) - ((i == 1) ? 0 : last(spans[i - 1])) - 1 for (i, sp) in enumerate(spans)];
    # figure 23.13: Il y a un (1-4), malodorant (6), wumpus (5), qui dort (7-8), à 2 2 (9-11)
    local figure = [(1, 4), (6, 6), (5, 5), (7, 8), (9, 11)];
    @test distortions(figure) == [0, 1, -2, 1, 0] && sum(distortions(figure)) == 0;
    # "the red car" -> "la voiture rouge": la (1), rouge (3), voiture (2)
    local red_car = [(1, 1), (3, 3), (2, 2)];
    @test distortions(red_car) == [0, 1, -2] && sum(distortions(red_car)) == -1;    # as in the community answer
    # in general the sum is END(f_n) - N
    local lengths = [1, 2, 1, 3];
    for perm in Iterators.filter(allunique, Iterators.product(fill(1:4, 4)...))
        local starts, pos = Dict{Int64, Int64}(), 1;
        for k in perm    # the French order
            starts[k], pos = pos, pos + lengths[k];
        end
        local spans = [(starts[k], starts[k] + lengths[k] - 1) for k in 1:4];
        @test sum(distortions(spans)) == last(spans[end]) - sum(lengths);    # as in the community answer
    end
end
