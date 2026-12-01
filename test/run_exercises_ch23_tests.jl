using Test;

using aima;

# Tests of the exercises of chapter 23 (Natural Language for Communication), 3rd edition.

# the words at the leaves of an edge of the chart, whose found constituents are (category, word)
# pairs or other edges
edge_yield(edge::AbstractVector) = vcat(String[], [(c isa Tuple) ? [c[2]] : edge_yield(c) for c in edge[4]]...);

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
end
