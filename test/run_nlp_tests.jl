using Test;

using aima;

using aima.utils;

#The following nlp tests are from the aima-python doctests

# Test the Grammar DataType methods
check = Dict([Pair("A", [["B", "C"], ["D", "E"]]),
            Pair("B", [["E"], ["a"], ["b", "c"]])]);

@test (Rules(["A"=>"B C | D E", "B"=>"E | a | b c"]) == check);

check = Dict([Pair("Article", ["the", "a", "an"]),
            Pair("Pronoun", ["i", "you", "he"])]);

@test (Lexicon(["Article"=>"the | a | an", "Pronoun"=>"i | you | he"]) == check);

rules = Rules(["A"=>"B C | D E", "B"=>"E | a | b c"]);
lexicon = Lexicon(["Article"=>"the | a | an", "Pronoun"=>"i | you | he"]);
grammar = Grammar("Simplegram", rules, lexicon);

@test (rewrites_for(grammar, "A") == [["B", "C"], ["D", "E"]]);

@test (is_category(grammar, "the", "Article") == true);

grammar = aima.nlp.epsilon_chomsky;

@test (all((function(rule::Tuple)
                return (length(rule) == 3);
            end), cnf_rules(grammar)));

lexicon = Lexicon(["Article"=>"the | a | an", "Pronoun"=>"i | you | he"]);
rules = Rules(["S"=>"Article | More | Pronoun", "More"=>"Article Pronoun | Pronoun Pronoun"]);
grammar = Grammar("Simplegram", rules, lexicon);
sentence = generate_random_sentence(grammar, "S");

@test (all((function(token::String)
                return any((function(terminals::AbstractVector)
                                return (token in terminals);
                            end), values(grammar.lexicon));
            end), map(String, split(sentence))));

# Test the ProbabilityGrammar DataType methods
check = Dict([Pair("A", [(["B", "C"], 0.3), (["D", "E"], 0.7)]),
            Pair("B", [(["E"], 0.1), (["a"], 0.2), (["b", "c"], 0.7)])]);

@test (ProbabilityRules(["A"=>"B C [0.3] | D E [0.7]", "B"=>"E [0.1] | a [0.2] | b c [0.7]"]) == check);

check = Dict([Pair("Article", [("the", 0.5), ("a", 0.25), ("an", 0.25)]),
            Pair("Pronoun", [("i", 0.4), ("you", 0.3), ("he", 0.3)])]);

@test (ProbabilityLexicon(["Article"=>"the [0.5] | a [0.25] | an [0.25]", "Pronoun"=>"i [0.4] | you [0.3] | he [0.3]"]) == check);

rules = ProbabilityRules(["A"=>"B C [0.3] | D E [0.7]", "B"=>"E [0.1] | a [0.2] | b c [0.7]"]);
lexicon = ProbabilityLexicon(["Article"=>"the [0.5] | a [0.25] | an [0.25]", "Pronoun"=>"i [0.4] | you [0.3] | he [0.3]"]);
grammar = ProbabilityGrammar("Simplegram", rules, lexicon);

@test (rewrites_for(grammar, "A") == [(["B", "C"], 0.3), (["D", "E"], 0.7)]);

@test (is_category(grammar, "the", "Article") == true);

grammar = aima.nlp.epsilon_probability_chomsky;

@test (all((function(rule::Tuple)
                return (length(rule) == 4);
            end), cnf_rules(grammar)));

lexicon = ProbabilityLexicon(["Verb"=>"am [0.5] | are [0.25] | is [0.25]",
                            "Pronoun"=>"i [0.4] | you [0.3] | he [0.3]"]);
rules = ProbabilityRules(["S"=>"Verb [0.5] | More [0.3] | Pronoun [0.1] | nobody is here [0.1]",
                        "More"=>"Pronoun Verb [0.7] | Pronoun Pronoun [0.3]"]);
grammar = ProbabilityGrammar("Simplegram", rules, lexicon);
sentence = generate_random_sentence(grammar, "S");

@test (length(sentence) == 2);

# Test the Chart DataType
chart = Chart(aima.nlp.epsilon_0);

@test (length(parse_sentence(chart, "the stench is in 2 2")) == 1);

# Test the CYK parsing
grammar = aima.nlp.epsilon_probability_chomsky;
words = ["the", "robot", "is", "good"];

@test (length(cyk_parse(words, grammar)) == 52);

# Test the HTML parsing functions
address = "https://en.wikipedia.org/wiki/Ethics";

page = load_page_html([address]);

page_html = page[address];

@test ((!occursin("<head>", page_html)) && (!occursin("</head>", page_html)));

test_html_1 = ("Keyword String 1: A man is a male human."
                *"Keyword String 2: Like most other male mammals, a man inherits an"
                *"X from his mom and a Y from his dad."
                *"Links:"
                *"href=\"https://google.com.au\""
                *"<href=\"/wiki/TestThing\"> href=\"/wiki/TestBoy\""
                *"href=\"/wiki/TestLiving\" href=\"/wiki/TestMan\">");
test_html_2 = "a mom and a dad";
test_html_3 = "<!DOCTYPE html><html><head><title>Page Title</title></head><body><p>AIMA book</p></body></html>";
no_head_test_html_3 = replace(test_html_3, @r_str("<head>(.*)</head>", "s")=>"");

@test ((!occursin("<head>", no_head_test_html_3)) && (!occursin("</head>", no_head_test_html_3)));

@test ((occursin("AIMA book", test_html_3)) && (occursin("AIMA book", no_head_test_html_3)));

page_A = Page("A", inlinks=["B", "C", "E"], outlinks=["D"], hub=1, authority=6);
page_B = Page("B", inlinks=["E"], outlinks=["A", "C", "D"], hub=2, authority=5);
page_C = Page("C", inlinks=["B", "E"], outlinks=["A", "D"], hub=3, authority=4);
page_D = Page("D", inlinks=["A", "B", "C", "E"], outlinks=[], hub=4, authority=3);
page_E = Page("E", inlinks=[], outlinks=["A", "B", "C", "D", "F"], hub=5, authority=2);
page_F = Page("F", inlinks=["E"], outlinks=[], hub=6, authority=1);

page_dict = Dict([Pair(page_A.address, page_A),
                    Pair(page_B.address, page_B),
                    Pair(page_C.address, page_C),
                    Pair(page_D.address, page_D),
                    Pair(page_E.address, page_E),
                    Pair(page_F.address, page_F)]);

pages_index = page_dict;

pages_content = Dict([Pair(page_A.address, test_html_1),
                        Pair(page_B.address, test_html_2),
                        Pair(page_C.address, test_html_1),
                        Pair(page_D.address, test_html_2),
                        Pair(page_E.address, test_html_1),
                        Pair(page_F.address, test_html_2)]);

@test (Set(determine_inlinks(page_A, pages_index)) == Set(["B", "C", "E"]));

@test (Set(determine_inlinks(page_E, pages_index)) == Set([]));

@test (Set(determine_inlinks(page_F, pages_index)) == Set(["E"]));

test_page_A = page_dict[page_A.address];
test_outlinks = find_outlinks(test_page_A, pages_content, only_wikipedia_urls);

@test ("https://en.wikipedia.org/wiki/TestThing" in test_outlinks);

@test (!("https://google.com.au" in test_outlinks));

pages = Dict(collect((k, page_dict[k]) for k in ("F",)));
pages_two = Dict(collect((k, page_dict[k]) for k in ("A", "E")));
expanded_pages = expand_pages(pages, pages_index);

@test (all(x in keys(expanded_pages) for x in ("F", "E")));

@test (all(!(x in keys(expanded_pages)) for x in ("A", "B", "C", "D")));

expanded_pages = expand_pages(pages_two, pages_index);

@test (all(x in keys(expanded_pages) for x in ("A", "B", "C", "D", "E", "F")));

pages = relevant_pages("his dad", pages_index, pages_content);

@test (all((x in keys(pages)) for x in ("A", "C", "E")));

@test (all((!(x in keys(pages))) for x in ("B", "D", "F")));

pages = relevant_pages("mom and dad", pages_index, pages_content);

@test (all((x in keys(pages)) for x in ("A", "B", "C", "D", "E", "F")));

pages = relevant_pages("philosophy", pages_index, pages_content);

@test (all((!(x in keys(pages))) for x in ("A", "B", "C", "D", "E", "F")));

normalize_pages(page_dict);
println("pages_index hubs: ", collect(page.hub for page in values(pages_index)));

expected_hubs = [(1 / sqrt(91)), (2 / sqrt(91)), (3 / sqrt(91)), (4 / sqrt(91)), (5 / sqrt(91)), (6 / sqrt(91))];
expected_authorities = collect(reverse(expected_hubs));

@test (length(expected_hubs) == length(expected_authorities) == length(pages_index));

sorted_pages = sort(collect(pages_index),
                    lt=(function(p1::Pair, p2::Pair)
                            if (p1.first < p2.first)
                                return true;
                            else
                                return false;
                            end
                        end));

@test (expected_hubs == collect(page.hub for (address, page) in sorted_pages));

@test (expected_authorities == collect(page.authority for (address, page) in sorted_pages));

convergence = ConvergenceDetector();
detect_convergence(convergence, pages_index);

@test (detect_convergence(convergence, pages_index));

new_pages_index = deepcopy(pages_index);

for (address, page) in new_pages_index
    page.hub = page.hub + 0.0003;
    page.authority = page.authority + 0.0004;
end

@test (detect_convergence(convergence, new_pages_index));

for (address, page) in new_pages_index
    page.hub = page.hub + 3000000;
    page.authority = page.authority + 3000000;
end

@test (!detect_convergence(convergence, new_pages_index));

@test (sort(get_inlinks(page_dict["A"], pages_index)) == page_dict["A"].inlinks);

@test (sort(get_outlinks(page_dict["A"], pages_index, pages_content)) == page_dict["A"].outlinks);

HITS("inherit", pages_index, pages_content);

authorities = [page_A.authority, page_B.authority, page_C.authority, page_D.authority, page_E.authority, page_F.authority];
hubs = [page_A.hub, page_B.hub, page_C.hub, page_D.hub, page_E.hub, page_F.hub];

@test (reduce(max, authorities) == page_D.authority);

@test (reduce(max, hubs) == page_E.hub);

# HITS iterates until convergence: D is a better authority than A, E a better hub than B
@test (page_D.authority > page_A.authority) && (page_E.hub > page_B.hub);

# convergence is measured on the pages of the query: many other indexed pages,
# whose scores never change, must not stop the iterations early
let scores() = [x for p in (page_A, page_B, page_C, page_D, page_E, page_F) for x in (p.authority, p.hub)],
    expected = scores(),
    others = Dict(string("X", i) => Page(string("X", i)) for i in 1:1000)
    HITS("inherit", merge(pages_index, others), merge(pages_content, Dict(a => "" for a in keys(others))));
    @test scores() ≈ expected;
end


# [Figure 23.8] the annotated Penn Treebank tree and its traces
@test join(tree_words(sentence_tree), " ") == "Her eyes were glazed as if she did n't hear or even see him .";

@test tree_traces(sentence_tree) == Dict("1"=>["him"], "2"=>["Her", "eyes"]);

@test sentence_tree.root == "S";

let t = parse_treebank("(S (NP I) (VP saw (NP it)))")
    @test tree_words(t) == ["I", "saw", "it"];
    @test isempty(tree_traces(t));
end

# The following tests are ported from the aima-python tests of nlp.py

@test subspan(3)[1:4] == [(1, 1, 2), (2, 2, 3), (1, 1, 3), (1, 2, 3)];

@test astar_search_parsing(["the", "wumpus", "is", "smelly"], aima.nlp.epsilon_0) == "S";
@test beam_search_parsing(["the", "wumpus", "is", "smelly"], aima.nlp.epsilon_0) == "S";
@test astar_search_parsing(["the", "is", "wupus", "smelly"], aima.nlp.epsilon_0) === false;
@test beam_search_parsing(["the", "is", "wupus", "smelly"], aima.nlp.epsilon_0) === false;

# edge cases

# CYK on no words fills nothing, on one word only the categories of the word
@test isempty(cyk_parse(String[], aima.nlp.epsilon_probability_chomsky));

let P = cyk_parse(["robot"], aima.nlp.epsilon_probability_chomsky)
    @test length(P) > 0 && all(l == 1 for (X, i, l) in keys(P));
end

# a word the lexicon does not know: no category spans the sentence
let P = cyk_parse(["the", "xyzzy"], aima.nlp.epsilon_probability_chomsky)
    @test all(p == 0 for ((X, i, l), p) in P if l == 2);
end

# the chart parser finds no parse of a sentence out of the grammar, or of no words
@test isempty(parse_sentence(Chart(aima.nlp.epsilon_0), "stench the is"));
@test isempty(parse_sentence(Chart(aima.nlp.epsilon_0), String[]));

# a tree of one word
let t = parse_treebank("(NN dog)")
    @test t.root == "NN" && tree_words(t) == ["dog"] && isempty(tree_traces(t));
end

# HITS on a query no page contains returns no pages
@test isempty(HITS("philosophy", pages_index, pages_content));

# to_cnf_grammar: the rules of each symbol become binary, the probabilities still sum to 1, and
# the sentences keep their probabilities
let cnf = to_cnf_grammar(aima.nlp.epsilon_probability)
    for (lhs, alternatives) in cnf.rules
        @test all(length(rhs) == 2 for (rhs, _) in alternatives);
        @test isapprox(sum(p for (_, p) in alternatives) + sum((p for (_, p) in get(cnf.lexicon, lhs, [])), init=0.0), 1.0);
    end
    @test !any("S" in rhs for alternatives in values(cnf.rules) for (rhs, _) in alternatives);
    # NP -> Pronoun [0.2], Pronoun -> you [0.4]: NP -> you [0.08]
    @test isapprox(Dict(cnf.lexicon["NP"])["you"], 0.08);
    # S -> NP VP [0.6], NP -> you [0.08], VP -> is [0.3 * 0.5]
    @test isapprox(cyk_parse(["you", "is"], cnf)[("S", 1, 2)], 0.6 * 0.08 * 0.15);
end

# a word inside a longer right-hand side gets a symbol of its own
let g = to_cnf_grammar(Grammar("G", Rules(["S"=>"NP likes NP"]), Lexicon(["NP"=>"John | Mary"])))
    @test g.lexicon["W_likes"] == ["likes"] && g.rules["S"] == [["NP", "W_likes_NP"]];
    @test g.rules["W_likes_NP"] == [["W_likes", "NP"]];
    @test !isempty(parse_sentence(Chart(g), "John likes Mary")) && isempty(parse_sentence(Chart(g), "John Mary"));
end

# a cycle of unit rules has no Chomsky Normal Form with the same probabilities
@test_throws ErrorException to_cnf_grammar(ProbabilityGrammar("loop", ProbabilityRules(["S"=>"A [1]", "A"=>"B [0.5] | x [0.5]", "B"=>"A [1]"]),
                                                            ProbabilityLexicon(["A"=>"x [1]"])));

# CYK: "the the" has no parse, so the start symbol spans it with probability 0
@test get(cyk_parse(["the", "the"], aima.nlp.epsilon_probability_chomsky), ("S", 1, 2), 0.0) == 0.0;

# a treebank text without a tree is an error
@test_throws ErrorException parse_treebank("");
@test_throws ErrorException parse_treebank("()");

# HITS on a single relevant page without links: its hub and authority scores are 0, not 0 / 0
let pages = HITS("philosophy", Dict("X"=>Page("X")), Dict("X"=>"<p>philosophy alone</p>"))
    @test [(p.hub, p.authority) for p in values(pages)] == [(0.0, 0.0)];
end

# the chart parser: a word out of the lexicon has no category, so no parse; a single word parses
# as its category
@test isempty(parse_sentence(Chart(aima.nlp.epsilon_0), "zorp"));
@test !is_category(aima.nlp.epsilon_0, "zorp", "Noun");
@test !isempty(parse_sentence(Chart(aima.nlp.epsilon_0), "I", "NP"));

# parsing as search: no words, and a single word that is not a sentence, have no parse
for search in (astar_search_parsing, beam_search_parsing)
    @test search(String[], aima.nlp.epsilon_0) == false && search(["stench"], aima.nlp.epsilon_0) == false;
end

# Grammar: an unknown symbol has no rewrites, and a grammar without rules leaves the start symbol
@test isempty(rewrites_for(aima.nlp.epsilon_0, "Zorp")) && isempty(rewrites_for(aima.nlp.epsilon_probability_chomsky, "Zorp"));
@test generate_random_sentence(Grammar("E", Rules(Pair{String, String}[]), Lexicon(Pair{String, String}[]))) == "S";

# a probabilistic grammar with a word of probability 0: it is never generated, and every
# sentence made of it has probability 0
let g = ProbabilityGrammar("p", ProbabilityRules(["S"=>"A A [1.0]"]), ProbabilityLexicon(["A"=>"x [1.0] | y [0.0]"]))
    @test all(generate_random_sentence(g) == ("x x", 1.0) for _ in 1:10);
    @test cyk_parse(["y", "y"], g)[("S", 1, 2)] == 0.0;
end

# INSIDE-ALGORITHM: a sentence with one parse tree has the probability that cyk_parse gives it
let words = ["the", "robot", "is", "good"]
    @test inside_probability(words, aima.nlp.epsilon_probability_chomsky) ≈ cyk_parse(words, aima.nlp.epsilon_probability_chomsky)[("S", 1, 4)];
    @test inside_probability(words, aima.nlp.epsilon_probability_chomsky) ≈ 1 * (0.6 * 0.5 * 0.4) * (0.5 * 0.5 * 0.5);
end

# a grammar that is not in CNF is converted first: "he is" has the only parse S -> NP VP,
# NP -> Pronoun, VP -> Verb
@test inside_probability(["he", "is"], aima.nlp.epsilon_probability) ≈ 0.6 * (0.2 * 0.3) * (0.3 * 0.5);

# the PP attaches to the VP or to the NP: the probability is the sum of the two trees
let he = 0.2 * 0.3, is_ = 0.3 * 0.5, the_robot = 0.15 * 0.5 * 0.4, pp = 1 * 0.3 * (0.15 * 0.5 * 0.2)
    local vp_attachment = 0.15 * (0.2 * is_ * the_robot) * pp;
    local np_attachment = 0.2 * is_ * (0.15 * the_robot * pp);
    @test inside_probability(map(String, split("he is the robot in the fence")), aima.nlp.epsilon_probability) ≈
            0.6 * he * (vp_attachment + np_attachment);
end

# a sentence the grammar does not generate
@test inside_probability(["is", "he"], aima.nlp.epsilon_probability) == 0;
