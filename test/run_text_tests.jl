using Test;
using Printf;

using aima;

using aima.utils;

#The following text tests are from the aima-python doctests

# Base.Test tests for unigram and n-gram of words
flatland = String(read("./aima-data/EN-text/flatland.txt"));
word_sequence = extract_words(flatland);
P1 = UnigramWordModel(word_sequence);
P2 = NgramWordModel(2, word_sequence);
P3 = NgramWordModel(3, word_sequence);

@test (top(P1, 5) == [(2081,"the"),(1479,"of"),(1021,"and"),(1008,"to"),(850,"a")]);

@test (top(P2, 5) == [(368,("of","the")),(152,("to","the")),(152,("in","the")),(86,("of","a")),(80,("it","is"))]);

@test (top(P3, 5) == [(30,("a","straight","line")),
                        (19,("of","three","dimensions")),
                        (16,("the","sense","of")),
                        (13,("by","the","sense")),
                        (13,("as","well","as"))]);

@test (abs(P1["the"] - 0.0611) <= (0.001 * max(abs(P1["the"]), abs(0.0611))));

@test (abs(P2[("of", "the")] - 0.0108) <= (0.01 * max(abs(P2[("of", "the")]), abs(0.0108))));

@test (abs(P3[("so", "as", "to")] - 0.000323) <= (0.001 * max(abs(P3[("so", "as", "to")]), abs(0.000323))));

@test (!haskey(P2.conditional_probabilities, ("went",)));

@test (P3.conditional_probabilities[("in", "order")].dict == Dict([Pair("to", 6)]));

test_string = "unigram";
word_sequence = extract_words(test_string);
P1 = UnigramWordModel(word_sequence);

@test (P1.dict == Dict([Pair("unigram", 1)]));

test_string = "bigram text";
word_sequence = extract_words(test_string);
P2 = NgramWordModel(2, word_sequence);

@test (P2.dict == Dict([Pair(("bigram", "text"), 1)]));

test_string = "test trigram text here";
word_sequence = extract_words(test_string);
P3 = NgramWordModel(3, word_sequence);

@test (haskey(P3.dict, ("test", "trigram", "text")));

@test (haskey(P3.dict, ("trigram", "text", "here")));

# Base.Test tests for canonicalizing text
@test (extract_words("``EGAD'' Edgar cried.") == ["egad", "edgar", "cried"]);

@test (canonicalize_text("``EGAD'' Edgar cried.") == "egad edgar cried");

# Base.Test tests for samples() methods
story = String(read("./aima-data/EN-text/flatland.txt"));
story = story*String(read("./aima-data/gutenberg.txt"));
word_sequence = extract_words(story);
P1 = UnigramWordModel(word_sequence);
P2 = NgramWordModel(2, word_sequence);
P3 = NgramWordModel(3, word_sequence);

@test (length(split(samples(P1, 10))) == 10);

@test (length(split(samples(P2, 10))) == 10);

@test (length(split(samples(P3, 10))) == 10);

# Base.Test tests for unigram and n-gram of characters/letters
test_string = "test unigram";
word_sequence = extract_words(test_string);
P1 = UnigramCharModel(word_sequence);
expected_unigrams = Dict([Pair('n',1),
                        Pair('g', 1),
                        Pair('t', 2),
                        Pair('a', 1),
                        Pair('u', 1),
                        Pair('i', 1),
                        Pair('m', 1),
                        Pair('e', 1),
                        Pair('s', 1),
                        Pair('r', 1)]);

@test (length(P1.dict) == length(expected_unigrams));

@test (all(haskey(P1.dict, character) for character in setdiff(Set(test_string), Set(" "))));

test_string = "alpha beta";
word_sequence = extract_words(test_string);
P1 = NgramCharModel(1, word_sequence);

@test (length(P1.dict) == length(Set(collect(test_string))));

@test (all((function(c::Char)
                return haskey(P1.dict, (c,));
            end),
            Set(collect(test_string))));

test_string = "bigram";
word_sequence = extract_words(test_string);
P2 = NgramCharModel(2, word_sequence);
expected_bigrams = Dict([Pair((' ', 'b'), 1),
                        Pair(('b', 'i'), 1),
                        Pair(('i', 'g'), 1),
                        Pair(('g', 'r'), 1),
                        Pair(('r', 'a'), 1),
                        Pair(('a', 'm'), 1)]);

@test (length(P2.dict) == length(expected_bigrams));

@test (all(haskey(P2.dict, key) for key in keys(expected_bigrams)));

@test (all((P2.dict[key] == expected_bigrams[key]) for key in keys(expected_bigrams)));

test_string = "trigram";
word_sequence = extract_words(test_string);
P3 = NgramCharModel(3, word_sequence);
expected_trigrams = Dict([Pair((' ', 't', 'r'), 1),
                        Pair(('t', 'r', 'i'), 1),
                        Pair(('r', 'i', 'g'), 1),
                        Pair(('i', 'g', 'r'), 1),
                        Pair(('g', 'r', 'a'), 1),
                        Pair(('r', 'a', 'm'), 1)]);

@test (length(P3.dict) == length(expected_trigrams));

@test (all(haskey(P3.dict, key) for key in keys(expected_trigrams)));

@test (all((P3.dict[key] == expected_trigrams[key]) for key in keys(expected_trigrams)));

test_string = "trigram trigram trigram";
word_sequence = extract_words(test_string);
P3 = NgramCharModel(3, word_sequence);
expected_trigrams = Dict([Pair((' ', 't', 'r'), 3),
                        Pair(('t', 'r', 'i'), 3),
                        Pair(('r', 'i', 'g'), 3),
                        Pair(('i', 'g', 'r'), 3),
                        Pair(('g', 'r', 'a'), 3),
                        Pair(('r', 'a', 'm'), 3)]);

@test (length(P3.dict) == length(expected_trigrams));

@test (all(haskey(P3.dict, key) for key in keys(expected_trigrams)));

@test (all((P3.dict[key] == expected_trigrams[key]) for key in keys(expected_trigrams)));

# Base.Test tests for encoding
@test (shift_encode("This is a secret message.", 17) == "Kyzj zj r jvtivk dvjjrxv.");

@test (rot13("Hello, world!") == "Uryyb, jbeyq!");

@test (reduce(*, map((function(c::Char)
                            if (c == ' ')
                                return String(['s', ' ', c]);
                            else
                                return String([c]);
                            end
                        end),
                        collect("orange apple lemon "))) == "oranges  apples  lemons  ");

# Base.Test tests for decoding
flatland = read("./aima-data/EN-text/flatland.txt", String);
ring = ShiftCipherDecoder(flatland);

@test (decode_text(ring, "Kyzj zj r jvtivk dvjjrxv.") == "This is a secret message.");

@test (decode_text(ring, rot13("Hello, world!")) == "Hello, world!");

gutenberg = read("./aima-data/gutenberg.txt", String);
pd = PermutationCipherDecoder(canonicalize_text(gutenberg));

@test (decode_text(pd, "aba") in ("ece", "ete", "tat", "tit", "txt"));

pd = PermutationCipherDecoder(canonicalize_text(flatland));

@test (decode_text(pd, "aba") in ("ded", "did", "ece", "ele", "eme", "ere", "eve", "eye", "iti", "mom", "ses", "tat", "tit"));

# the letter bigrams are known to the model, and the score of a long text does not underflow:
# the identity code scores better (lower) than a code swapping two frequent letters
@test (pd.P2[('t', 'h')] > 0);

pd.ciphertext = canonicalize_text(first(flatland, 5000));
pd.character_domain = Set(c for c in pd.ciphertext if (c != ' '));

@test (0 != score_text(pd, []) < score_text(pd, [('e', 't'), ('t', 'e')]));

# Base.Test tests for generating arrays of bigrams
@test (bigrams("this") == [('t', 'h'), ('h', 'i'), ('i', 's')]);

@test (bigrams(["this", "is", "a", "test"]) == [("this", "is"), ("is", "a"), ("a", "test")]);

flatland = String(read("./aima-data/EN-text/flatland.txt"));
word_sequence = extract_words(flatland);
P = UnigramWordModel(word_sequence);
segmented_text, p = viterbi_text_segmentation("itiseasytoreadwordswithoutspaces", P);

@test (segmented_text == ["it", "is", "easy", "to", "read", "words", "without", "spaces"]);

# Base.Test tests for IR systems
uc = UnixConsultant();

function check_query(irs::T, results::AbstractVector, expected::AbstractVector) where {T <: AbstractInformationRetrievalSystem}
    @test (length(results) == length(expected));
    for (i, (score, id)) in enumerate(results)
        expected_score, expected_url = expected[i];
        @test (@sprintf("%.4f", score) == @sprintf("%.4f", expected_score));
        @test (basename(irs.documents[id].url) == basename(expected_url));
    end
    nothing;
end

check_query(uc,
            execute_query(uc, "how do I remove a file"),
            [(0.7683, "aima-data/MAN/rm.txt"),
            (0.6783, "aima-data/MAN/tar.txt"),
            (0.6779, "aima-data/MAN/cp.txt"),
            (0.6658, "aima-data/MAN/zip.txt"),
            (0.6458, "aima-data/MAN/gzip.txt"),
            (0.6374, "aima-data/MAN/pine.txt"),
            (0.6295, "aima-data/MAN/shred.txt"),
            (0.5746, "aima-data/MAN/pico.txt"),
            (0.4338, "aima-data/MAN/login.txt"),
            (0.4193, "aima-data/MAN/ln.txt")]);

check_query(uc,
            execute_query(uc, "how do I delete a file"),
            [(0.7547, "aima-data/MAN/diff.txt"),
            (0.6912, "aima-data/MAN/pine.txt"),
            (0.6356, "aima-data/MAN/tar.txt"),
            (0.6063, "aima-data/MAN/zip.txt"),
            (0.5746, "aima-data/MAN/pico.txt"),
            (0.5128, "aima-data/MAN/shred.txt"),
            (0.2672, "aima-data/MAN/tr.txt")]);

check_query(uc,
            execute_query(uc, "email"),
            [(0.1839, "aima-data/MAN/pine.txt"),
            (0.1201, "aima-data/MAN/info.txt"),
            (0.0989, "aima-data/MAN/pico.txt"),
            (0.0873, "aima-data/MAN/grep.txt"),
            (0.0807, "aima-data/MAN/zip.txt")]);

check_query(uc,
            execute_query(uc, "word count for files"),
            [(1.2815, "aima-data/MAN/grep.txt"),
            (0.9420, "aima-data/MAN/find.txt"),
            (0.8171, "aima-data/MAN/du.txt"),
            (0.5545, "aima-data/MAN/ps.txt"),
            (0.5342, "aima-data/MAN/more.txt"),
            (0.4200, "aima-data/MAN/dd.txt"),
            (0.1285, "aima-data/MAN/who.txt")]);

if (!Sys.iswindows())  # Windows 7/8 does not install a date executable by default
    check_query(uc, execute_query(uc, "learn: date"), []);
end

check_query(uc,
            execute_query(uc, "2003"),
            [(0.1458, "aima-data/MAN/pine.txt"),
            (0.1162, "aima-data/MAN/jar.txt")]);


# an information retrieval system on two documents: the score of a word in a document is
# log(1 + count) / log(1 + length of the document), and "the", "a" and "of" are stop words
let irs = InformationRetrievalSystem()
    aima.index_document(irs, "The cat\nthe cat sat on the mat", "d1");
    aima.index_document(irs, "Dogs\ndogs chase a cat", "d2");
    @test length(irs.documents) == 2 && irs.documents[1].title == "The cat" && irs.documents[2].number_of_words == 5;
    @test !haskey(irs.index, "the") && irs.index["cat"] == Dict(1=>2, 2=>1);
    local results = execute_query(irs, "cat");
    @test [id for (score, id) in results] == [1, 2];
    @test results[1][1] ≈ log(3) / log(9) && results[2][1] ≈ log(2) / log(6);
    @test execute_query(irs, "dogs") == [(log(3) / log(6), 2)];
    @test execute_query(irs, "cat", n=1) == [(log(3) / log(9), 1)];
end

# edge cases

# the empty text has the empty segmentation, of probability 1
@test viterbi_text_segmentation("", P) == ([], 1.0);

# fewer words (or characters) than n give no n-grams
@test isempty(NgramWordModel(3, ["two", "words"]).dict);
@test isempty(NgramCharModel(3, ["a"]).dict);

# repeated n-grams are counted, not added twice
@test NgramWordModel(2, ["a", "a", "a"]).dict == Dict(("a", "a")=>2);

@test isempty(bigrams("a")) && isempty(bigrams(String[]));

# a shift of 0 or 26 leaves the text as it is, and the decoder of the empty text returns it
@test shift_encode("Hello", 0) == shift_encode("Hello", 26) == "Hello";
@test decode_text(ring, "") == "";

# queries of no indexed word, of stop words only, and of no results
let irs = InformationRetrievalSystem()
    aima.index_document(irs, "The cat\nthe cat sat on the mat", "d1");
    @test isempty(execute_query(irs, "unicorn"));
    @test isempty(execute_query(irs, "the of a"));
    @test isempty(execute_query(irs, "cat", n=0));
end

# Viterbi segmentation: a text of unknown letters has probability 0 but is still covered, letter
# by letter, and a single known word is its own segmentation
let P = UnigramWordModel(["a", "b"])
    @test viterbi_text_segmentation("xyz", P) == (["x", "y", "z"], 0.0);
    @test viterbi_text_segmentation("a", P) == (["a"], 0.5);
end

# n-gram models of no words count nothing, and an unseen n-gram has probability 0
@test isempty(NgramWordModel(2, String[]).dict) && isempty(NgramCharModel(2, String[]).dict);
@test NgramWordModel(2, ["a", "b", "a", "b"])[("z", "z")] == 0.0 && NgramCharModel(2, ["ab"])[(' ', 'z')] == 0.0;

# the permutation decoder of the empty text returns it, and a text of one letter decodes to one letter
@test decode_text(PermutationCipherDecoder("the cat"), "") == "";
let decoded = decode_text(PermutationCipherDecoder("a a a"), "q")
    @test length(decoded) == 1 && decoded[1] in 'a':'z';
end
