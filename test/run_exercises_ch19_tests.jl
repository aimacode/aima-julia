using Test;

using aima;

using aima.utils;

# Tests of the exercises of chapter 19 (Knowledge in Learning), 3rd edition.

# two clauses equal up to the renaming of the variables
same_clause(c1, c2) = subsumes(c1, c2) && subsumes(c2, c1);

# 19-Knowledge-In-Learning/ex_1
@testset "ch19_ex1" begin
    # the determination Nationality(x, n) and Nationality(y, n) and Language(x, l) imply Language(y, l)
    local determination = expr("All(x, All(y, All(n, All(l, (Nationality(x, n) & Nationality(y, n) & Language(x, l)) ==> Language(y, l)))))");
    local clauses = vcat(conjuncts(fol_to_conjunctive_normal_form(determination)),
                        map(expr, ["Nationality(Fernando, Brazil)", "Language(Fernando, Portuguese)", "Nationality(Joao, Brazil)"]));
    @test length(clauses) == 4;
    @test fol_resolution(clauses, expr("Language(Joao, Portuguese)"));
    @test fol_resolution(clauses, expr("Language(Fernando, Portuguese)"));
    # nothing is known of the language of someone of another nationality
    @test !fol_resolution(vcat(clauses, [expr("Nationality(Pierre, France)")]), expr("Language(Pierre, Portuguese)"), max_clauses=500);
    # as in the community answer: Fernando speaks Portuguese, S is the Skolem constant of the negated
    # conclusion, and the refutation takes four binary resolution steps
    clauses = vcat(conjuncts(fol_to_conjunctive_normal_form(determination)),
                    map(expr, ["Nationality(Fernando, Brazil)", "Language(Fernando, Portuguese)", "Nationality(S, Brazil)"]));
    @test fol_resolution(clauses, expr("Language(S, Portuguese)"));
    @test !fol_resolution(clauses, expr("Language(S, Spanish)"), max_clauses=200);
    local step = fol_resolvents(expr("~Language(S, Portuguese)"), clauses[1]);
    @test length(step) == 1 && same_clause(step[1], expr("~Nationality(x, n) | ~Nationality(S, n) | ~Language(x, Portuguese)"));
    step = fol_resolvents(step[1], expr("Nationality(S, Brazil)"));
    @test any(same_clause(r, expr("~Nationality(x, Brazil) | ~Language(x, Portuguese)")) for r in step);
    step = fol_resolvents(expr("~Nationality(x, Brazil) | ~Language(x, Portuguese)"), expr("Nationality(Fernando, Brazil)"));
    @test step == [expr("~Language(Fernando, Portuguese)")];
    @test fol_resolvents(step[1], expr("Language(Fernando, Portuguese)")) == [expr("FALSE")];
end

# 19-Knowledge-In-Learning/ex_5
@testset "ch19_ex5" begin
    for (c1, c2, c) in [("P(A, B) | Q(z)", "~Q(w)", "P(A, B)"),
                        ("~R(x) | P(x, B)", "R(A)", "P(A, B)"),
                        ("~P(x, y) | Q(x, y)", "~Q(u, v) | P(u, F(v))", "~P(x, y) | P(x, F(y))")]
        @test any(same_clause(r, expr(c)) for r in fol_resolvents(expr(c1), expr(c2)));
    end
    # a clause that is not a resolvent
    @test !any(same_clause(r, expr("P(B, A)")) for r in fol_resolvents(expr("P(A, B) | Q(z)"), expr("~Q(w)")));
    # as in the community answer
    # a. no C2 exists for C1 = P(x, y) => Q(x, y): a literal of C1 always survives
    for c2 in ("P(A, B)", "~Q(A, B)", "~Q(u, v) | P(u, v)", "Q(A, B) | P(A, B)", "P(u, v) | ~Q(u, v)")
        for r in fol_resolvents(expr("~P(x, y) | Q(x, y)"), expr(c2))
            @test r != expr("FALSE") && !same_clause(r, expr("P(A, B)"));
            @test any(l.operator == "Q" || (l.operator == "~" && l.arguments[1].operator == "P") for l in disjuncts(r));
        end
    end
    # with the implication reversed, C2 = Q(A, B) works; b. and c.: one example of each kind
    for (c1, c2, c) in [("~Q(x, y) | P(x, y)", "Q(A, B)", "P(A, B)"),
                        ("~Q(z) | P(A, B)", "Q(w)", "P(A, B)"),
                        ("P(A, B) | Q(z)", "~Q(w)", "P(A, B)"),
                        ("~Q(z) | P(A, B)", "Q(w) | P(A, B)", "P(A, B)"),
                        ("~P(x, y) | Q(x, y)", "~Q(u, v) | P(u, F(v))", "~P(x, y) | P(x, F(y))"),
                        ("~P(x, y) | Q(x, F(y))", "~Q(u, v) | P(u, v)", "~P(x, y) | P(x, F(y))"),
                        ("~P(x, y) | ~Q(z) | P(x, F(y))", "Q(w)", "~P(x, y) | P(x, F(y))")]
        @test any(same_clause(r, expr(c)) for r in fol_resolvents(expr(c1), expr(c2)));
    end
end

# 19-Knowledge-In-Learning/ex_7
@testset "ch19_ex7" begin
    local fkb = FOILKnowledgeBase([expr("P(A, B)")]);
    local old = ["a", "b", "c", "d", "e"];
    local literals = new_literals(fkb, (expr("Q(a, b, c, d, e)"), Expression[]));
    # the argument patterns over the old variables and the new ones, up to renaming the new variables,
    # with at least an old variable (a binary literal has at most one new variable then)
    local canonical(args) = Tuple((a in old) ? a : "new" * string(findfirst(==(a), filter(x -> !(x in old), collect(args)))) for a in args);
    local patterns = Set(canonical(args) for args in Iterators.product(vcat(old, ["n1", "n2"]), vcat(old, ["n1", "n2"]))
                        if any(a in old for a in args));
    @test length(patterns) == 35;
    @test length(literals) == length(patterns);
    @test all(l.operator == "P" && any(v.operator in old for v in l.arguments) for l in literals);
    # as in the community answer: sum over k < r of C(r, k) n^(r - k) B_k, with B_k the Bell numbers
    local bell = [1, 1, 2, 5];
    local number(n, r) = sum(binomial(r, k) * n^(r - k) * bell[k + 1] for k in 0:(r - 1));
    @test number(5, 2) == 35 && number(5, 3) == 230;
    # one ternary literal for each renaming of the new variables
    local ternary = new_literals(FOILKnowledgeBase([expr("R(A, B, C)")]), (expr("Q(a, b, c, d, e)"), Expression[]));
    local up_to_renaming = function(l)
        local names = String[];
        for a in l.arguments
            (a.operator in old || a.operator in names) || push!(names, a.operator);
        end
        return Tuple((a.operator in old) ? a.operator : string(findfirst(==(a.operator), names)) for a in l.arguments);
    end
    @test length(ternary) == number(5, 3) && length(Set(up_to_renaming(l) for l in ternary)) == number(5, 3);
end

# the facts derived by the definite clauses (head, body) from the given facts, up to the fixpoint
function least_model(facts::AbstractVector, clauses::AbstractVector)
    local model = Set{Expression}(facts);
    while (true)
        local new_facts = Set{Expression}();
        for (head, body) in clauses
            local substitutions = [Dict()];
            for literal in body
                substitutions = [theta for s in substitutions for f in model
                                for theta in (unify(substitute(s, literal), f, copy(s)),) if (theta !== nothing)];
            end
            for s in substitutions
                local fact = substitute(s, head);
                (fact in model) || push!(new_facts, fact);
            end
        end
        isempty(new_facts) && return model;
        union!(model, new_facts);
    end
end

# the FOIL gain T (log2(p1 / (p1 + n1)) - log2(p0 / (p0 + n0))) of adding the literal to a clause with
# the given positive and negative examples, T the positive examples that some extension covers
function foil_gain(fkb::FOILKnowledgeBase, literal::Expression, examples::Tuple)
    local extended = [vcat([extend_example(fkb, copy(e), literal) for e in E]...) for E in examples];
    local p0, n0, p1, n1 = length(examples[1]), length(examples[2]), length(extended[1]), length(extended[2]);
    local T = count(any(all(x[k] == e[k] for k in keys(e)) for x in extended[1]) for e in examples[1]);
    return T * (log2(p1 / (p1 + n1)) - log2(p0 / (p0 + n0)));
end

# 19-Knowledge-In-Learning/ex_8
@testset "ch19_ex8" begin
    local parents = [("George", "Elizabeth"), ("Elizabeth", "Charles"), ("Elizabeth", "Anne"),
                    ("Charles", "William"), ("Anne", "Peter"), ("William", "Louis")];
    local people = unique(vcat(first.(parents), last.(parents)));
    # the ancestors, as the transitive closure of Parent computed here
    local ancestors = Set(parents);
    while (true)
        local more = Set((a, c) for (a, b) in ancestors for (b2, c) in parents if (b == b2));
        issubset(more, ancestors) && break;
        union!(ancestors, more);
    end
    local facts = [expr("Parent($a, $b)") for (a, b) in parents];
    local fkb = FOILKnowledgeBase(facts);
    local example(a, b) = Dict(expr("x") => expr(a), expr("y") => expr(b));
    local positive = [example(a, b) for (a, b) in ancestors];
    local negative = [example(a, b) for a in people for b in people if !((a, b) in ancestors)];
    local clauses = foil(fkb, (positive, negative), expr("Ancestor(x, y)"));
    @test !isempty(clauses);
    local model = least_model(facts, clauses);
    @test all(expr("Ancestor($a, $b)") in model for (a, b) in ancestors);
    @test !any(expr("Ancestor($a, $b)") in model for a in people for b in people if !((a, b) in ancestors));
    let
        # the family of the answer, with 10 people
        local parents = [("Elizabeth", "Anne"), ("Elizabeth", "Andrew"), ("Philip", "Anne"), ("Philip", "Andrew"),
                        ("Anne", "Peter"), ("Anne", "Zara"), ("Mark", "Peter"), ("Mark", "Zara"),
                        ("Andrew", "Beatrice"), ("Andrew", "Eugenie"), ("Sarah", "Beatrice"), ("Sarah", "Eugenie")];
        local people = sort(unique(vcat(first.(parents), last.(parents))));
        local ancestors = Set(parents);
        while (true)
            local more = Set((a, c) for (a, b) in ancestors for (b2, c) in parents if (b == b2));
            issubset(more, ancestors) && break;
            union!(ancestors, more);
        end
        local facts = [expr("Parent($a, $b)") for (a, b) in parents];
        local example(a, b) = Dict(expr("x") => expr(a), expr("y") => expr(b));
        local positive = [example(a, b) for (a, b) in sort(collect(ancestors))];
        local negative = [example(a, b) for a in people for b in people if !((a, b) in ancestors)];
        # as in the community answer: 20 positive and 80 negative pairs, Parent(x, y) first (gain 27.86); in
        # the second clause four literals tie at 7.00, and after Parent(x, z) the gain prefers Parent(z, w)
        # (25.36) to Parent(z, y) (20.68)
        @test (length(people), length(positive), length(negative)) == (10, 20, 80);
        local clauses = foil(FOILKnowledgeBase(facts), (positive, negative), expr("Ancestor(x, y)"));
        @test clauses[1][1] == expr("Ancestor(x, y)") && clauses[1][2] == [expr("Parent(x, y)")];
        local fkb = FOILKnowledgeBase(facts);
        @test isapprox(foil_gain(fkb, expr("Parent(x, y)"), (positive, negative)), 12 * -log2(0.2));
        @test isapprox(foil_gain(fkb, expr("Parent(x, z)"), (positive, negative)), 14.7393, rtol=1e-4);
        for e in positive
            (expr("Parent($(e[expr("x")]), $(e[expr("y")]))") in facts) && tell(fkb, expr("Ancestor($(e[expr("x")]), $(e[expr("y")]))"));
        end
        local grand = [e for e in positive if !(expr("Parent($(e[expr("x")]), $(e[expr("y")]))") in facts)];
        for literal in ("Parent(x, z)", "Parent(z, y)", "Ancestor(x, z)", "Ancestor(z, y)")
            @test isapprox(foil_gain(fkb, expr(literal), (grand, negative)), 6.9963, rtol=1e-4);
        end
        local extended = Tuple(vcat([extend_example(fkb, copy(e), expr("Parent(x, z)")) for e in E]...) for E in (grand, negative));
        @test isapprox(foil_gain(fkb, expr("Parent(z, y)"), extended), 8 * log2(6));
        @test isapprox(foil_gain(fkb, expr("Parent(z, w)"), extended), 16 * (log2(6) - 1));
        # the tie of the second clause is broken in the order in which new_literals() generates the
        # candidates: the clause is Ancestor(x, y) <= Ancestor(x, z) & Ancestor(z, w) & Ancestor(u, y)
        local names = Dict("x"=>"x", "y"=>"y");
        for l in clauses[2][2], a in l.arguments
            haskey(names, a.operator) || (names[a.operator] = string("zwu"[length(names) - 1]));
        end
        @test [string(l.operator, "(", join([names[a.operator] for a in l.arguments], ", "), ")") for l in clauses[2][2]] ==
                ["Ancestor(x, z)", "Ancestor(z, w)", "Ancestor(u, y)"];
        local model = least_model(facts, clauses);
        @test all(expr("Ancestor($a, $b)") in model for (a, b) in ancestors);
        @test !any(expr("Ancestor($a, $b)") in model for a in people for b in people if !((a, b) in ancestors));
    end
end
