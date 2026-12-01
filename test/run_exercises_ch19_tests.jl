using Test;

using aima;

using aima.utils;

# Tests of the exercises of chapter 19 (Knowledge in Learning), 3rd edition.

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
end

# two clauses equal up to the renaming of the variables
same_clause(c1, c2) = subsumes(c1, c2) && subsumes(c2, c1);

# 19-Knowledge-In-Learning/ex_5
@testset "ch19_ex5" begin
    for (c1, c2, c) in [("P(A, B) | Q(z)", "~Q(w)", "P(A, B)"),
                        ("~R(x) | P(x, B)", "R(A)", "P(A, B)"),
                        ("~P(x, y) | Q(x, y)", "~Q(u, v) | P(u, F(v))", "~P(x, y) | P(x, F(y))")]
        @test any(same_clause(r, expr(c)) for r in fol_resolvents(expr(c1), expr(c2)));
    end
    # a clause that is not a resolvent
    @test !any(same_clause(r, expr("P(B, A)")) for r in fol_resolvents(expr("P(A, B) | Q(z)"), expr("~Q(w)")));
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
end
