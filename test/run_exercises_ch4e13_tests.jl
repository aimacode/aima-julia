using Test;

using Random;

using aima;

# Exercises new in the 4th edition, chapter 13 (Probabilistic Reasoning), by the ids of
# aima-exercises

const T, F = true, false;
const TF = (T, F);

# the one-letter variables of a string, "AE" for ["A", "E"]
letters(s) = [string(c) for c in s];

# the tuples of n booleans, the last one changing fastest
boolean_tuples(n) = vec([reverse(t) for t in Iterators.product(ntuple(_ -> TF, n)...)]);

# all the permutations of v
permutations_of(v) = (length(v) <= 1) ? [collect(v)] :
    [vcat([v[i]], rest) for i in 1:length(v) for rest in permutations_of(vcat(v[1:(i - 1)], v[(i + 1):end]))];

# all the subsets of v of size k, in the order of itertools.combinations
subsets(v, k) = [collect(c) for c in aima.combinations(collect(v), k)];

# A BayesianNetwork with the edges "A->B C->B ..." (and the isolated nodes), its CPTs taken from
# cpts or else drawn from rng; the nodes are added parents first.
function dag(edges, nodes=""; rng=nothing, cpts=nothing)
    local pairs = [Tuple(map(String, split(e, "->"))) for e in split(edges)];
    local names = String[];
    for v in vcat([v for p in pairs for v in p], map(String, split(nodes)))
        (v in names) || push!(names, v);
    end
    local parents = Dict(v=>[a for (a, b) in pairs if b == v] for v in names);
    rng = (rng === nothing) ? MersenneTwister(0) : rng;
    local order = String[];
    while (length(order) < length(names))
        local ready = [v for v in names if !(v in order) && all(p in order for p in parents[v])];
        isempty(ready) && error("the edges make a cycle: ", edges);
        append!(order, ready);
    end
    local specs = [];
    for v in order
        local cpt = (cpts !== nothing && haskey(cpts, v)) ? cpts[v] :
            Dict(k=>0.1 + 0.8 * rand(rng) for k in boolean_tuples(length(parents[v])));
        push!(specs, (v, parents[v], cpt));
    end
    return BayesianNetwork(specs);
end

edges_of(bn) = Set((p, n.variable) for n in bn.nodes for p in n.parents);

edge_string(edges) = join([string(a, "->", b) for (a, b) in edges], " ");

# every (X, Y, Z) with X before Y in variables and Z a subset of the others, each Z extended with
# the variables of given
function statements(variables, given=String[])
    local result = [];
    for (X, Y) in subsets(variables, 2)
        local rest = [v for v in variables if !(v in (X, Y))];
        for k in 0:length(rest), Z in subsets(rest, k)
            push!(result, (X, Y, vcat(Z, given)));
        end
    end
    return result;
end

# the (X, Y, Z) over variables (all of bn's by default) that bn's structure asserts by
# d-separation; the variables of given are added to every Z
function independences(bn, variables=nothing, given=String[])
    variables = sort((variables === nothing) ? collect(bn.variables) : collect(variables));
    return Set((X, Y, Z[1:(end - length(given))]) for (X, Y, Z) in statements(variables, given) if d_separated(bn, X, Y, Z));
end

# whether G can represent every distribution of H: G asserts no independence that H does not
can_represent(G, H, variables=nothing, given=String[]) = issubset(independences(G, variables), independences(H, variables, given));

# the joint distribution of bn
function joint(bn)
    local P = JointProbabilityDistribution(collect(bn.variables));
    for values in boolean_tuples(length(bn.variables))
        local e = Dict(zip(bn.variables, values));
        P[values] = prod(probability(n, e[n.variable], e) for n in bn.nodes);
    end
    return P;
end

prob(P, event) = enumerate_joint([v for v in P.variables if !haskey(event, v)], Dict{Any, Any}(event), P);

# whether X and Y are independent given Z in P, by is_independent on each slice of P with the
# values of Z fixed
function independent(P, X, Y, Z=String[])
    for z in boolean_tuples(length(Z))
        local zd = Dict(zip(Z, z));
        local S = JointProbabilityDistribution([X, Y]);
        for (x, y) in boolean_tuples(2)
            S[(x, y)] = prob(P, merge(Dict(X=>x, Y=>y), zd)) / prob(P, zd);
        end
        is_independent([X, Y], S) || return false;
    end
    return true;
end

# whether P factorizes as the product of its conditionals P(X | parents in G)
function fits(G, P)
    local parents = Dict(n.variable=>n.parents for n in G.nodes);
    for (values, p) in P.probabilities
        local e = Dict(zip(P.variables, values));
        local q = prod(prob(P, Dict(v=>e[v] for v in vcat([X], parents[X]))) / prob(P, Dict(v=>e[v] for v in parents[X]))
                        for X in keys(parents));
        isapprox(p, q, rtol=1e-9) || return false;
    end
    return true;
end

close_to(a, b; tol=1e-9) = isapprox(a, b, rtol=tol, atol=tol);

const DAGS = [1=>"", 2=>"A->C", 3=>"B->A B->C", 4=>"A->B A->C B->C", 5=>"A->B B->C", 6=>"A->B C->B"];

@testset "ch4e13_ex2" begin
    # 4e/13/DAGS
    local rng = MersenneTwister(2);
    for given in ("C->B C->A B->A", "A->B B->C")
        local H = dag(given, rng=rng);
        local P = joint(H);
        local by_dsep = Set(g for (g, s) in DAGS if can_represent(dag(s, "A B C"), H));
        # d-separation and fitting the CPTs of the graph to a generic P agree
        @test by_dsep == Set(g for (g, s) in DAGS if fits(dag(s, "A B C"), P));
    end
end

# whether G satisfies ok and loses it when any one of its edges is removed
function minimal(G, ok)
    ok(G) || return false;
    for edge in edges_of(G)
        if (ok(dag(edge_string(setdiff(edges_of(G), Set([edge]))), join(G.variables, " "))))
            return false;
        end
    end
    return true;
end

@testset "ch4e13_ex3" begin
    # 4e/13/ABDE
    local rng = MersenneTwister(3);
    local N = dag("A->C B->C C->D C->E", rng=rng);
    local P = joint(N);
    # (a) P(A, B, D, E), (b) given A = a, (c) given D = d, E = e: the nets of the authors' answer
    # represent it and no edge can be removed
    local marginal = dag("A->D A->E B->D B->E D->E");
    @test minimal(marginal, G -> can_represent(G, N, letters("ABDE")));
    local Q = JointProbabilityDistribution(letters("ABDE"));
    for values in boolean_tuples(4)
        Q[values] = prob(P, Dict(zip(letters("ABDE"), values)));
    end
    @test fits(marginal, Q);
    local given_a = dag("B->C C->D C->E");
    @test minimal(given_a, G -> can_represent(G, N, letters("BCDE"), ["A"]));
    local given_de = dag("A->B A->C B->C");
    @test minimal(given_de, G -> can_represent(G, N, letters("ABC"), ["D", "E"]));
end

const RMVE = [("A->D B->D B->F C->F D->E E->F", [("A", "B", "F"), ("A", "F", "D"), ("B", "C", "")]),
            ("A->B A->D B->C B->D B->E C->E C->F D->E E->F", [("A", "D", "B"), ("A", "F", "C"), ("C", "D", "B")])];

nodes_of(edges) = join(sort(collect(Set(v for e in split(edges) for v in split(e, "->")))), " ");

without(edges, cut) = join([e for e in split(edges) if !(e in cut)], " ");

# the smallest sets of edges whose removal makes every relation (X, Y, Z) hold
function removals(edges, relations)
    local nodes = nodes_of(edges);
    for k in 0:length(split(edges))
        local found = [Set(cut) for cut in subsets(map(String, split(edges)), k)
                        if all(d_separated(dag(without(edges, cut), nodes), X, Y, letters(Z)) for (X, Y, Z) in relations)];
        isempty(found) || return found;
    end
end

@testset "ch4e13_ex4" begin
    # 4e/13/RMVE
    local rng = MersenneTwister(4);
    for (edges, relations) in RMVE
        local nodes = nodes_of(edges);
        for cut in removals(edges, relations)
            local P = joint(dag(without(edges, cut), nodes, rng=rng));
            # the relations hold in the numbers too
            @test all(independent(P, X, Y, letters(Z)) for (X, Y, Z) in relations);
            # and no smaller cut would do
            for c in cut
                local smaller = without(edges, setdiff(cut, Set([c])));
                @test !all(d_separated(dag(smaller, nodes), X, Y, letters(Z)) for (X, Y, Z) in relations);
            end
        end
    end
end

reverse_edges(edges) = join([join(reverse(split(e, "->")), "->") for e in split(edges)], " ");

function acyclic(edges)
    local pairs = [Tuple(split(e, "->")) for e in split(edges)];
    local nodes = Set(v for p in pairs for v in p);
    local done = Set();
    while (length(done) < length(nodes))
        local ready = Set(v for v in setdiff(nodes, done) if all(a in done for (a, b) in pairs if b == v));
        isempty(ready) && return false;
        union!(done, ready);
    end
    return true;
end

# the fewest arrows to add to the reversed net so that it can represent every distribution of the
# original one
function fewest_arrows(original, nodes)
    local target = independences(dag(original, nodes));
    local reversed = reverse_edges(original);
    local present = split(reversed);
    local candidates = [string(a, "->", b) for a in split(nodes) for b in split(nodes)
                        if a != b && !(string(a, "->", b) in present) && !(string(b, "->", a) in present)];
    for k in 0:length(candidates), extra in subsets(candidates, k)
        local edges = join(vcat([reversed], extra), " ");
        if (acyclic(edges) && issubset(independences(dag(edges, nodes)), target))
            return k;
        end
    end
end

@testset "ch4e13_ex5" begin
    # 4e/13/REVB
    local pairs = [("A->B", "A B C", "B->A"), ("A->B C->B", "A B C", "B->A B->C A->C"),
                    ("D->A B->D B->E B->C", "A B C D E", "A->D D->B E->B C->B D->C D->E E->C")];
    for (original, nodes, answer) in pairs
        local G0 = dag(original, nodes);
        # the nets of the authors' answer can represent the original, with the fewest arrows
        @test can_represent(dag(answer, nodes), G0);
        @test fewest_arrows(original, nodes) == length(split(answer)) - length(split(original));
    end
end

# every DAG over nodes, as a string of edges, fewest edges first
function all_dags(nodes)
    local pairs = subsets(split(nodes), 2);
    local found = String[];
    for choice in vec(collect(Iterators.product(ntuple(_ -> (nothing, 0, 1), length(pairs))...)))
        local edges = join([(c == 0) ? string(a, "->", b) : string(b, "->", a) for ((a, b), c) in zip(pairs, choice) if c !== nothing], " ");
        acyclic(edges) && push!(found, edges);
    end
    return sort(found, by=e -> length(split(e)));
end

satisfies(G, holds, fails) = all(d_separated(G, X, Y, letters(Z)) for (X, Y, Z) in holds) &&
                            !any(d_separated(G, X, Y, letters(Z)) for (X, Y, Z) in fails);

@testset "ch4e13_ex6" begin
    # 4e/13/MINB
    local rng = MersenneTwister(6);
    local parts = [("A B C", [("A", "B", "")], [("A", "B", "C")]),
                    ("A B C D", [("A", "D", "C"), ("A", "B", ""), ("B", "C", "")], [("A", "B", "D")]),
                    ("A B C D", [("A", "B", ""), ("C", "D", "AB")], [("C", "D", "A"), ("C", "D", "B")])];
    for (nodes, holds, fails) in parts
        local good = [e for e in all_dags(nodes) if satisfies(dag(e, nodes), holds, fails)];
        local fewest = isempty(good) ? String[] : [e for e in good if length(split(e)) == length(split(good[1]))];
        # each structure with the fewest arrows meets the constraints in the numbers too
        for edges in fewest
            local P = joint(dag(edges, nodes, rng=rng));
            @test all(independent(P, X, Y, letters(Z)) for (X, Y, Z) in holds);
            @test !any(independent(P, X, Y, letters(Z)) for (X, Y, Z) in fails);
        end
    end
end

# P(cls | e) under the naive Bayes model with the class prior and the P(feature | cls) of P, the
# features in flat given the same conditional for both classes
function naive_bayes_posterior(P, cls, features, e; flat=String[])
    local scores = Dict();
    for c in TF
        local score = prob(P, Dict(cls=>c));
        for f in features
            score = score * ((f in flat) ? 0.5 : prob(P, Dict(f=>e[f], cls=>c)) / prob(P, Dict(cls=>c)));
        end
        scores[c] = score;
    end
    return scores[T] / sum(values(scores));
end

@testset "ch4e13_ex7" begin
    # 4e/13/BFSH
    local rng = MersenneTwister(7);
    local first_net = dag("F->W F->C W->R", rng=rng);
    local second_net = dag("F->A F->B A->W B->R B->C", rng=rng);
    # (a) the naive Bayes assumption fails, but P(F | W, C, R) = P(F | W, C), so naive Bayes with a
    # flat P(R | F) gives the true posterior, as in the authors' answer
    @test !d_separated(first_net, "W", "R", "F");
    @test d_separated(first_net, "F", "R", ["W", "C"]);
    local P = joint(first_net);
    for (w, c, r) in boolean_tuples(3)
        local e = Dict("W"=>w, "C"=>c, "R"=>r);
        @test close_to(enumeration_ask("F", e, first_net)[T], naive_bayes_posterior(P, "F", letters("WCR"), e, flat=["R"]));
    end
    # (b) R and C are dependent given F, and naive Bayes cannot represent the posterior
    @test !d_separated(second_net, "R", "C", "F");
    local Q = JointProbabilityDistribution(letters("FWCR"));
    local PQ = joint(second_net);
    for values in boolean_tuples(4)
        Q[values] = prob(PQ, Dict(zip(letters("FWCR"), values)));
    end
    @test any(!close_to(enumeration_ask("F", e, second_net)[T], naive_bayes_posterior(Q, "F", letters("WCR"), e, flat=letters(flat)))
            for e in (Dict("W"=>w, "C"=>c, "R"=>r) for (w, c, r) in boolean_tuples(3)) for flat in ("", "W", "C", "R"));
end

@testset "ch4e13_ex8" begin
    # 4e/13/MRBL
    local rng = MersenneTwister(8);
    local edges = "A->B A->Y Y->C B->C Y->D E->D D->F C->G";
    local net = dag(edges, rng=rng);
    local blanket = sort(collect(markov_blanket(net, "Y")));
    local others = [v for v in net.variables if !(v in blanket) && v != "Y"];
    # without Y, its children's CPTs (now given fewer parents) reset at random
    local reduced = dag(join([e for e in split(edges) if !occursin("Y", e)], " "), "Y", rng=rng,
                        cpts=Dict(n.variable=>n.cpt for n in net.nodes if n.variable != "Y" && !("Y" in n.parents)));
    for values in boolean_tuples(length(blanket))
        local mb = Dict(zip(blanket, values));
        for X in others
            @test close_to(enumeration_ask(X, mb, net)[T], enumeration_ask(X, mb, reduced)[T]);
        end
    end
end

const BNCI = "A->B A->C B->D B->F C->D D->E";

@testset "ch4e13_ex10" begin
    # 4e/13/BNCI
    local net = dag(BNCI, rng=MersenneTwister(10));
    local P = joint(net);
    for (X, Y, Z) in [("A", "E", ""), ("B", "C", "A"), ("F", "C", "A"), ("B", "C", "AE")]
        # d-separation and the numbers of a generic net agree
        @test d_separated(net, X, Y, letters(Z)) == independent(P, X, Y, letters(Z));
    end
end

@testset "ch4e13_ex11" begin
    # 4e/13/CIBN
    local net = dag("A->B A->C B->D C->D C->F D->F D->E E->G F->H", rng=MersenneTwister(11));
    local queries = [("B", "C", ""), ("B", "C", "G"), ("B", "C", "H"), ("A", "D", "G"), ("A", "D", "H"), ("B", "C", "AF"),
                    ("F", "B", "DA"), ("F", "B", "DC")];
    # only (viii) is guaranteed, the rest undetermined, as in the authors' answer
    @test [d_separated(net, X, Y, letters(Z)) for (X, Y, Z) in queries] == vcat(fill(F, 7), [T]);
end

const TFBN = "A->D A->E B->D B->E B->F C->E C->F D->G D->H E->G E->H E->K F->H F->K";

@testset "ch4e13_ex12" begin
    # 4e/13/TFBN
    local net = dag(TFBN, rng=MersenneTwister(12));
    local queries = [("A", "C", ""), ("A", "C", "E"), ("A", "C", "G"), ("A", "K", ""), ("A", "G", "DEF"), ("A", "B", "DEF"),
                    ("A", "C", "DFK"), ("A", "G", "D")];
    for (X, Y, Z) in queries
        local evidence = [Dict(zip(letters(Z), e)) for e in boolean_tuples(length(Z))];
        local differs(e) = !close_to(elimination_ask(X, merge(e, Dict(Y=>T)), net)[T], elimination_ask(X, merge(e, Dict(Y=>F)), net)[T]);
        # d-separation agrees with variable elimination on a generic net
        if (d_separated(net, X, Y, letters(Z)))
            @test !any(differs(e) for e in evidence);
        else
            @test any(differs(e) for e in evidence);
        end
    end
end

@testset "ch4e13_ex13" begin
    # 4e/13/BNNT
    local P = joint(dag("X->Y Y->Z", rng=MersenneTwister(13)));
    local c(event, given="") = e -> prob(P, Dict(v=>e[v] for v in letters(event * given))) / prob(P, Dict(v=>e[v] for v in letters(given)));
    local product(fs...) = e -> prod(f(e) for f in fs);
    local factorizations = [product(c("X"), c("Y", "X"), c("Z", "XY")),
                            product(c("X"), c("Y", "X"), c("Z", "Y")),
                            product(c("X"), c("Y", "Z"), c("Z", "X")),
                            product(c("Z"), c("Y", "Z"), c("X", "YZ")),
                            product(c("Z"), c("Y", "Z"), c("X", "Y"))];
    # (i), (ii), (iv), (v) true and (iii) false, as in the authors' answer
    @test [all(close_to(f(Dict(zip(letters("XYZ"), v))), P[v]) for v in boolean_tuples(3)) for f in factorizations] == [T, T, F, T, T];
end

@testset "ch4e13_ex14" begin
    # 4e/13/PRRV
    local rng = MersenneTwister(14);
    local P = joint(dag("A->B A->C B->C", rng=rng));
    # Q is the net B <- A -> C with the conditionals of P, and it gives them back
    local given_a(P, X, a) = prob(P, Dict("A"=>a, X=>T)) / prob(P, Dict("A"=>a));
    local make_q(P) = BayesianNetwork([("A", "", prob(P, Dict("A"=>T))),
                                        ("B", "A", Dict(a=>given_a(P, "B", a) for a in TF)),
                                        ("C", "A", Dict(a=>given_a(P, "C", a) for a in TF))]);
    local Q = make_q(P);
    for a in TF
        @test close_to(enumeration_ask("B", Dict("A"=>a), Q)[T], given_a(P, "B", a));
        @test close_to(enumeration_ask("C", Dict("A"=>a), Q)[T], given_a(P, "C", a));
    end
    @test independent(joint(Q), "B", "C", ["A"]);
    # when B and C are independent given A in P as well, Q is P
    local P2 = joint(dag("A->B A->C", rng=rng));
    @test all(close_to(joint(make_q(P2))[v], P2[v]) for v in keys(P2.probabilities));
end

const CDBV = [1=>"X->Y Y->Z", 2=>"X->Z W->Y", 3=>"X->Y W->Y Z->Y", 4=>"Y->X W->X Z->W", 5=>"X->Y Z->W", 6=>"X->Y W->Z"];

@testset "ch4e13_ex15" begin
    # 4e/13/CDBV
    # a joint consistent with the tables (1 is true): P(W) = .6 whatever X, and P(W | Z) fixes
    # P(Z = 0) = 2/3
    local net = BayesianNetwork([("X", "", 0.25), ("Y", "X", Dict(F=>0.7, T=>0.9)), ("Z", "", 1 / 3), ("W", "Z", Dict(F=>0.8, T=>0.2))]);
    for x in TF
        @test close_to(enumeration_ask("W", Dict("X"=>x), net)[T], 0.6);
    end
    for (z, w) in ((F, 0.8), (T, 0.2))
        @test close_to(enumeration_ask("W", Dict("Z"=>z), net)[T], w);
    end
    local P = joint(net);
    # W is independent of X, and the dependences X-Y and W-Z are what a net must keep
    @test independent(P, "W", "X");
    @test !independent(P, "X", "Y") && !independent(P, "W", "Z");
    local ok(G) = !d_separated(G, "X", "Y") && !d_separated(G, "W", "Z");
    # 4, 5, 6 can represent it, and 5, 6 are minimal, as in the authors' answer
    @test [g for (g, s) in CDBV if ok(dag(s, "W X Y Z"))] == [4, 5, 6];
    @test [g for (g, s) in CDBV if minimal(dag(s, "W X Y Z"), ok)] == [5, 6];
end

@testset "ch4e13_ex16" begin
    # 4e/13/ABCE
    # the figure: centre -> top right, centre -> bottom left, top right -> top left, top right -> D,
    # D -> bottom left, bottom left -> top left
    local rng = MersenneTwister(16);
    local assertions = [("A", "B", "DE"), ("E", "D", "B"), ("E", "C", "AB"), ("C", "D", "AB")];
    local labelings = String[];
    for (centre, tr, tl, bl) in permutations_of(letters("ABCE"))
        local edges = edge_string([(centre, tr), (centre, bl), (tr, tl), (tr, "D"), ("D", bl), (bl, tl)]);
        if (all(d_separated(dag(edges), X, Y, letters(Z)) for (X, Y, Z) in assertions))
            push!(labelings, edges);
        end
    end
    @test !isempty(labelings);
    for edges in labelings
        local P = joint(dag(edges, rng=rng));
        @test all(independent(P, X, Y, letters(Z)) for (X, Y, Z) in assertions);
    end
end

const DSEP = "A->B B->C B->D C->E C->F D->F D->G";

# The search problem of the authors' answer: a state is a node and the direction, "up" (entered
# from a child) or "down" (entered from a parent), of an active trail from X; the goal is any state
# at Y.
struct DSeparationProblem <: aima.AbstractProblem
    initial::Tuple{String, String}
    Y::String
    Z::Set{String}
    parents::Dict
    children::Dict
    ancestors::Set{String}
end

function DSeparationProblem(bn, X, Y, Z)
    local parents = Dict(n.variable=>n.parents for n in bn.nodes);
    local children = Dict(v=>[w for w in bn.variables if v in parents[w]] for v in bn.variables);
    local ancestors = Set{String}();
    local frontier = collect(Z);
    while (!isempty(frontier))
        local v = pop!(frontier);
        if (!(v in ancestors))
            push!(ancestors, v);
            append!(frontier, parents[v]);
        end
    end
    return DSeparationProblem((X, "up"), Y, Set{String}(Z), parents, children, ancestors);
end

function aima.actions(p::DSeparationProblem, state::Tuple)
    local v, direction = state;
    local moves = Tuple{String, String}[];
    if (!(v in p.Z))
        if (direction == "up")
            append!(moves, [(u, "up") for u in p.parents[v]]);
        end
        append!(moves, [(c, "down") for c in p.children[v]]);
    elseif (direction == "down")
        append!(moves, [(u, "up") for u in p.parents[v]]);
    end
    if (direction == "down" && !(v in p.Z) && v in p.ancestors)
        append!(moves, [(u, "up") for u in p.parents[v]]);
    end
    return moves;
end

aima.get_result(p::DSeparationProblem, state::Tuple, action::Tuple) = action;
aima.goal_test(p::DSeparationProblem, state::Tuple) = state[1] == p.Y && !(state[1] in p.Z);
aima.path_cost(p::DSeparationProblem, cost::Float64, state1::Tuple, action::Tuple, state2::Tuple) = cost + 1;

@testset "ch4e13_ex17" begin
    # 4e/13/DSEP
    local net = dag(DSEP);
    # (a) as in the authors' answer
    @test [v for v in letters("ACDFG") if d_separated(net, "E", v, ["B"])] == ["A", "D", "G"];
    @test [v for v in letters("ACDE") if d_separated(net, "G", v, ["B", "F"])] == ["A"];
    # (b) the search problem finds Y exactly when X and Y are not d-separated
    for X in net.variables, Y in net.variables
        (X == Y) && continue;
        for k in 0:2, Z in subsets([v for v in net.variables if !(v in (X, Y))], k)
            local found = uniform_cost_search(DSeparationProblem(net, X, Y, Z));
            @test (found === nothing) == d_separated(net, X, Y, Z);
        end
    end
end

@testset "ch4e13_ex18" begin
    # 4e/13/MUMP
    # the CPTs of the figure: P(+i) = .8, P(+r) = .4, P(+m | I, R)
    local net = BayesianNetwork([("I", "", 0.8), ("R", "", 0.4),
                                ("M", "I R", Dict((T, T)=>0.0, (T, F)=>0.0, (F, T)=>0.7, (F, F)=>0.2))]);
    local P = joint(net);
    # (a) the rows given in the question, and the completed table sums to 1
    local given = Dict((F, T, T)=>0.056, (F, T, F)=>0.024, (F, F, T)=>0.024, (F, F, F)=>0.096);
    for ((i, r, m), p) in given
        @test close_to(P[Dict("I"=>i, "R"=>r, "M"=>m)], p);
    end
    @test close_to(sum(values(P.probabilities)), 1);
    # (b), (c) enumeration agrees with the sums over the table and with elimination
    @test close_to(enumeration_ask("M", Dict(), net)[T], prob(P, Dict("M"=>T)));
    @test close_to(enumeration_ask("R", Dict("M"=>T), net)[T], prob(P, Dict("R"=>T, "M"=>T)) / prob(P, Dict("M"=>T)));
    @test close_to(enumeration_ask("R", Dict("M"=>T), net)[T], elimination_ask("R", Dict("M"=>T), net)[T]);
    # (d) on the net of the second figure, d-separation agrees with a generic net
    local big = dag("V->I V->R F->R I->M R->M", rng=MersenneTwister(18));
    local Q = joint(big);
    for (X, Y, Z) in [("V", "M", "IR"), ("V", "M", "R"), ("M", "F", "R"), ("V", "F", ""), ("V", "F", "M"), ("V", "F", "I")]
        @test d_separated(big, X, Y, letters(Z)) == independent(Q, X, Y, letters(Z));
    end
end

@testset "ch4e13_ex19" begin
    # 4e/13/NINE
    local edges = join(vcat([string("X", i, j, "->X", i, j + 1) for i in 1:3 for j in 1:2],
                            [string("X", i, j, "->X", i + 1, j) for i in 1:2 for j in 1:3]), " ");
    local net = dag(edges);
    local others = [v for v in net.variables if v != "X31"];
    local separated(Z) = sort([v for v in others if !(v in Z) && d_separated(net, "X31", v, Z)]);
    # as in the authors' answer (which marks (c) to be checked: it is right)
    @test separated(String[]) == String[];
    @test separated(["X11"]) == ["X12", "X13"];
    @test separated(["X11", "X33"]) == String[];
end

# every acyclic orientation of the undirected edges "A-B B-C ..."
function orientations(skeleton)
    local pairs = [Tuple(split(e, "-")) for e in split(skeleton)];
    local found = String[];
    for flips in vec(collect(Iterators.product(ntuple(_ -> (0, 1), length(pairs))...)))
        local edges = join([(f == 0) ? string(a, "->", b) : string(b, "->", a) for ((a, b), f) in zip(pairs, flips)], " ");
        acyclic(edges) && push!(found, edges);
    end
    return found;
end

@testset "ch4e13_ex20" begin
    # 4e/13/EDGD
    local rng = MersenneTwister(20);
    local parts = [("A-B B-C C-D C-E B-F F-G G-H", [("D", "G", ""), ("D", "E", ""), ("H", "F", "")], [("D", "A", "")]),
                    ("B-C C-D C-E B-F F-G G-C", [("D", "F", ""), ("D", "E", "")], [("D", "G", "")])];
    for (skeleton, holds, fails) in parts
        local found = [e for e in orientations(skeleton) if satisfies(dag(e), holds, fails)];
        @test !isempty(found);
        for edges in found
            local P = joint(dag(edges, rng=rng));
            @test all(independent(P, X, Y, letters(Z)) for (X, Y, Z) in holds);
            @test !any(independent(P, X, Y, letters(Z)) for (X, Y, Z) in fails);
        end
    end
end

const PABC = [1=>"", 2=>"A->B", 3=>"A->C", 4=>"C->A", 5=>"A->B A->C C->B", 6=>"A->B A->C", 7=>"A->C C->B", 8=>"B->C C->A"];

@testset "ch4e13_ex21" begin
    # 4e/13/PABC
    local rng = MersenneTwister(21);
    local holds = Int64[];
    for (g, edges) in PABC
        local P = joint(dag(edges, "A B C", rng=rng));
        local numbers = all(close_to(prob(P, Dict("A"=>a, "B"=>b)) * prob(P, Dict("C"=>c)), prob(P, Dict("A"=>a)) * prob(P, Dict("B"=>b, "C"=>c)))
                            for (a, b, c) in boolean_tuples(3));
        # the equation holds exactly when B is independent of A and C
        @test numbers == d_separated(dag(edges, "A B C"), "B", ["A", "C"]);
        numbers && push!(holds, g);
    end
    @test holds == [1, 3, 4];   # as in the authors' answer
end

const GTEN = [1=>"", 2=>"A->B", 3=>"B->C", 4=>"A->C B->C", 5=>"C->A C->B", 6=>"B->A B->C", 7=>"C->A A->B", 8=>"C->B B->A",
                9=>"A->B A->C B->C", 10=>"B->A C->A B->C"];
const BTEN = [1=>"C->A", 2=>"A->B B->C", 3=>"A->B C->B"];

@testset "ch4e13_ex22" begin
    # 4e/13/GTEN
    local rng = MersenneTwister(22);
    for (b, edges) in BTEN
        # d-separation and fitting each G to a generic distribution of B agree
        local P = joint(dag(edges, "A B C", rng=rng));
        @test Set(g for (g, s) in GTEN if can_represent(dag(s, "A B C"), dag(edges, "A B C"))) ==
                Set(g for (g, s) in GTEN if fits(dag(s, "A B C"), P));
    end
end

doom() = BayesianNetwork([("E", "", 0.4), ("M", "", 0.1), ("S", "E M", Dict((T, T)=>1.0, (T, F)=>0.8, (F, T)=>0.3, (F, F)=>0.1)),
                        ("B", "M", Dict(T=>1.0, F=>0.1))]);

@testset "ch4e13_ex23" begin
    # 4e/13/DOOM
    local net = doom();
    local P = joint(net);
    # as in the authors' answer
    @test round(P[Dict("E"=>F, "S"=>F, "M"=>F, "B"=>F)], digits=4) == 0.4374;
    @test round(enumeration_ask("B", Dict(), net)[T], digits=4) == 0.19;
    @test round(enumeration_ask("M", Dict("B"=>T), net)[T], digits=4) == 0.5263;
    @test round(enumeration_ask("M", Dict("S"=>T, "B"=>T, "E"=>T), net)[T], digits=4) == 0.5814;
    @test round(enumeration_ask("E", Dict("M"=>T), net)[T], digits=4) == 0.4;
    @test close_to(elimination_ask("M", Dict("S"=>T, "B"=>T, "E"=>T), net)[T], enumeration_ask("M", Dict("S"=>T, "B"=>T, "E"=>T), net)[T]);
end

@testset "ch4e13_ex24" begin
    # 4e/13/BGEN
    local cpt = Dict("G"=>0.1, "A"=>Dict(T=>1.0, F=>0.1), "B"=>0.4, "S"=>Dict((T, T)=>1.0, (T, F)=>0.9, (F, T)=>0.8, (F, F)=>0.1));
    local net = BayesianNetwork([("G", "", cpt["G"]), ("A", "G", cpt["A"]), ("B", "", cpt["B"]), ("S", "A B", cpt["S"])]);
    local queries = [("A", Dict()), ("A", Dict("B"=>T)), ("A", Dict("S"=>T, "B"=>T)), ("G", Dict("A"=>T)), ("G", Dict("B"=>T))];
    # enumeration and elimination agree, and (a) is the product of the CPT entries
    for (X, e) in queries
        @test close_to(enumeration_ask(X, e, net)[T], elimination_ask(X, e, net)[T]);
    end
    @test close_to(joint(net)[Dict("G"=>T, "A"=>T, "B"=>T, "S"=>T)], cpt["G"] * cpt["A"][T] * cpt["B"] * cpt["S"][(T, T)]);
    # G and B are d-separated, and the numbers agree
    @test d_separated(net, "G", "B") && d_separated(net, "A", "B");
    @test close_to(enumeration_ask("G", Dict("B"=>T), net)[T], enumeration_ask("G", Dict(), net)[T]);
end

@testset "ch4e13_ex25" begin
    # 4e/13/BTST
    local net = BayesianNetwork([("A", "", 0.1), ("B", "", 0.5), ("T", "A", Dict(T=>1.0, F=>0.2)),
                                ("S", "A B", Dict((T, T)=>1.0, (T, F)=>0.8, (F, T)=>1.0, (F, F)=>0.0))]);
    # as in the authors' answer
    @test close_to(joint(net)[Dict("A"=>F, "B"=>T, "T"=>F, "S"=>T)], 0.36);
    @test close_to(enumeration_ask("A", Dict("B"=>T), net)[T], 0.1);
    @test close_to(enumeration_ask("A", Dict("T"=>T, "S"=>T, "B"=>T), net)[T], 5 / 14);
    @test close_to(enumeration_ask("A", Dict("T"=>T, "S"=>T), net)[T], 0.5);
    # (e) a common cause G of A and B removes A independent of B, and B of T
    local aged = dag("G->A G->B A->T A->S B->S");
    @test !d_separated(aged, "A", "B") && !d_separated(aged, "B", "T");
    # (f) on the net of the second figure: only (ii) guaranteed, as in the authors' answer
    local second_net = dag("U->V U->W V->X W->X X->Y X->Z W->Z");
    local queries = [("V", "W", ""), ("V", "W", "U"), ("V", "W", "UY"), ("V", "Z", "UX"), ("X", "Z", "W")];
    @test [d_separated(second_net, X, Y, letters(Z)) for (X, Y, Z) in queries] == [F, T, F, F, F];
end

@testset "ch4e13_ex26" begin
    # 4e/13/BJNT
    local pa, pb = 0.25, 0.75;
    local pc = Dict((T, T)=>1.0, (T, F)=>0.0, (F, T)=>0.5, (F, F)=>0.0);
    local net = BayesianNetwork([("A", "", pa), ("B", "", pb), ("C", "A B", pc)]);
    local P = joint(net);
    # (a) the joint is P(A) P(B) P(C | A, B)
    for (a, b, c) in boolean_tuples(3)
        @test close_to(P[Dict("A"=>a, "B"=>b, "C"=>c)], (a ? pa : 1 - pa) * (b ? pb : 1 - pb) * (c ? pc[(a, b)] : 1 - pc[(a, b)]));
    end
    # (b)-(d) enumeration agrees with the sums over the joint and with elimination
    @test close_to(enumeration_ask("C", Dict(), net)[T], prob(P, Dict("C"=>T)));
    @test close_to(enumeration_ask("A", Dict("B"=>T), net)[T] * enumeration_ask("B", Dict(), net)[T], prob(P, Dict("A"=>T, "B"=>T)));
    @test close_to(enumeration_ask("A", Dict("B"=>T, "C"=>T), net)[T] * elimination_ask("B", Dict("C"=>T), net)[T],
                    prob(P, Dict("A"=>T, "B"=>T, "C"=>T)) / prob(P, Dict("C"=>T)));
end

@testset "ch4e13_ex27" begin
    # 4e/13/BJTW
    local net = BayesianNetwork([("A", "", 0.8), ("B", "A", Dict(T=>0.8, F=>0.5)), ("C", "B", Dict(T=>0.8, F=>0.5)),
                                ("D", "B", Dict(T=>0.7, F=>0.1))]);
    # as in the authors' answer
    @test close_to(enumeration_ask("A", Dict(), net)[T], 0.8);
    @test close_to(joint(net)[Dict("A"=>T, "B"=>F, "C"=>F, "D"=>T)], 0.008);
    @test round(enumeration_ask("A", Dict("B"=>F, "C"=>F, "D"=>T), net)[T], digits=3) == 0.615;
end

# a decision network: the Bayesian network, the actions and the utility of the action and of the
# values of the utility parents; no variable is observable
decision_network(bn, actions, utility, parents) = InformationGatheringAgentProgram(bn, actions, utility, parents, String[], v -> 1);

meu(dn, evidence) = last(best_action(dn, evidence));

@testset "ch4e13_ex28" begin
    # 4e/13/PACL
    # (a), (b) P -> W with 5 pellets out of 20
    local small = BayesianNetwork([("P", "", 5 / 20), ("W", "P", Dict(T=>0.7, F=>0.2))]);
    @test close_to(enumeration_ask("W", Dict(), small)[T], elimination_ask("W", Dict(), small)[T]);
    @test close_to(enumeration_ask("P", Dict("W"=>T), small)[T], elimination_ask("P", Dict("W"=>T), small)[T]);
    # (c), (d) the net of the figure
    local net = BayesianNetwork([("M", "", 0.5), ("P", "", 0.25), ("W", "M P", Dict((T, T)=>0.6, (T, F)=>0.1, (F, T)=>0.8, (F, F)=>0.3)),
                                ("B", "P", Dict(T=>0.8, F=>0.4))]);
    local P = joint(net);
    @test close_to(P[Dict("M"=>F, "P"=>T, "W"=>T, "B"=>F)],
                    enumeration_ask("M", Dict(), net)[F] * enumeration_ask("P", Dict("M"=>F), net)[T] *
                    enumeration_ask("W", Dict("M"=>F, "P"=>T), net)[T] * enumeration_ask("B", Dict("M"=>F, "P"=>T, "W"=>T), net)[F]);
    for (X, Y, Z) in [("W", "B", ""), ("W", "B", "P"), ("M", "P", ""), ("M", "P", "W"), ("M", "B", ""), ("M", "B", "P"), ("M", "B", "W")]
        @test d_separated(net, X, Y, letters(Z)) == independent(P, X, Y, letters(Z));
    end
    # (e)-(g) the half table of the question is the joint of the net but for its first entry, .08,
    # where the CPTs of the figure give .5 * .25 * .6 * .8 = .06
    local half = Dict((T, T, T, T)=>0.08, (T, T, T, F)=>0.015, (T, T, F, T)=>0.04, (T, T, F, F)=>0.01,
                    (T, F, T, T)=>0.015, (T, F, T, F)=>0.0225, (T, F, F, T)=>0.135, (T, F, F, F)=>0.2025);
    for ((m, p, w, b), q) in half
        @test close_to(P[Dict("M"=>m, "P"=>p, "W"=>w, "B"=>b)], q) == ((m, p, w, b) != (T, T, T, T));
    end
    @test close_to(P[Dict("M"=>T, "P"=>T, "W"=>T, "B"=>T)], 0.06);
    # and fighting or running is decided by a decision network on it
    local decision = decision_network(net, ["fight", "run"], (a, s) -> (a == "run") ? -1 : (s["W"] ? 10 : -5), ["W"]);
    local e = Dict("M"=>T, "B"=>T);
    local win = enumeration_ask("W", e, net)[T];
    @test close_to(expected_utility(decision, "fight", e), 10 * win - 5 * (1 - win));
    @test first(best_action(decision, e)) == aima.argmax(["fight", "run"], a -> expected_utility(decision, a, e));
end

const ELIM = "A->G B->G G->M C->H M->H M->I I->D I->E M->L L->F L->K M->N N->J N->O J->O M->P M->Q P->R Q->R";

function ancestors(bn, variables)
    local parents = Dict(n.variable=>n.parents for n in bn.nodes);
    local found = Set{String}();
    local frontier = collect(variables);
    while (!isempty(frontier))
        local v = pop!(frontier);
        if (!(v in found))
            push!(found, v);
            append!(frontier, parents[v]);
        end
    end
    return found;
end

@testset "ch4e13_ex30" begin
    # 4e/13/ELIM
    local net = dag(ELIM, rng=MersenneTwister(30));
    local keep = ancestors(net, ["Q", "E"]);
    local pruned = BayesianNetwork([(n.variable, n.parents, n.cpt) for n in net.nodes if n.variable in keep]);
    # the variables that are not ancestors of the query or of the evidence can be dropped
    @test close_to(elimination_ask("Q", Dict("E"=>T), net)[T], enumeration_ask("Q", Dict("E"=>T), pruned)[T]);
    @test length(keep) < length(net.variables);
end

elmu() = dag("U->W V->W V->X V->T W->Y X->Y T->Z", rng=MersenneTwister(31));

largest(trace) = maximum(length(scope) for (var, scope) in trace);

@testset "ch4e13_ex31" begin
    # 4e/13/ELMU
    local net = elmu();
    local trace = [];
    local posterior = elimination_ask("Z", Dict("Y"=>T), net, order=letters("UVWTX"), trace=trace);
    # the factors of the authors' answer, +y left out
    @test [(v, sort(collect(s))) for (v, s) in trace] ==
            [("U", ["V", "W"]), ("V", ["T", "W", "X"]), ("W", ["T", "X"]), ("T", ["X", "Z"]), ("X", ["Z"])];
    @test close_to(posterior[T], enumeration_ask("Z", Dict("Y"=>T), net)[T]);
    # (d) T, X, W, U, V keeps every factor at 2 variables, the fewest of any order
    trace = [];
    elimination_ask("Z", Dict("Y"=>T), net, order=letters("TXWUV"), trace=trace);
    @test largest(trace) == 2;
    local best = Int64[];
    for order in permutations_of(letters("UVWTX"))
        local steps = [];
        elimination_ask("Z", Dict("Y"=>T), net, order=order, trace=steps);
        push!(best, largest(steps));
    end
    @test minimum(best) == 2;
end

# The search of the authors' answer: a state is the tuple of the variables eliminated so far, an
# action eliminates one more, and its cost is the size of the table that the join step creates,
# i.e., of the product of the factors that mention the variable, before it is summed out.
struct EliminationOrder <: aima.AbstractProblem
    initial::Tuple
    bn::BayesianNetwork
    X::String
    e::Dict
    hidden::Vector{String}
end

EliminationOrder(bn, X, e) = EliminationOrder((), bn, X, e, [v for v in bn.variables if v != X && !haskey(e, v)]);
aima.actions(p::EliminationOrder, state::Tuple) = [v for v in p.hidden if !(v in state)];
aima.get_result(p::EliminationOrder, state::Tuple, action::String) = (state..., action);
aima.goal_test(p::EliminationOrder, state::Tuple) = length(state) == length(p.hidden);
function aima.path_cost(p::EliminationOrder, c::Float64, state1::Tuple, action::String, state2::Tuple)
    local trace = [];
    local rest = [v for v in p.hidden if !(v in state2)];
    elimination_ask(p.X, p.e, p.bn, order=vcat(collect(state2), rest), trace=trace);
    local (var, scope) = trace[length(state1) + 1];
    return c + 2^length(union(scope, Set([var])));
end

@testset "ch4e13_ex33" begin
    # 4e/13/ELMO
    local net = dag("A->B B->C B->D C->E D->E", rng=MersenneTwister(33));
    local problem = EliminationOrder(net, "D", Dict("E"=>T, "C"=>T));
    local node = uniform_cost_search(problem);
    # first A and then B, with cost 4 + 4 = 8, as in the authors' answer
    @test node.state == ("A", "B") && node.path_cost == 8;
    # first B and then A costs 8 + 4 = 12
    local cost = aima.path_cost(problem, 0.0, (), "B", ("B",));
    @test aima.path_cost(problem, cost, ("B",), "A", ("B", "A")) == 12;
end

const TANB = "Y->X1 Y->X2 Y->X3 Y->X4 Y->X5 Y->X6 X1->X2 X2->X3 X2->X4 X4->X5 X4->X6";

@testset "ch4e13_ex34" begin
    # 4e/13/TANB
    local net = dag(TANB, rng=MersenneTwister(34));
    local features = [string("X", i) for i in 1:6];
    # (a), (b) the class of largest posterior, with no evidence and with all the features
    @test close_to(enumeration_ask("Y", Dict(), net)[T], elimination_ask("Y", Dict(), net)[T]);
    for values in boolean_tuples(6)
        local e = Dict(zip(features, values));
        @test close_to(enumeration_ask("Y", e, net)[T], elimination_ask("Y", e, net)[T]);
    end
    # (c), (d) every order gives the same posterior; the best ones keep the factors smallest
    for (X, e) in (("Y", Dict("X5"=>T)), ("X3", Dict("X5"=>T)))
        local exact = enumeration_ask(X, e, net)[T];
        local hidden = [v for v in net.variables if v != X && !haskey(e, v)];
        local sizes = Int64[];
        for order in permutations_of(hidden)
            local trace = [];
            @test close_to(elimination_ask(X, e, net, order=order, trace=trace)[T], exact);
            push!(sizes, largest(trace));
        end
        @test minimum(sizes) < maximum(sizes);
    end
end

@testset "ch4e13_ex35" begin
    # 4e/13/CHEA
    local p_honest = 4 // 5;
    local deal = Dict(T=>fill(1 // 3, 3), F=>[1 // 4, 1 // 2, 1 // 4]);
    local camera = Dict(T=>1 // 4, F=>4 // 5);
    local net = DiscreteBayesianNetwork([("H", "", [T, F], Dict(()=>[Float64(p_honest), Float64(1 - p_honest)])),
                                        ("D", "H", [5, 10, 11], Dict(h=>Float64.(deal[h]) for h in TF)),
                                        ("C", "H", [T, F], Dict(h=>[Float64(camera[h]), Float64(1 - camera[h])] for h in TF))]);
    # (a), (d) enumeration agrees with elimination
    @test close_to(enumeration_ask("H", Dict("D"=>11), net)[F], elimination_ask("H", Dict("D"=>11), net)[F]);
    local e = Dict("D"=>10, "C"=>T);
    local honest = enumeration_ask("H", e, net)[T];
    @test close_to(honest, elimination_ask("H", e, net)[T]);
    # (c) the net asserts D independent of C given H, and nothing else
    @test all(close_to(enumeration_ask("D", Dict("H"=>h, "C"=>c), net)[d], enumeration_ask("D", Dict("H"=>h), net)[d])
            for h in TF for c in TF for d in (5, 10, 11));
    # (e), (f) the decision network and the value of perfect information on H
    local payoff = Dict(("arrest", F)=>4, ("arrest", T)=>-10, ("continue", F)=>-2, ("continue", T)=>1);
    local decision = decision_network(net, ["arrest", "continue"], (a, s) -> payoff[(a, s["H"])], ["H"]);
    for a in ("arrest", "continue")
        @test close_to(expected_utility(decision, a, e), honest * payoff[(a, T)] + (1 - honest) * payoff[(a, F)]);
    end
    local with_info = sum(p * meu(decision, merge(e, Dict("H"=>h))) for (h, p) in ((T, honest), (F, 1 - honest)));
    @test with_info - meu(decision, e) >= 0;
end

@testset "ch4e13_ex36" begin
    # 4e/13/VELT
    local f1 = Factor(["A", "B"], Dict((T, T)=>0.1, (T, F)=>0.5, (F, T)=>0.2, (F, F)=>0.5));
    local f3 = Factor(["B", "D"], Dict((T, T)=>0.2, (T, F)=>0.2, (F, T)=>0.5, (F, F)=>0.1));
    local bn = BayesianNetwork();
    local joined = pointwise_product(f1, f3, bn);
    local table = Dict((a, b, d)=>round(probability(joined, Dict("A"=>a, "B"=>b, "D"=>d)), digits=4) for (a, b, d) in boolean_tuples(3));
    # as in the authors' answer
    @test table == Dict((T, T, T)=>0.02, (T, T, F)=>0.02, (T, F, T)=>0.25, (T, F, F)=>0.05,
                        (F, T, T)=>0.04, (F, T, F)=>0.04, (F, F, T)=>0.25, (F, F, F)=>0.05);
    local f4 = sum_out(joined, "B", bn);
    local summed = Dict((a, d)=>round(probability(f4, Dict("A"=>a, "D"=>d)), digits=4) for (a, d) in boolean_tuples(2));
    @test summed == Dict((T, T)=>0.27, (T, F)=>0.07, (F, T)=>0.29, (F, F)=>0.09);
end

@testset "ch4e13_ex37" begin
    # 4e/13/BPAH
    local net = dag("A->D B->E C->F D->H E->H F->H", rng=MersenneTwister(37));
    local trace = [];
    local posterior = elimination_ask("A", Dict("H"=>T), net, order=letters("BECFD"), trace=trace);
    @test [v for (v, s) in trace] == letters("BECFD");
    @test close_to(posterior[T], enumeration_ask("A", Dict("H"=>T), net)[T]);
    # each factor is over variables still to be eliminated, or the query
    for (i, (v, scope)) in enumerate(trace)
        @test issubset(scope, union(Set(letters("BECFD"[(i + 1):end])), Set(["A"])));
    end
end

function lattice(m, n, rng)
    local edges = vcat([string("V", i, j, "->V", i, j + 1) for i in 1:m for j in 1:(n - 1)],
                        [string("V", i, j, "->V", i + 1, j) for i in 1:(m - 1) for j in 1:n]);
    return dag(join(edges, " "), rng=rng);
end

@testset "ch4e13_ex38" begin
    # 4e/13/LATT
    local m, n = 4, 5;
    local net = lattice(m, n, MersenneTwister(38));
    local e = Dict(string("V", m, n)=>T);
    local hidden = [v for v in net.variables if v != "V11" && !haskey(e, v)];
    # eliminating row by row from the corner of the evidence keeps the factors small, and gives
    # the posterior of the default order of elimination_ask
    local order = sort(hidden, by=v -> (-parse(Int64, v[2]), -parse(Int64, v[3])));
    local trace, default = [], [];
    local posterior = elimination_ask("V11", e, net, order=order, trace=trace);
    @test close_to(posterior[T], elimination_ask("V11", e, net, trace=default)[T]);
    @test largest(trace) <= largest(default);
end

@testset "ch4e13_ex39" begin
    # 4e/13/CUTS
    local rng = MersenneTwister(39);
    local N = dag("A->B A->C A->D A->E A->G B->E C->F D->G E->H F->H G->H", rng=rng);
    local N1 = dag("B->E C->F D->G E->H F->H G->H", rng=rng);
    local widest(trace) = sort(collect(last(trace[argmax([length(s) for (v, s) in trace])])));
    # (a) alphabetical elimination, as in the authors' answer
    local trace = [];
    elimination_ask("H", Dict("F"=>T), N, order=letters("ABCDEG"), trace=trace);
    @test widest(trace) == letters("BCDEG");
    trace = [];
    elimination_ask("H", Dict("F"=>T), N1, order=letters("BCDEG"), trace=trace);
    @test widest(trace) == ["G", "H"];
    # (b) with A instantiated the factors are those of N'
    for a in TF
        trace = [];
        elimination_ask("H", Dict("F"=>T, "A"=>a), N, order=letters("BCDEG"), trace=trace);
        @test largest(trace) == 2;
    end
    # (c) the two instantiated results, weighted by P(a | +f), give P(H | +f)
    local combined = sum(elimination_ask("H", Dict("F"=>T, "A"=>a), N)[T] * enumeration_ask("A", Dict("F"=>T), N)[a] for a in TF);
    @test close_to(combined, enumeration_ask("H", Dict("F"=>T), N)[T]);
end

# Weighted model count: the sum over the models of sentence of the product of the weights of their
# literals (weight maps each symbol to its weight when true and when false).
function wmc(sentence, weight)
    local symbols = sort(collect(proposition_symbols(sentence)), by=string);
    local total = 0.0;
    for values in boolean_tuples(length(symbols))
        local model = Dict(zip(symbols, values));
        if (pl_true(sentence, model=model) == true)
            total = total + prod(weight[string(s)][v] for (s, v) in model);
        end
    end
    return total;
end

@testset "ch4e13_ex40" begin
    # 4e/13/WMCX
    # (a) the value given in the question
    local S = expr("(A | B) & (~B | ~C) & (~B | C)");
    @test close_to(wmc(S, Dict(s=>Dict(T=>0.7, F=>0.3) for s in letters("ABC"))), 0.21);
    # (b) a translation of the chain A -> B -> C: a parameter symbol R for each row of each CPT, true
    # exactly in the worlds that use that row, weighted by its entry
    local net = dag("A->B B->C", rng=MersenneTwister(40));
    local clauses, weight = String[], Dict();
    local tf(v) = v ? "T" : "F";
    for node in net.nodes
        weight[node.variable] = Dict(T=>1, F=>1);
        for row in boolean_tuples(length(node.parents)), value in TF
            local R = string("R", node.variable, tf(value), join(map(tf, row)));
            local world = join(vcat([value ? node.variable : string("~", node.variable)],
                                    [r ? p : string("~", p) for (p, r) in zip(node.parents, row)]), " & ");
            push!(clauses, string("(", R, " <=> (", world, "))"));
            local p = node.cpt[row];
            weight[R] = Dict(T=>(value ? p : 1 - p), F=>1);
        end
    end
    local sentence = join(clauses, " & ");
    for evidence in (Dict(), Dict("C"=>T), Dict("A"=>F, "C"=>T))
        local e = join([string(" & ", v ? "" : "~", k) for (k, v) in evidence]);
        local p_true = wmc(expr(string(sentence, " & B", e)), weight);
        local p_false = wmc(expr(string(sentence, " & ~B", e)), weight);
        @test close_to(p_true / (p_true + p_false), enumeration_ask("B", evidence, net)[T]);
    end
end

const BLNK = "A->E A->B B->C B->E B->F B->I C->D C->F C->G D->G D->K E->H E->I F->G F->I F->J G->J G->K";

@testset "ch4e13_ex41" begin
    # 4e/13/BLNK
    local net = dag(BLNK);
    local blankets = Dict(v=>join(sort(collect(markov_blanket(net, v)))) for v in net.variables);
    # as in the authors' answer for A, C, G, H, I, J, K; for B, D, E, F the authors' answer leaves
    # out the other parents of a child (B: I, via E -> I and F -> I; D: F, via F -> G; E: F, via
    # F -> I; F: D and E, via D -> G and E -> I)
    @test blankets == Dict("A"=>"BE", "B"=>"ACEFI", "C"=>"BDFG", "D"=>"CFGK", "E"=>"ABFHI", "F"=>"BCDEGIJ", "G"=>"CDFJK",
                            "H"=>"E", "I"=>"BEF", "J"=>"FG", "K"=>"DG");
    # given its blanket, each variable is d-separated from the rest
    for (v, mb) in blankets
        local rest = [w for w in net.variables if w != v && !occursin(w, mb)];
        @test isempty(rest) || d_separated(net, v, rest, letters(mb));
    end
end

xyz() = BayesianNetwork([("X", "", 2 / 5), ("Y", "X", Dict(T=>2 / 3, F=>3 / 4)), ("Z", "Y", Dict(T=>1 / 3, F=>1 / 5))]);

@testset "ch4e13_ex42" begin
    # 4e/13/XYZS
    local net = xyz();
    local e = Dict("X"=>T, "Z"=>T);
    local exact = enumeration_ask("Y", e, net)[T];
    # rejection keeps exactly the samples consistent with the evidence
    local samples = [Dict("X"=>T, "Y"=>T, "Z"=>T), Dict("X"=>F, "Y"=>T, "Z"=>T), Dict("X"=>F, "Y"=>F, "Z"=>T),
                    Dict("X"=>T, "Y"=>F, "Z"=>F), Dict("X"=>T, "Y"=>F, "Z"=>T)];
    @test all(consistent_with(s, e) == (s["X"] && s["Z"]) for s in samples);
    # both samplers converge to the exact posterior
    local rng = MersenneTwister(42);
    @test abs(rejection_sampling("Y", e, net, 20000, rng)[T] - exact) < 0.03;
    @test abs(likelihood_weighting("Y", e, net, 20000, rng)[T] - exact) < 0.02;
    @test close_to(exact, elimination_ask("Y", e, net)[T]);
end

const HIJK = "A->E B->E B->F C->F C->G D->G E->H E->I F->I F->J G->J G->K";

@testset "ch4e13_ex43" begin
    # 4e/13/HIJK
    local net = dag(HIJK, rng=MersenneTwister(43));
    # as in the authors' answer
    @test sort(collect(markov_blanket(net, "A"))) == ["B", "E"];
    @test sort(collect(markov_blanket(net, "F"))) == ["B", "C", "E", "G", "I", "J"];
    @test sort(collect(markov_blanket(net, "K"))) == ["G"];
    # and the Gibbs distribution of each, P(X | all the others), is the product of the answer:
    # P(A | +b, +e) ~ P(A) P(+e | A, +b), P(F | ...) ~ P(F | +b, +c) P(+i | +e, F) P(+j | F, +g),
    # P(K | +g)
    local state = Dict(v=>T for v in net.variables);
    local p(X, value, event) = probability(variable_node(net, X), value, merge(event, Dict(X=>value)));
    local normalized(f) = f(T) / (f(T) + f(F));
    local expected = Dict("A"=>normalized(a -> p("A", a, state) * p("E", T, merge(state, Dict("A"=>a)))),
                        "F"=>normalized(f -> p("F", f, state) * p("I", T, merge(state, Dict("F"=>f))) * p("J", T, merge(state, Dict("F"=>f)))),
                        "K"=>normalized(k -> p("K", k, state)));
    for (X, value) in expected
        local rest = Dict(v=>T for v in net.variables if v != X);
        @test close_to(enumeration_ask(X, rest, net)[T], value);
    end
end

dancing() = BayesianNetwork([("S", "", 0.9), ("C", "", 0.5), ("M", "S", Dict(T=>0.8, F=>0.1)), ("N", "S", Dict(T=>0.7, F=>0.9)),
                            ("D", "C M N", Dict((T, T, T)=>0.9, (T, T, F)=>0.8, (T, F, T)=>0.8, (T, F, F)=>0.2,
                                                (F, T, T)=>0.8, (F, T, F)=>0.5, (F, F, T)=>0.6, (F, F, F)=>0.1))]);

@testset "ch4e13_ex44" begin
    # 4e/13/DANC
    local net = dancing();
    # the likelihood weight of a sample is the product of the CPT entries of the evidence
    local e = Dict("S"=>F, "D"=>F);
    for sample in (Dict("S"=>F, "C"=>T, "M"=>T, "N"=>T, "D"=>F), Dict("S"=>F, "C"=>T, "M"=>F, "N"=>F, "D"=>F))
        local weight = prod(probability(variable_node(net, v), x, sample) for (v, x) in e);
        @test 0 < weight < 1;
    end
    # the samplers converge to the exact posteriors
    local rng = MersenneTwister(44);
    local exact = enumeration_ask("M", e, net)[T];
    @test abs(likelihood_weighting("M", e, net, 20000, rng)[T] - exact) < 0.02;
    exact = enumeration_ask("M", Dict("D"=>T, "S"=>T), net)[T];
    @test abs(rejection_sampling("M", Dict("D"=>T, "S"=>T), net, 20000, rng)[T] - exact) < 0.02;
    @test close_to(exact, elimination_ask("M", Dict("D"=>T, "S"=>T), net)[T]);
end

function money()
    local uniform_below(k) = Dict(v=>((v <= k) ? 1 / k : 0.0) for v in 1:100);
    local values = collect(1:100);
    return DiscreteBayesianNetwork([("A", "", values, Dict(()=>fill(1 / 100, 100))),
                                    ("B", "A", values, Dict(a=>uniform_below(a) for a in values)),
                                    ("C", "B", values, Dict(b=>uniform_below(b) for b in values)),
                                    ("D", "C", values, Dict(c=>uniform_below(c) for c in values))]);
end

@testset "ch4e13_ex45" begin
    # 4e/13/MONY
    local net = money();
    local PB = elimination_ask("B", Dict(), net);
    # (b), (c) as in the authors' answer
    for b in (1, 7, 50, 100)
        @test close_to(PB[b], sum(1 / a for a in b:100) / 100);
    end
    local PA = elimination_ask("A", Dict("B"=>30), net);
    for a in 30:100
        @test close_to(PA[a] * a, PA[30] * 30);
    end
    # (d) rejection keeps only the first sample, with A > 50: estimate 1
    local samples = [(52, 21, 10, 5), (34, 21, 6, 3), (96, 48, 12, 2), (13, 12, 10, 1), (54, 12, 11, 6), (91, 32, 31, 29)];
    local kept = [s for s in samples if consistent_with(Dict(zip(letters("ABCD"), s)), Dict("D"=>5))];
    @test kept == [samples[1]];
    # (e) the weights P(D = 5 | c) and the estimate, as in the authors' answer (whose question
    # renames A, B, C, D to S, J, B, X)
    samples = [(52, 21, 10, 5), (34, 21, 4, 5), (87, 12, 10, 5), (41, 12, 5, 5), (91, 32, 4, 5)];
    local weights = [probability(variable_node(net, "D"), 5, Dict(zip(letters("ABCD"), s))) for s in samples];
    @test [round(w, digits=4) for w in weights] == [0.1, 0.0, 0.1, 0.2, 0.0];
    @test close_to(sum(w for (w, s) in zip(weights, samples) if s[1] > 50) / sum(weights), 0.5);
    # and the exact value, for comparison
    PA = elimination_ask("A", Dict("D"=>5), net);
    @test round(sum(PA[a] for a in 51:100), digits=3) == 0.511;
end

@testset "ch4e13_ex46" begin
    # 4e/13/SMPL
    local net = BayesianNetwork([("R", "", 0.4), ("E", "R", Dict(T=>0.3, F=>0.6)), ("W", "R", Dict(T=>0.9, F=>0.2)),
                                ("M", "E W", Dict((T, T)=>0.1, (T, F)=>0.45, (F, T)=>0.35, (F, F)=>0.9)),
                                ("F", "W", Dict(T=>0.15, F=>0.75))]);
    local P = joint(net);
    # the hint of the question, P(f, m) = .181, is not what the CPTs of the figure give
    @test round(prob(P, Dict("F"=>T, "M"=>T)), digits=4) == 0.2682;
    @test close_to(prob(P, Dict("F"=>T, "M"=>T)), enumeration_ask("M", Dict("F"=>T), net)[T] * enumeration_ask("F", Dict(), net)[T]);
    # the prior probability of a sample is the product of the CPT entries along it
    for sample in (Dict("R"=>T, "E"=>T, "W"=>F, "M"=>T, "F"=>T), Dict("R"=>T, "E"=>F, "W"=>T, "M"=>F, "F"=>T))
        @test close_to(P[sample], prod(probability(n, sample[n.variable], sample) for n in net.nodes));
    end
    # and prior sampling draws them with that frequency
    local rng = MersenneTwister(46);
    local sample = Dict("R"=>T, "E"=>F, "W"=>T, "M"=>F, "F"=>T);
    local hits = count(_ -> prior_sample(net, rng) == sample, 1:20000);
    @test abs(hits / 20000 - P[sample]) < 0.005;
end

@testset "ch4e13_ex48" begin
    # 4e/13/SMP2
    local net = BayesianNetwork([("A", "", 0.1), ("B", "", 0.7), ("C", "A B", Dict((T, T)=>0.25, (F, T)=>0.6, (T, F)=>0.5, (F, F)=>0.2)),
                                ("D", "C", Dict(T=>0.5, F=>0.8))]);
    # (a) the fraction of rejected samples is 1 - P(+a)
    local rng = MersenneTwister(48);
    local kept = count(_ -> prior_sample(net, rng)["A"], 1:20000);
    @test abs((1 - kept / 20000) - (1 - enumeration_ask("A", Dict(), net)[T])) < 0.01;
    # (b), (c) likelihood weighting converges to the exact posterior
    local e = Dict("A"=>T, "D"=>T);
    local exact = enumeration_ask("B", e, net)[F];
    @test abs(likelihood_weighting("B", e, net, 20000, rng)[F] - exact) < 0.02;
    # (d) Gibbs sampling handles the downstream evidence of P(C | +d)
    exact = enumeration_ask("C", Dict("D"=>T), net)[T];
    @test abs(gibbs_ask("C", Dict("D"=>T), net, 5000, rng=rng)[T] - exact) < 0.03;
end

@testset "ch4e13_ex49" begin
    # 4e/13/ZGZG
    local k = 3;
    local edges = join([string("D", i, "->S", i, " D", i, "->S", i + 1) for i in 1:k], " ");
    local net = dag(edges, rng=MersenneTwister(49));
    local symptoms = [string("S", j) for j in 1:(k + 1)];
    # (a) D1 is independent of S4, as in the authors' answer, also in the numbers
    @test d_separated(net, "D1", "S4");
    @test close_to(enumeration_ask("D1", Dict("S4"=>T), net)[T], enumeration_ask("D1", Dict(), net)[T]);
    # (b) P(s1, -s2 | D1) = P(s1 | D1) sum_d2 P(d2) P(-s2 | D1, d2), as in the authors' answer
    local P = joint(net);
    for d1 in TF
        local lhs = prob(P, Dict("S1"=>T, "S2"=>F, "D1"=>d1)) / prob(P, Dict("D1"=>d1));
        local s1 = probability(variable_node(net, "S1"), T, Dict("D1"=>d1));
        local rhs = s1 * sum(probability(variable_node(net, "D2"), d2, Dict()) * probability(variable_node(net, "S2"), F, Dict("D1"=>d1, "D2"=>d2))
                            for d2 in TF);
        @test close_to(lhs, rhs);
    end
    # (d) with the symptoms observed, the blanket of a disease has at most two diseases
    for i in 1:k
        @test count(v -> !(v in symptoms), markov_blanket(net, string("D", i))) <= 2;
    end
    # (g) D1 is not independent of S3 given S1, S2: the expert is wrong
    @test !d_separated(net, "D1", "S3", ["S1", "S2"]);
end

const DOOR = [1=>"Z->X Z->Y X->Y", 2=>"Z->X X->Y U->Z U->Y", 3=>"Z->Y X->Y U->Z U->X", 4=>"Z->X Z->A X->A A->Y",
            5=>"Z->X X->A A->Y U->Z U->A", 6=>"Z->A X->A A->Y U->Z U->X", 7=>"X->Y U->Z V->Z U->X V->Y", 8=>"Z->Y X->Y",
            9=>"Z->X X->Y", 10=>"Z->X X->Y U->X U->Y", 11=>"Z->Y X->Z", 12=>"A->Z X->A A->Y", 13=>"Z->A X->A A->Y",
            14=>"X->Z X->Y", 15=>"X->Z Z->A X->Y U->A U->Y", 16=>"X->Z X->Y U->Z U->Y", 17=>"X->Z Y->Z X->Y", 18=>"Y->Z X->Y"];

@testset "ch4e13_ex52" begin
    # 4e/13/DOOR
    local rng = MersenneTwister(52);
    for (g, edges) in DOOR
        # the back-door graph: the arrows out of X removed
        local back_door = join([e for e in split(edges) if !startswith(e, "X->")], " ");
        local net = dag(back_door, "X Y Z", rng=rng);
        local P = joint(net);
        # d-separation of X and Y, with and without Z, agrees with the numbers
        for Z in (String[], ["Z"])
            @test d_separated(net, "X", "Y", Z) == independent(P, "X", "Y", Z);
        end
    end
end
