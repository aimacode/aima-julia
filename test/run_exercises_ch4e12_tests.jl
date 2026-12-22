using Test;

using Random;

using aima;

# Exercises new in the 4th edition, chapter 12 (Quantifying Uncertainty), by the ids of
# aima-exercises

const T, F = true, false;
const TF = (T, F);

function joint(variables, table)
    local P = JointProbabilityDistribution(collect(variables));
    for (values, p) in table
        P[values] = p;
    end
    return P;
end

# the tuples of n booleans, the last one changing fastest
boolean_tuples(n) = vec([reverse(t) for t in Iterators.product(ntuple(_ -> TF, n)...)]);

events(variables) = [Dict(zip(variables, values)) for values in boolean_tuples(length(variables))];

# A joint over boolean variables, the normalized product of a random positive factor for each scope
# (one scope with all the variables, i.e., a generic joint, by default).
function random_joint(variables, rng; scopes=nothing)
    scopes = (scopes === nothing) ? [variables] : scopes;
    local factors = [Dict(v=>0.1 + 0.9 * rand(rng) for v in boolean_tuples(length(s))) for s in scopes];
    local table = Dict();
    for values in boolean_tuples(length(variables))
        local event = Dict(zip(variables, values));
        table[values] = prod(f[Tuple(event[v] for v in s)] for (f, s) in zip(factors, scopes));
    end
    local total = sum(values(table));
    return joint(variables, Dict(k=>v / total for (k, v) in table));
end

# the joint of a BayesianNetwork
net_joint(net) = joint(net.variables, Dict(Tuple(e[v] for v in net.variables)=>prod(probability(n, e[n.variable], e) for n in net.nodes)
                                        for e in events(net.variables)));

# the joint of a BayesianNetwork with the given (variable, parents) and random CPTs
random_net_joint(spec, rng) =
    net_joint(BayesianNetwork([(X, parents, Dict(v=>0.1 + 0.8 * rand(rng) for v in boolean_tuples(length(split(parents)))))
                                for (X, parents) in spec]));

# P(event) for a partial event, by summing out the other variables
prob(P, event) = enumerate_joint([v for v in P.variables if !haskey(event, v)], Dict{Any, Any}(event), P);

cond(P, event, given) = prob(P, merge(event, given)) / prob(P, given);

# whether lhs(e) = rhs(e) for every complete event e of P
holds(P, lhs, rhs) = all(isapprox(lhs(e), rhs(e), rtol=1e-9) for e in events(P.variables));

# whether X and Y are independent given every value of the variables in Z, by is_independent on the
# slices of the joint
function independent_given(P, X, Y, Z)
    for z in events(Z)
        local S = JointProbabilityDistribution([X, Y]);
        for (x, y) in boolean_tuples(2)
            S[(x, y)] = cond(P, Dict(X=>x, Y=>y), z);
        end
        is_independent([X, Y], S) || return false;
    end
    return true;
end

@testset "ch4e12_ex4" begin
    # 4e/12/UXYI
    local found = [];
    for k in 0:20
        local a = k // 100;
        local b = 1 // 5 - a;   # the table sums to 1
        local P = joint(["X", "Y"], Dict((T, T)=>3 // 5, (T, F)=>1 // 5, (F, T)=>a, (F, F)=>b));
        if (is_independent(["X", "Y"], P, epsilon=0.0))
            push!(found, P);
        end
    end
    @test length(found) == 1;
    local P = found[1];
    @test sum(values(P.probabilities)) == 1;
    @test enumerate_joint_ask("X", Dict("Y"=>T), P)[T] == enumerate_joint_ask("X", Dict(), P)[T];
end

@testset "ch4e12_ex5" begin
    # 4e/12/UXYS
    local given = Dict((1, 1)=>1 // 4, (1, 2)=>1 // 16, (2, 1)=>1 // 6, (2, 2)=>1 // 24);
    local x3 = 1 // 6;
    local ratio = given[(1, 1)] / given[(2, 1)];    # P(X=1) / P(X=2)
    local x2 = (1 - x3) / (ratio + 1);
    local PX = Dict(1=>ratio * x2, 2=>x2, 3=>x3);
    local PY = Dict(1=>given[(1, 1)] / PX[1], 2=>given[(1, 2)] / PX[1]);
    PY[3] = 1 - PY[1] - PY[2];
    # as in the authors' answer
    @test PX == Dict(1=>1 // 2, 2=>1 // 3, 3=>1 // 6);
    @test PY == Dict(1=>1 // 2, 2=>1 // 8, 3=>3 // 8);
    local P = joint(["X", "Y"], Dict((x, y)=>PX[x] * PY[y] for x in keys(PX) for y in keys(PY)));
    @test all(P[k] == v for (k, v) in given);
    @test is_independent(["X", "Y"], P, epsilon=0.0);
    @test [P[(1, 3)], P[(2, 3)], P[(3, 1)], P[(3, 2)], P[(3, 3)]] == [3 // 16, 1 // 8, 1 // 12, 1 // 48, 1 // 16];
end

@testset "ch4e12_ex6" begin
    # 4e/12/UAIB
    local grid = [k // 100 for k in 0:100];
    # (a) A and B independent, the table summing to 1
    local found = [];
    for x in grid
        local y = 3 // 5 - x;
        local P = joint(["A", "B"], Dict((0, 0)=>1 // 10, (0, 1)=>3 // 10, (1, 0)=>x, (1, 1)=>y));
        if (y >= 0 && is_independent(["A", "B"], P, epsilon=0.0))
            push!(found, P);
        end
    end
    @test length(found) == 1 && sum(values(found[1].probabilities)) == 1;
    # (b) B and C independent given A, the table summing to 1: x fixes the slice A = 0, and then y
    # (with z = what is left) the slice A = 1
    local known = Dict((0, 0, 0)=>1 // 100, (0, 0, 1)=>2 // 100, (0, 1, 0)=>3 // 100, (1, 0, 0)=>1 // 100, (1, 0, 1)=>1 // 10);
    local function independent_slice(cells)
        local S = JointProbabilityDistribution(["B", "C"]);
        for ((b, c), p) in cells
            S[(b, c)] = p;
        end
        return all(p > 0 for p in values(cells)) && is_independent(["B", "C"], S, epsilon=0.0);
    end
    local xs = [x for x in grid if independent_slice(Dict((0, 0)=>known[(0, 0, 0)], (0, 1)=>known[(0, 0, 1)],
                                                        (1, 0)=>known[(0, 1, 0)], (1, 1)=>x))];
    @test length(xs) == 1;
    local left = 1 - sum(values(known)) - xs[1];
    local ys = [y for y in grid if independent_slice(Dict((0, 0)=>known[(1, 0, 0)], (0, 1)=>known[(1, 0, 1)],
                                                        (1, 0)=>y, (1, 1)=>left - y))];
    @test length(ys) == 1;
    local P = joint(["A", "B", "C"], merge(known, Dict((0, 1, 1)=>xs[1], (1, 1, 0)=>ys[1], (1, 1, 1)=>left - ys[1])));
    @test sum(values(P.probabilities)) == 1;
    @test independent_given(P, "B", "C", ["A"]);
end

@testset "ch4e12_ex7" begin
    # 4e/12/UTAB
    local pa, pb, pc, pd = 0.8, Dict(T=>0.9, F=>0.6), Dict(T=>0.8, F=>0.8), Dict(T=>0.25, F=>0.5);
    local chain = BayesianNetwork([("A", "", pa), ("B", "A", pb), ("C", "B", pc), ("D", "C", pd)]);
    local P = net_joint(chain);
    # (a), (b) the chain rule and the sum over A, by enumeration, match the joint
    @test isapprox(prob(P, Dict("A"=>T, "B"=>F)), enumeration_ask("A", Dict(), chain)[T] * enumeration_ask("B", Dict("A"=>T), chain)[F]);
    @test isapprox(prob(P, Dict("B"=>T)), enumeration_ask("B", Dict(), chain)[T]);
    # (d) with the independences of the chain, the joint is the product of the CPTs
    local e = Dict("A"=>T, "B"=>F, "C"=>T, "D"=>T);
    @test isapprox(prob(P, e), prod(probability(n, v, e) for (n, v) in zip(chain.nodes, (T, F, T, T))));
    for e in (Dict(), Dict("D"=>T), Dict("A"=>T, "D"=>F))
        @test all(isapprox(enumeration_ask("C", e, chain)[v], elimination_ask("C", e, chain)[v]) for v in TF);
    end
end

@testset "ch4e12_ex8" begin
    # 4e/12/UTFA
    local rng = MersenneTwister(8);
    local P = random_joint(["A", "B", "C"], rng);
    local p(names...) = e -> prob(P, Dict(n=>e[n] for n in names));
    local c(names, given) = e -> cond(P, Dict(n=>e[n] for n in names), Dict(n=>e[n] for n in given));
    local times(fs...) = e -> prod(f(e) for f in fs);
    local ABC = p("A", "B", "C");
    local identities = Dict(
        "i"=>(p("A", "B"), times(p("A"), p("B"))),
        "ii"=>(c(["A"], ["B"]), times(p("A"), p("B"))),
        "iii"=>(p("A", "B"), e -> p("A")(e) * p("B")(e) - c(["A"], ["B"])(e)),
        "iv"=>(ABC, times(c(["A"], ["B", "C"]), c(["B"], ["C"]), p("C"))),
        "v"=>(ABC, times(c(["C"], ["A", "B"]), p("A"), p("B"))),
        "vi"=>(ABC, times(c(["A"], ["B"]), c(["B"], ["C"]), p("C"))),
        "vii"=>(ABC, times(c(["A"], ["B", "C"]), c(["B"], ["A", "C"]), c(["C"], ["A", "B"]))),
        "viii"=>(ABC, times(c(["C", "B"], ["A"]), p("A"))),
        "ix"=>(ABC, times(c(["C"], ["A", "B"]), p("A", "B"))),
        "x"=>(p("A", "B"), e -> sum(cond(P, Dict("A"=>e["A"]), Dict("B"=>e["B"], "C"=>v)) * cond(P, Dict("B"=>e["B"]), Dict("C"=>v)) *
                                    prob(P, Dict("C"=>v)) for v in TF)));
    # as in the authors' answer
    @test sort([k for (k, (l, r)) in identities if holds(P, l, r)]) == ["iv", "ix", "viii", "x"];
    # (vii): the product is P(A,B,C)^3 / (P(A,B) P(A,C) P(B,C)); the authors' answer writes
    # 3 P(A,B,C) in the numerator
    @test holds(P, identities["vii"][2], e -> ABC(e)^3 / (p("A", "B")(e) * p("A", "C")(e) * p("B", "C")(e)));
    # (xi) true, as in the authors' answer; (xii) and (xiii) are true as well (the authors' answer
    # says false): Y independent of (X, Z), or all three independent, gives X independent of Y
    # given Z
    for scopes in ([["X", "Z"], ["Y", "Z"]], [["X", "Z"], ["Y"]], [["X"], ["Y"], ["Z"]])
        local Q = random_joint(["X", "Y", "Z"], rng, scopes=scopes);
        @test independent_given(Q, "X", "Y", ["Z"]);
    end
    @test !independent_given(random_joint(["X", "Y", "Z"], rng), "X", "Y", ["Z"]);
end

@testset "ch4e12_ex9" begin
    # 4e/12/UABC
    local rng = MersenneTwister(9);
    # the distributions of (a), (b) and (e) built from factors satisfy their assumptions, which
    # is_independent recognizes, and a generic joint does not
    local a = random_joint(["A", "B", "C"], rng, scopes=[["A"], ["B", "C"]]);
    @test independent_given(a, "A", "B", ["C"]);
    @test is_independent(["A", "C"], joint(["A", "C"], Dict((x, z)=>prob(a, Dict("A"=>x, "C"=>z)) for (x, z) in boolean_tuples(2))));
    local b = random_joint(["A", "B", "C"], rng, scopes=[["A", "C"], ["B", "C"]]);
    @test independent_given(b, "A", "B", ["C"]);
    local generic = random_joint(["A", "B", "C"], rng);
    @test !independent_given(generic, "A", "B", ["C"]);
    @test !independent_given(generic, "A", "B", String[]);
    # every conditional distribution of the generic joint sums to 1 over its own variable
    for given in events(["B", "C"])
        @test isapprox(sum(cond(generic, Dict("A"=>v), given) for v in TF), 1);
    end
end

@testset "ch4e12_ex10" begin
    # 4e/12/UEQV
    local rng = MersenneTwister(10);
    local P = random_joint(["A", "B", "C"], rng);
    local p(event, given=Dict()) = cond(P, event, given);
    # (b) P(B | A, C) from P(A), P(B | A), P(C | A, B), as in the authors' answer
    local function b(e)
        local term(v) = p(Dict("A"=>e["A"])) * p(Dict("B"=>v), Dict("A"=>e["A"])) * p(Dict("C"=>e["C"]), Dict("A"=>e["A"], "B"=>v));
        return term(e["B"]) / sum(term(v) for v in TF);
    end
    @test holds(P, e -> p(Dict("B"=>e["B"]), Dict("A"=>e["A"], "C"=>e["C"])), b);
    # (c) with A and B independent, P(C) = sum_a P(a | B) P(C | a), as in the authors' answer
    local Q = random_net_joint([("A", ""), ("B", ""), ("C", "A B")], rng);
    @test holds(Q, e -> prob(Q, Dict("C"=>e["C"])),
                e -> sum(cond(Q, Dict("A"=>v), Dict("B"=>e["B"])) * cond(Q, Dict("C"=>e["C"]), Dict("A"=>v)) for v in TF));
end

@testset "ch4e12_ex11" begin
    # 4e/12/USRV
    local rng = MersenneTwister(11);
    # distributions with the independences of a chain, a fork and a collider: is_independent tells
    # which of them hold, and none holds on a generic joint
    local chain = random_joint(["A", "B", "C"], rng, scopes=[["A", "B"], ["B", "C"]]);
    local collider = random_net_joint([("A", ""), ("C", ""), ("B", "A C")], rng);
    local generic = random_joint(["A", "B", "C"], rng);
    @test independent_given(chain, "A", "C", ["B"]);
    @test !independent_given(chain, "A", "C", String[]);
    @test independent_given(collider, "A", "C", String[]);
    @test !independent_given(collider, "A", "C", ["B"]);
    @test !independent_given(generic, "A", "C", ["B"]);
    @test !independent_given(generic, "A", "C", String[]);
end

@testset "ch4e12_ex12" begin
    # 4e/12/USPT
    local rng = MersenneTwister(12);
    local P = random_joint(["A", "B", "C", "D"], rng);
    local p(event, given=Dict()) = cond(P, event, given);
    # (i) P(b | D), (ii) P(A), (iii) P(A | D), as in the authors' answer
    @test holds(P, e -> sum(p(Dict("A"=>a), Dict("D"=>e["D"])) * p(Dict("B"=>e["B"]), Dict("A"=>a, "D"=>e["D"])) for a in TF),
                e -> p(Dict("B"=>e["B"]), Dict("D"=>e["D"])));
    @test holds(P, e -> sum(p(Dict("A"=>e["A"])) * p(Dict("B"=>b), Dict("A"=>e["A"])) * p(Dict("C"=>c), Dict("A"=>e["A"], "B"=>b)) *
                            p(Dict("D"=>d), Dict("A"=>e["A"], "B"=>b, "C"=>c)) for (b, c, d) in boolean_tuples(3)),
                e -> p(Dict("A"=>e["A"])));
    local function ratio(e)
        local num(a) = sum(p(Dict("A"=>a), Dict("B"=>b, "D"=>e["D"])) * p(Dict("B"=>b), Dict("D"=>e["D"])) * p(Dict("D"=>e["D"]))
                            for b in TF);
        return num(e["A"]) / sum(num(a) for a in TF);
    end
    @test holds(P, ratio, e -> p(Dict("A"=>e["A"]), Dict("D"=>e["D"])));
end

@testset "ch4e12_ex13" begin
    # 4e/12/UFPM
    # (a) Friendly -> Night
    local friendly, night = 0.75, Dict(T=>1 - 0.9, F=>1.0);
    local net = BayesianNetwork([("Friendly", "", friendly), ("Night", "Friendly", night)]);
    local posterior = enumeration_ask("Friendly", Dict("Night"=>T), net);
    @test isapprox(posterior[T], elimination_ask("Friendly", Dict("Night"=>T), net)[T]);
    @test isapprox(posterior[T] + posterior[F], 1);
    # (b) Attic -> Fuzzy: the P(fuzzy | basement) that gives P(fuzzy) = 0.8, by search
    local found = [];
    for k in 0:100
        local net = BayesianNetwork([("Attic", "", 0.5), ("Fuzzy", "Attic", Dict(T=>1.0, F=>k / 100))]);
        if (isapprox(enumeration_ask("Fuzzy", Dict(), net)[T], 0.8))
            push!(found, net);
        end
    end
    @test length(found) == 1;
    @test isapprox(enumeration_ask("Fuzzy", Dict("Attic"=>T), found[1])[T], 1);
end

@testset "ch4e12_ex14" begin
    # 4e/12/UBRV2
    local x = (3 // 4 - 1 * 1 // 2) / (1 // 2);
    @test x == 1 // 2;      # as in the authors' answer
    local net = BayesianNetwork([("A", "", 0.5), ("B", "A", Dict(T=>1.0, F=>Float64(x)))]);
    @test isapprox(enumeration_ask("B", Dict(), net)[T], 0.75);
end

@testset "ch4e12_ex15" begin
    # 4e/12/UHHT
    local heads = Dict(1=>0.5, 2=>0.25, 3=>0.75);
    local flips = [(string("Flip", i), "Coin", ["H", "T"], Dict(c=>[h, 1 - h] for (c, h) in heads)) for i in 1:3];
    local net = DiscreteBayesianNetwork(vcat([("Coin", "", [1, 2, 3], Dict(()=>fill(1 / 3, 3)))], flips));
    local evidence = Dict("Flip1"=>"H", "Flip2"=>"H", "Flip3"=>"T");
    local posterior = enumeration_ask("Coin", evidence, net);
    @test isapprox(posterior[3], 9 / 20);   # as in the authors' answer
    @test isapprox(elimination_ask("Coin", evidence, net)[3], 9 / 20);
end

fishing() = DiscreteBayesianNetwork([
    ("F", "", [T, F], Dict(()=>Dict(T=>0.1, F=>0.9))),
    ("W", "F", [T, F], Dict(T=>Dict(T=>0.2, F=>0.8), F=>Dict(T=>0.5, F=>0.5))),
    ("C", "F", ["none", "some", "lots"], Dict(T=>[0.3, 0.4, 0.3], F=>[0.7, 0.2, 0.1])),
    ("R", "F", [T, F], Dict(T=>Dict(T=>0.1, F=>0.9), F=>Dict(T=>0.4, F=>0.6)))]);

@testset "ch4e12_ex17" begin
    # 4e/12/FISH
    local net = fishing();
    local good_day(r, c, w) = enumeration_ask("F", Dict("R"=>r, "C"=>c, "W"=>w), net)[T];
    # (i) and (ii) as in the authors' answer, which rounds them to .005 and .4
    @test round(good_day(T, "none", T), digits=4) == 0.0047;
    @test round(good_day(F, "lots", F), digits=4) == 0.4444;
    # (iii) the authors' answer gives .04, taking P(R = true | F = false) = .9 for .4
    @test round(good_day(T, "some", F), digits=4) == 0.0816;
    # (b) P(R) and P(R | C, W) as sums over F, as in the authors' answer
    local pf = Dict(T=>0.1, F=>0.9);
    local pr = Dict(T=>0.1, F=>0.4);
    @test isapprox(enumeration_ask("R", Dict(), net)[T], sum(pr[f] * pf[f] for f in TF));
    local pc = Dict(T=>0.4, F=>0.2);
    local pw = Dict(T=>0.8, F=>0.5);    # P(W = false | F)
    @test isapprox(enumeration_ask("R", Dict("C"=>"some", "W"=>F), net)[T],
                    sum(pf[f] * pr[f] * pc[f] * pw[f] for f in TF) / sum(pf[f] * pc[f] * pw[f] for f in TF));
end
