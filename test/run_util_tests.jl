using Test;

using aima;

using aima.utils;

# The following util functions' tests are from the aima-python utils.py doctest

na = [1, 8, 2, 7, 5, 6, -99, 99, 4, 3, 0];

function qtest(qf::DataType; order::Union{Bool, Base.Order.Ordering}=false, f::Union{Nothing, Function, MemoizedFunction}=nothing)
	if (!(qf <: PQueue))
		q = qf();
		extend!(q, na);
		for num in na
			@test num in q;
		end
		@test !(42 in q);
		return [pop!(q) for i in range(1, stop=length(q))];
	else
		if (order == false)
			q = qf();
		else
			q = qf(order=order);
		end
		if (!(typeof(f) <: Nothing))
			extend!(q, na, f);
		else
			extend!(q, na, (function(item) return item; end));
		end
		for num in na
			@test num in [getindex(x, 2) for x in collect(q)];
		end
		@test !(42 in [getindex(x, 2) for x in collect(q)]);
		return [pop!(q) for i in range(1, stop=length(q))];
	end
end

@test qtest(Stack) == [0, 3, 4, 99, -99, 6, 5, 7, 2, 8, 1];

@test qtest(FIFOQueue) == [1, 8, 2, 7, 5, 6, -99, 99, 4, 3, 0];

@test qtest(PQueue) == [-99, 0, 1, 2, 3, 4, 5, 6, 7, 8, 99];

@test qtest(PQueue, order=Base.Order.Reverse) == [99, 8, 7, 6, 5, 4, 3, 2, 1, 0, -99];

@test qtest(PQueue, f=abs) == [0, 1, 2, 3, 4, 5, 6, 7, 8, -99, 99];

@test qtest(PQueue, order=Base.Order.Reverse, f=abs) == [99, -99, 8, 7, 6, 5, 4, 3, 2, 1, 0];

mabs = MemoizedFunction(abs);		#memoize abs()

@test qtest(PQueue, f=mabs) == [0, 1, 2, 3, 4, 5, 6, 7, 8, -99, 99];

@test qtest(PQueue, order=Base.Order.Reverse, f=mabs) == [99, -99, 8, 7, 6, 5, 4, 3, 2, 1, 0];

@test weighted_sample_with_replacement([], [], 0) == [];

@test weighted_sample_with_replacement("a", [3], 2) == ['a', 'a'];

@test weighted_sample_with_replacement("ab", [0, 3], 3) == ['b', 'b', 'b'];

@test count(isfunction, [42, nothing, max, min]) == 2;

@test findfirst(isfunction, [3, min, max]) == 2;

@test findfirst(isfunction, [1, 2, 3]) === nothing;

@test normalize_probability_distribution([1, 2, 1]) == [0.25, 0.5, 0.25];


@test collect(Iterators.take(powers_of_2(), 6)) == [1, 2, 4, 8, 16, 32];

# edge cases

# the empty queues
@test isempty(Stack()) && isempty(FIFOQueue()) && isempty(PQueue());

# a single item is popped and leaves the queue empty
let q = FIFOQueue()
    push!(q, 1);
    @test pop!(q) == 1 && isempty(q);
end

# equal priorities are popped in the order they were pushed
let q = PQueue()
    extend!(q, ["a", "b", "c"], (item -> 0));
    @test [pop!(q) for i in 1:3] == ["a", "b", "c"];
end

@test normalize_probability_distribution([5]) == [1.0];

@test argmin([7], abs) == 7 && argmax([7], abs) == 7;

# POWERS-OF-2: taking no elements gives none, the first three are 1, 2 and 4, and the sequence goes
# on past the range of an Int64 without overflowing
@test isempty(collect(Iterators.take(powers_of_2(), 0))) && collect(Iterators.take(powers_of_2(), 3)) == [1, 2, 4];
@test collect(Iterators.take(powers_of_2(), 70))[end] == big(2)^69 && collect(Iterators.take(powers_of_2(), 70))[end] > typemax(Int64);
