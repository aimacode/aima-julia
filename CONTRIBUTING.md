# How to contribute to aima-julia

1. Pick an [open issue](https://github.com/aimacode/aima-julia/issues), or a row of the [index of algorithms](README.md#index-of-algorithms) whose Code or Tests cell is missing.
2. The pseudocode of every algorithm of the book is in [aima-pseudocode](https://github.com/aimacode/aima-pseudocode); follow it, and the style of the surrounding code (the `.jl` files of the package `aima`).
3. Fork the repository, add the code and a test of it in `test/run_<module>_tests.jl`, run the tests with `julia --project -e 'using Pkg; Pkg.test()'` (after `git submodule update --init` and `ln -s ../aima-data test/aima-data` for the data of aima-data), and open a pull request (one change per pull request).

## Writing and Running Tests

The tests avoid the `@testset` macro for greater modularity: each `test/run_<module>_tests.jl` runs in its own Julia process, and `Pkg.test(test_args=["<module>"])` runs only the tests of one module. A test should call the function it tests and check a result that would be wrong if the algorithm were wrong (an example of the book, a small instance checked by hand, or a property). Tests of randomized algorithms take a seeded `MersenneTwister` where the code accepts one, or check their results within a margin.

## RandomDevice()

Avoid using `RandomDevice()`. Use `aima.RandomDeviceInstance` (`RandomDeviceInstance` within the `aima` module) instead: multiple `RandomDevice()` calls cause errors on some operating systems when opening multiple concurrent file descriptors to `/dev/urandom` or `/dev/random`.

## Porting to Julia from Python

- Use comprehensions when possible, and `Iterators` for Python generator expressions (collecting the items if required).
- When writing functions, type-assert the arguments (except for functions like `getindex()` of a `Dict`), and the fields of the type definitions.
- Julia has native matrices: avoid arrays of arrays unless required.
- Division between 2 real numbers results in a float.

## Jupyter Notebooks

The IJulia notebooks (`.ipynb` files) showcase the algorithms of the book, as short tutorials on what the algorithms do, how they are implemented and how to use them ([installing Jupyter](https://jupyter.org/install)). You can proofread them, add examples and visualizations, or add sections for the algorithms not yet covered: an overview of the algorithm with its pseudocode, then the implementation, then examples.

# Style Guide

- The code should correspond directly to the pseudocode in the book; when possible this will be almost one-to-one, just allowing for the syntactic differences between Julia and pseudocode, and for different library functions.
- Don't make a function more complicated than the pseudocode in the book, even if the complication would add a nice feature or an efficiency gain. Instead, remain faithful to the pseudocode, and if you must, add a new function (not in the book) with the added feature.
- Functional programming (functions with no side effects) is used in many cases, but not exclusively; let the book's pseudocode be the guide.

Beyond the above rules, we use the [Julia Style Guide](https://docs.julialang.org/en/v1/manual/style-guide/), with a few minor exceptions:

- One line comments start with a space after the # sign.
- Use 4 spaces instead of tabs.
- Docstrings say what each argument does; the name of the argument is usually enough.
- Not all constants have to be uppercase.
- Parenthesize expressions consisting of multiple subexpressions to avoid confusion.

# Reporting Issues

- Under which version of Julia does this happen?
- Provide an example of the issue occurring.
- Is anybody working on this?

# Patch Rules

- Ensure that the patch works on the Julia versions of the CI (the long-term support release and the latest one).
- Include tests if your patch is supposed to solve a bug, and explain clearly under which circumstances the bug happens. Make sure the test fails without your patch.
- Follow the style guidelines described above.
