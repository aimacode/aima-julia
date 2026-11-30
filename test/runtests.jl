# Each run_*_tests.jl defines its own globals, so each one runs in a fresh
# Julia process; the datasets are read from ./aima-data, a link to the
# aima-data submodule at the root of the repository. Pkg.test forces
# --check-bounds=yes, which changes the floating-point results compared
# exactly in run_learning_tests.jl, so the files run with the default.

const TESTS = ["agent", "search", "util", "game", "game_theory", "csp", "logic",
               "planning", "probability", "probabilistic_programming", "mdp",
               "learning", "deep_learning", "kl", "rl", "nlp", "text"];

const CI = get(ENV, "GITHUB_ACTIONS", "") == "true";

failed = String[];
for t in (isempty(ARGS) ? TESTS : ARGS)
    CI ? println("::group::", t) : println("Testing ", t);
    flush(stdout);
    cmd = `$(Base.julia_cmd()) --check-bounds=auto --project=$(Base.active_project()) --color=yes run_$(t)_tests.jl`;
    success(pipeline(Cmd(cmd; dir=@__DIR__); stdout=stdout, stderr=stderr)) || push!(failed, t);
    CI && (println("::endgroup::"); flush(stdout));
end
isempty(failed) || error("failed: ", join(failed, " "));
