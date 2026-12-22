# Each run_*_tests.jl defines its own globals, so each one runs in a fresh
# Julia process; the datasets are read from ./aima-data, a link to the
# aima-data submodule at the root of the repository.

const TESTS = ["agent", "search", "util", "game", "game_theory", "csp", "logic",
               "planning", "probability", "probabilistic_programming", "mdp",
               "learning", "deep_learning", "kl", "rl", "nlp", "text", "perception",
               "exercises_ch02", "exercises_ch03", "exercises_ch04", "exercises_ch05",
               "exercises_ch06", "exercises_ch07", "exercises_ch08", "exercises_ch09",
               "exercises_ch10", "exercises_ch11", "exercises_ch12", "exercises_ch13",
               "exercises_ch14", "exercises_ch15", "exercises_ch16", "exercises_ch17",
               "exercises_ch18", "exercises_ch19", "exercises_ch20", "exercises_ch21",
               "exercises_ch22", "exercises_ch23", "exercises_ch24", "exercises_ch25",
               "exercises_ch4e5", "exercises_ch4e6", "exercises_ch4e7", "exercises_ch4e12",
               "exercises_ch4e13", "exercises_ch4e14", "exercises_ch4e16", "exercises_ch4e17",
               "exercises_ch4e18", "exercises_ch4e20", "exercises_ch4e23"];

const CI = get(ENV, "GITHUB_ACTIONS", "") == "true";

failed = String[];
for t in (isempty(ARGS) ? TESTS : ARGS)
    CI ? println("::group::", t) : println("Testing ", t);
    flush(stdout);
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --color=yes run_$(t)_tests.jl`;
    success(pipeline(Cmd(cmd; dir=@__DIR__); stdout=stdout, stderr=stderr)) || push!(failed, t);
    CI && (println("::endgroup::"); flush(stdout));
end
isempty(failed) || error("failed: ", join(failed, " "));
