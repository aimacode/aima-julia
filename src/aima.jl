module aima;

include("../utils.jl");

using .utils;

AIMAJULIA_DIRECTORY = dirname(@__DIR__);

include("../logic.jl");

include("../agents.jl");

include("../search.jl");

include("../games.jl");

include("../game_theory.jl");

include("../csp.jl");

include("../planning.jl");

include("../probability.jl");

include("../probabilistic_programming.jl");

include("../mdp.jl");

include("../learning.jl");

include("../deep_learning.jl");

include("../kl.jl");

include("../rl.jl");

include("../nlp.jl");

include("../text.jl");

include("../perception.jl");

end;