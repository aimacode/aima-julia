# aima-julia [![tests](https://github.com/aimacode/aima-julia/actions/workflows/tests.yml/badge.svg)](https://github.com/aimacode/aima-julia/actions/workflows/tests.yml) [![license](https://img.shields.io/github/license/aimacode/aima-julia)](LICENSE)

Julia code for the book *[Artificial Intelligence: A Modern Approach](https://aima.cs.berkeley.edu)*.

## Installation

The code runs on Julia 1.10 (LTS) and later, and the CI runs the tests on the LTS and on the latest release. The package `aima` reads the datasets of the [`aima-data`](https://github.com/aimacode/aima-data) submodule when it is loaded, so it is installed from a clone that includes the submodule (`Pkg.add(url=...)` does not work, since Pkg cannot check out a repository with a submodule):

```
git clone --recurse-submodules https://github.com/aimacode/aima-julia.git
julia -e 'using Pkg; Pkg.develop(path="aima-julia")'
julia -e 'using aima'
```

In an existing clone, `git submodule update --init` fetches the datasets. The tests read the datasets from `test/aima-data`, a link to the submodule; from the root of the clone, `Pkg.test` runs them all and `julia --project test/runtests.jl search` runs a single file:

```
ln -s ../aima-data test/aima-data
julia --project -e 'using Pkg; Pkg.test()'
```

### Notebooks

The Jupyter (IJulia) notebooks [`kl.ipynb`](kl.ipynb), [`nlp_apps.ipynb`](nlp_apps.ipynb), [`planning.ipynb`](planning.ipynb), [`probability.ipynb`](probability.ipynb) and [`text.ipynb`](text.ipynb) explain and demonstrate the code; each starts with `include("src/aima.jl")` and runs from the root of the repository.

## Index of algorithms

One row per algorithm, in the order of the book, with the same rows in every [aimacode](https://github.com/aimacode) repository. Figure is the figure of the 4th edition, or "(3e)" after the figure of an algorithm whose pseudocode is only in the 3rd edition; § gives the section of the 4th edition for an algorithm described in the text, and — marks an algorithm that is not in the book. The names link to the pseudocode in [aima-pseudocode](https://github.com/aimacode/aima-pseudocode).

| Figure | Name (in 4th edition) | Code | Tests |
|:------:|:----------------------|:-----|:------|
| 2.7 | [TABLE-DRIVEN-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Table-Driven-Agent.md) | [`TableDrivenAgentProgram`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| 2.8 | [REFLEX-VACUUM-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Reflex-Vacuum-Agent.md) | [`ReflexVacuumAgent`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| 2.10 | [SIMPLE-REFLEX-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Simple-Reflex-Agent.md) | [`SimpleReflexAgentProgram`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| 2.12 | [MODEL-BASED-REFLEX-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Model-Based-Reflex-Agent.md) | [`ModelBasedReflexAgentProgram`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| §2.1 | Table-Driven-Vacuum-Agent | [`TableDrivenVacuumAgent`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| §2.4.2 | Random-Agent-Program | [`RandomAgentProgram`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| §2.4.2 | Random-Vacuum-Agent | [`RandomVacuumAgent`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| §2.4.3 | Model-Based-Vacuum-Agent | [`ModelBasedVacuumAgent`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| — | Environment-Simulator | [`run`](agents.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| 3.7 | [BEST-FIRST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Tree-Search-and-Graph-Search.md) | [`best_first_graph_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.9 | [BREADTH-FIRST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Breadth-First-Search.md) | [`breadth_first_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.9 | [UNIFORM-COST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Uniform-Cost-Search.md) | [`uniform_cost_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.12 | [DEPTH-LIMITED-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Depth-Limited-Search.md) | [`depth_limited_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.12 | [ITERATIVE-DEEPENING-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Iterative-Deepening-Search.md) | [`iterative_deepening_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.14 | [BIBF-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/BiBF-Search.md) | [`bidirectional_best_first_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.22 | [RECURSIVE-BEST-FIRST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Recursive-Best-First-Search.md) | [`recursive_best_first_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.1 (3e) | [SIMPLE-PROBLEM-SOLVING-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Simple-Problem-Solving-Agent.md) | [`SimpleProblemSolvingAgentProgram`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.7 (3e) | [TREE-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Tree-Search-and-Graph-Search.md) | [`tree_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.7 (3e) | [GRAPH-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Tree-Search-and-Graph-Search.md) | [`graph_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.1 | Romania | [`romania`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.2.1 | Eight-Puzzle | [`EightPuzzle`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.2.1 | N-Queens-Problem | [`NQueensProblem`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.2.2 | Traveling-Salesman-Problem | [`TravelingSalesman`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.4.3 | Depth-First-Search | [`depth_first_graph_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.4.5 | Bidirectional-Search | [`bidirectional_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.5.1 | Greedy-Best-First-Search | [`greedy_best_first_graph_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.5.2 | A\*-Search | [`astar_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.5.5 | [SMA\*](https://github.com/aimacode/aima-pseudocode/blob/master/md/SMA-Star.md) | [`sma_star_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.5.5 | Iterative-Deepening-A\*-Search | [`iterative_deepening_astar_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| — | Pour-Problem | [`PourProblem`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| — | Grid-Problem | [`GridProblem`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.2 | [HILL-CLIMBING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hill-Climbing.md) | [`hill_climbing`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.4 | [SIMULATED-ANNEALING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Simulated-Annealing.md) | [`simulated_annealing`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.7 | [GENETIC-ALGORITHM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Genetic-Algorithm.md) | [`genetic_algorithm`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.10 | [AND-OR-GRAPH-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/And-Or-Graph-Search.md) | [`and_or_graph_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.20 | [ONLINE-DFS-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Online-DFS-Agent.md) | [`OnlineDFSAgentProgram`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.23 | [LRTA\*-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/LRTAStar-Agent.md) | [`LRTAStarAgentProgram`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §4.1.1 | Stochastic-Hill-Climbing | [`stochastic_hill_climbing`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §4.1.1 | First-Choice-Hill-Climbing | [`first_choice_hill_climbing`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §4.1.1 | Random-Restart-Hill-Climbing | [`random_restart_hill_climbing`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §4.1.3 | Local-Beam-Search | [`local_beam_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §4.3.1 | Erratic-Vacuum-World | [`vacuum_world`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §4.5.1 | Online-Search-Problem | [`OnlineSearchProblem`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §4.5.3 | One-Dimensional-State-Space | [`one_dim_state_space`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| — | Peak-Finding-Problem | [`PeakFindingProblem`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 5.3 | [MINIMAX-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Minimax-Decision.md) | [`minimax_decision`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| 5.7 | [ALPHA-BETA-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Alpha-Beta-Search.md) | [`alphabeta_full_search`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| 5.11 | [MONTE-CARLO-TREE-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Monte-Carlo-Tree-Search.md) | [`monte_carlo_tree_search`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| §5.3.2 | Alpha-Beta-Cutoff-Search | [`alphabeta_search`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| §5.3.2 | Iterative-Deepening-Alpha-Beta | [`iterative_deepening_alphabeta_search`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| §5.5 | Expectiminimax | [`expectiminimax`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| — | Random-Player | [`random_player`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| — | Play-Game | [`play_game`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| — | Tic-Tac-Toe | [`TicTacToeGame`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| 6.3 | [AC-3](https://github.com/aimacode/aima-pseudocode/blob/master/md/AC-3.md) | [`AC3`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| 6.5 | [BACKTRACKING-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Backtracking-Search.md) | [`backtracking_search`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| 6.9 | [MIN-CONFLICTS](https://github.com/aimacode/aima-pseudocode/blob/master/md/Min-Conflicts.md) | [`min_conflicts`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| 6.11 | [TREE-CSP-SOLVER](https://github.com/aimacode/aima-pseudocode/blob/master/md/Tree-CSP-Solver.md) | [`tree_csp_solver`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| §6.1.1 | Map-Coloring-CSP | [`MapColoringCSP`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| §6.1.3 | Cryptarithmetic | [`two_two_four`](csp.jl), [`send_more_money`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| §6.2.6 | Sudoku | [`SudokuCSP`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| §6.3.1 | Variable-And-Value-Ordering | [`minimum_remaining_values`](csp.jl), [`least_constraining_values`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| §6.3.2 | Forward-Checking | [`forward_checking`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| §6.3.2 | Maintaining-Arc-Consistency | [`maintain_arc_consistency`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| §6.4 | N-Queens-CSP | [`NQueensCSP`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| §6 | Zebra | [`ZebraCSP`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | AC-3b | [`AC3b`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | AC-4 | [`AC4`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | Arc-Heuristics | [`no_arc_heuristic`](csp.jl), [`dom_j_up`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | N-ary-CSP | [`NaryCSP`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | GAC-Domain-Splitting | [`ACSolver`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | AC-Search-Solver | [`ACSearchSolver`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | GAC-Heuristics | [`no_heuristic`](csp.jl), [`sat_up`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | Crossword | [`Crossword`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | Kakuro | [`Kakuro`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| 7.1 | [KB-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/KB-Agent.md) | [`KnowledgeBaseAgentProgram`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.10 | [TT-ENTAILS](https://github.com/aimacode/aima-pseudocode/blob/master/md/TT-Entails.md) | [`tt_entails`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.13 | [PL-RESOLUTION](https://github.com/aimacode/aima-pseudocode/blob/master/md/PL-Resolution.md) | [`pl_resolution`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.15 | [PL-FC-ENTAILS?](https://github.com/aimacode/aima-pseudocode/blob/master/md/PL-FC-Entails.md) | [`pl_fc_entails`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.17 | [DPLL-SATISFIABLE?](https://github.com/aimacode/aima-pseudocode/blob/master/md/DPLL-Satisfiable.md) | [`dpll_satisfiable`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.18 | [WALKSAT](https://github.com/aimacode/aima-pseudocode/blob/master/md/WalkSAT.md) | [`walksat`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.20 | [HYBRID-WUMPUS-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hybrid-Wumpus-Agent.md) | [`HybridWumpusAgentProgram`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.22 | [SATPLAN](https://github.com/aimacode/aima-pseudocode/blob/master/md/SATPlan.md) | [`sat_plan`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| §7.5.2 | Convert-to-CNF | [`to_conjunctive_normal_form`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | DPLL-Branching-Heuristics | [`moms`](logic.jl), [`momsf`](logic.jl), [`posit`](logic.jl), [`zm`](logic.jl), [`dlis`](logic.jl), [`dlcs`](logic.jl), [`jw`](logic.jl), [`jw2`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | CDCL | [`cdcl_satisfiable`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | Restart-Strategies | [`no_restart`](logic.jl), [`luby`](logic.jl), [`glucose`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | Map-Coloring-SAT | [`MapColoringSAT`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| 9.1 | [UNIFY](https://github.com/aimacode/aima-pseudocode/blob/master/md/Unify.md) | [`unify`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 9.3 | [FOL-FC-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/FOL-FC-Ask.md) | [`fol_fc_ask`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 9.6 | [FOL-BC-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/FOL-BC-Ask.md) | [`fol_bc_ask`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 9.8 | [APPEND](https://github.com/aimacode/aima-pseudocode/blob/master/md/Append.md) | [`append`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| §9.1 | Subst | [`substitute`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| §9.5.1 | Convert-to-CNF-FOL | [`fol_to_conjunctive_normal_form`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| §9.5.2 | FOL-Resolution | [`fol_resolution`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| §9.5.5 | Demodulation | [`demodulate`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| §9.5.5 | Paramodulation | [`paramodulate`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| §9.5.6 | Subsumption | [`subsumes`](logic.jl), [`subsumption`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | Unify-MM | [`unify_mm`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 11.1 | [AIR-CARGO-TRANSPORT-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Air-Cargo-Transport-Problem.md) | [`air_cargo_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.2 | [SPARE-TIRE-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Spare-Tire-Problem.md) | [`spare_tire_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.4 | [BLOCKS-WORLD](https://github.com/aimacode/aima-pseudocode/blob/master/md/Blocks-World.md) | [`three_block_tower_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.7 | [REFINEMENT-HIGH-LEVEL-ACTIONS](https://github.com/aimacode/aima-pseudocode/blob/master/md/Refinement-High-Level-Actions.md) | [`refinements`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.8 | [HIERARCHICAL-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hierarchical-Search.md) | [`hierarchical_search`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.11 | [ANGELIC-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Angelic-Search.md) | [`angelic_search`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.13 | [JOB-SHOP-SCHEDULING-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Job-Shop-Scheduling-Problem.md) | [`job_shop_scheduling_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 10.7 (3e) | [HAVE-CAKE-AND-EAT-CAKE-TOO-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Have-Cake-And-Eat-Cake-Too.md) | [`have_cake_and_eat_cake_too_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 10.9 (3e) | [GRAPHPLAN](https://github.com/aimacode/aima-pseudocode/blob/master/md/GraphPlan.md) | [`graphplan`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| §11.1.3 | Three-Block-Tower | [`three_block_tower_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| §11.2.1 | Forward-State-Space-Search | [`ForwardPlan`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| §11.2.2 | Backward-State-Space-Search | [`BackwardPlan`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| §11.2.4 | Partial-Order-Planner | [`partial_order_planner`](planning.jl), [`PartialOrderPlan`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| §11.3 | Planning-Heuristics | [`ignore_delete_lists_heuristic`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| §11 | Planning-Graph | [`PlanningGraph`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| — | SATPlan-Planning | [`SATPlan`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| — | CSPlan | [`CSPlan`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| — | Linearize | [`linearize`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 12.1 | [DT-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/DT-Agent.md) | [`DecisionTheoreticAgentProgram`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §12.3 | Enumerate-Joint-Ask | [`enumerate_joint_ask`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.11 | [ENUMERATION-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/Enumeration-Ask.md) | [`enumeration_ask`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.13 | [ELIMINATION-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/Elimination-Ask.md) | [`elimination_ask`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.16 | [PRIOR-SAMPLE](https://github.com/aimacode/aima-pseudocode/blob/master/md/Prior-Sample.md) | [`prior_sample`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.17 | [REJECTION-SAMPLING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Rejection-Sampling.md) | [`rejection_sampling`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.18 | [LIKELIHOOD-WEIGHTING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Likelihood-Weighting.md) | [`likelihood_weighting`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.20 | [GIBBS-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/Gibbs-Ask.md) | [`gibbs_ask`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §13.2.3 | Hybrid-Bayesian-Network | [`ContinuousBayesianNetworkNode`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| — | Read-BIF | [`read_bif`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 14.4 | [FORWARD-BACKWARD](https://github.com/aimacode/aima-pseudocode/blob/master/md/Forward-Backward.md) | [`forward_backward`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 14.6 | [FIXED-LAG-SMOOTHING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Fixed-Lag-Smoothing.md) | [`fixed_lag_smoothing`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 14.17 | [PARTICLE-FILTERING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Particle-Filtering.md) | [`particle_filtering`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §14.2.3 | Viterbi | [`viterbi`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §14.4 | Kalman-Filter | [`kalman_filter`](probability.jl), [`KalmanFilter`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §14.5.3 | DBN-Unrolling | [`unroll`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 15.5 | [OUPM](https://github.com/aimacode/aima-pseudocode/blob/master/md/oupm.md) | [`generate_citation_world`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 15.6 | [NET-VISA](https://github.com/aimacode/aima-pseudocode/blob/master/md/net-visa.md) | [`generate_seismic_world`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 15.9 | [RADAR](https://github.com/aimacode/aima-pseudocode/blob/master/md/radar.md) | [`generate_radar_world`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 15.11 | [GENERATE-IMAGE](https://github.com/aimacode/aima-pseudocode/blob/master/md/generate-image.md) | [`generate_image`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 15.15 | [GENERATE-MARKOV-LETTERS](https://github.com/aimacode/aima-pseudocode/blob/master/md/generate-markov-letters.md) | [`generate_markov_letters`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 16.9 | [INFORMATION-GATHERING-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Information-Gathering-Agent.md) | [`InformationGatheringAgentProgram`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §16.5 | Decision-Network | [`DecisionNetwork`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 17.6 | [VALUE-ITERATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Value-Iteration.md) | [`value_iteration`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| 17.9 | [POLICY-ITERATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Policy-Iteration.md) | [`policy_iteration`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| 17.16 | [POMDP-VALUE-ITERATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/POMDP-Value-Iteration.md) | [`pomdp_value_iteration`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| §17.1 | Sequential-Decision-Environment | [`sequential_decision_environment`](mdp.jl), [`GridMarkovDecisionProcess`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| §17.2.2 | Policy-Evaluation | [`policy_evaluation`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| §17.5.2 | Dynamic-Decision-Network | [`pomdp_lookahead`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| 18.1 | [DOUBLES-TENNIS-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Doubles-Tennis-Problem.md) | [`doubles_tennis_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| §18.2.1 | Dominant-Strategy | [`dominant_strategy`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| §18.2.1 | Iterated-Dominance | [`iterated_dominance`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| §18.2.1 | Pure-Nash-Equilibria | [`pure_nash_equilibria`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| §18.2.1 | Zero-Sum-Game | [`solve_zero_sum_game`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| §18.3.2 | Shapley-Value | [`shapley_value`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| §18.3.2 | Core | [`is_in_core`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| §18.4.1 | Contract-Net-Protocol | [`contract_net`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| §18.4.2 | Vickrey-Auction | [`vickrey_auction`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| §18.4.3 | Voting | [`plurality_winner`](game_theory.jl), [`borda_winner`](game_theory.jl), [`condorcet_winner`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| §18.4.4 | Alternating-Offers-Bargaining | [`alternating_offers_bargaining`](game_theory.jl) | [`run_game_theory_tests.jl`](test/run_game_theory_tests.jl) |
| 19.5 | [LEARN-DECISION-TREE](https://github.com/aimacode/aima-pseudocode/blob/master/md/Decision-Tree-Learning.md) | [`decision_tree_learning`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| 19.8 | [MODEL-SELECTION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Model-Selection.md) | [`cross_validation_wrapper`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| 19.11 | [DECISION-LIST-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Decision-List-Learning.md) | [`decision_list_learning`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| 19.25 | [ADABOOST](https://github.com/aimacode/aima-pseudocode/blob/master/md/AdaBoost.md) | [`adaboost!`](learning.jl), [`AdaBoostLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| 19.2 (3e) | [CURRENT-BEST-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Current-Best-Learning.md) | [`current_best_learning`](kl.jl) | [`run_kl_tests.jl`](test/run_kl_tests.jl) |
| 19.3 (3e) | [VERSION-SPACE-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Version-Space-Learning.md) | [`version_space_learning`](kl.jl) | [`run_kl_tests.jl`](test/run_kl_tests.jl) |
| 19.8 (3e) | [MINIMAL-CONSISTENT-DET](https://github.com/aimacode/aima-pseudocode/blob/master/md/Minimal-Consistent-Det.md) | [`minimal_consistent_determination`](kl.jl) | [`run_kl_tests.jl`](test/run_kl_tests.jl) |
| 19.12 (3e) | [FOIL](https://github.com/aimacode/aima-pseudocode/blob/master/md/Foil.md) | [`foil`](kl.jl) | [`run_kl_tests.jl`](test/run_kl_tests.jl) |
| §19.2.1 | Restaurant-Data | [`RestaurantDataSet`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §19.6.1 | Linear-Regression | [`LinearRegressionLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §19.6.4 | Perceptron-Learning | [`PerceptronLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §19.6.5 | Logistic-Regression | [`LogisticLinearLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §19.7.1 | K-Nearest-Neighbors | [`NearestNeighborLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §19.7.5 | Support-Vector-Machine | [`SVC`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §19.8 | Ensemble-Learning | [`EnsembleLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §19.8.2 | [Random-Forest](https://github.com/aimacode/aima-pseudocode/blob/master/md/Random-Forest.md) | [`RandomForest`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §19.8.6 | Weighted-Majority | [`weighted_majority`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §19 | Learning-Curve | [`learning_curve`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| — | Support-Vector-Regression | [`SVR`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| — | Weighted-Replicate | [`weighted_replicate`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §20.2.2 | Naive-Bayes | [`NaiveBayesLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §20.3.1 | EM-Gaussian-Mixture | [`gaussian_mixture_em`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §20.3.2 | EM-Bayes-Net-Hidden-Variable | [`naive_bayes_em`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §20.3.3 | Baum-Welch | [`baum_welch`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| — | Gaussian-Naive-Bayes | [`NaiveBayesContinuousModel`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| 18.24 (3e) | [BACK-PROP-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Back-Prop-Learning.md) | [`back_propagation_learning!`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §21.1 | Dense-Network | [`DeepNeuralNetworkLearner`](deep_learning.jl) | [`run_deep_learning_tests.jl`](test/run_deep_learning_tests.jl) |
| §21.3 | Convolution-Pooling-Batch-Normalization | [`ConvLayer1D`](deep_learning.jl), [`MaxPoolingLayer1D`](deep_learning.jl), [`BatchNormalizationLayer`](deep_learning.jl) | [`run_deep_learning_tests.jl`](test/run_deep_learning_tests.jl) |
| §21.4 | Stochastic-Gradient-Descent | [`stochastic_gradient_descent`](deep_learning.jl) | [`run_deep_learning_tests.jl`](test/run_deep_learning_tests.jl) |
| §21.4 | [Adam-Optimizer](https://github.com/aimacode/aima-pseudocode/blob/master/md/Adam-Optimizer.md) | [`adam`](deep_learning.jl) | [`run_deep_learning_tests.jl`](test/run_deep_learning_tests.jl) |
| §21.6 | Recurrent-Neural-Network | [`SimpleRNNLearner`](deep_learning.jl) | [`run_deep_learning_tests.jl`](test/run_deep_learning_tests.jl) |
| §21.7.1 | Autoencoder | [`AutoencoderLearner`](deep_learning.jl) | [`run_deep_learning_tests.jl`](test/run_deep_learning_tests.jl) |
| 22.2 | [PASSIVE-ADP-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Passive-ADP-Agent.md) | [`PassiveADPAgentProgram`](rl.jl) | [`run_rl_tests.jl`](test/run_rl_tests.jl) |
| 22.4 | [PASSIVE-TD-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Passive-TD-Agent.md) | [`PassiveTDAgentProgram`](rl.jl) | [`run_rl_tests.jl`](test/run_rl_tests.jl) |
| 22.8 | [Q-LEARNING-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Q-Learning-Agent.md) | [`QLearningAgentProgram`](rl.jl) | [`run_rl_tests.jl`](test/run_rl_tests.jl) |
| §22.2.1 | Direct-Utility-Estimation | [`PassiveDUEAgentProgram`](rl.jl) | [`run_rl_tests.jl`](test/run_rl_tests.jl) |
| §22.3.1 | Exploratory-ADP-Agent | [`ExploratoryADPAgentProgram`](rl.jl) | [`run_rl_tests.jl`](test/run_rl_tests.jl) |
| §22.3.3 | SARSA-Agent | [`SARSALearningAgentProgram`](rl.jl) | [`run_rl_tests.jl`](test/run_rl_tests.jl) |
| 23.5 | [CYK-PARSE](https://github.com/aimacode/aima-pseudocode/blob/master/md/CYK-Parse.md) | [`cyk_parse`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| 23.8 | [SENTENCE-TREE](https://github.com/aimacode/aima-pseudocode/blob/master/md/Sentence-Tree.md) | [`sentence_tree`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| 22.1 (3e) | [HITS](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hits.md) | [`HITS`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| §23.1 | Viterbi-Segmentation | [`viterbi_text_segmentation`](text.jl) | [`run_text_tests.jl`](test/run_text_tests.jl) |
| §23.1.2 | N-Gram-Models | [`NgramWordModel`](text.jl) | [`run_text_tests.jl`](test/run_text_tests.jl) |
| §23.1.3 | N-Gram-Char-Model | [`NgramCharModel`](text.jl) | [`run_text_tests.jl`](test/run_text_tests.jl) |
| §23.3 | Chart-Parse | [`Chart`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| §23.3 | Parsing-As-Search | [`astar_search_parsing`](nlp.jl), [`beam_search_parsing`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| §23 | IR-System | [`InformationRetrievalSystem`](text.jl) | [`run_text_tests.jl`](test/run_text_tests.jl) |
| — | Shift-Decoder | [`ShiftCipherDecoder`](text.jl) | [`run_text_tests.jl`](test/run_text_tests.jl) |
| — | Permutation-Decoder | [`PermutationCipherDecoder`](text.jl) | [`run_text_tests.jl`](test/run_text_tests.jl) |
| §25.3.1 | Edge-Detection | [`gradient_edge_detector`](perception.jl), [`gaussian_derivative_edge_detector`](perception.jl), [`laplacian_edge_detector`](perception.jl) | [`run_perception_tests.jl`](test/run_perception_tests.jl) |
| §25.3.3 | Optical-Flow | [`sum_squared_difference`](perception.jl) | [`run_perception_tests.jl`](test/run_perception_tests.jl) |
| §25.3.4 | Segmentation | [`probability_contour_detection`](perception.jl), [`group_contour_detection`](perception.jl), [`image_to_graph`](perception.jl) | [`run_perception_tests.jl`](test/run_perception_tests.jl) |
| §25.5 | ROI-Pooling | [`pool_rois`](perception.jl) | [`run_perception_tests.jl`](test/run_perception_tests.jl) |
| §25 | Histogram-Of-Oriented-Gradients | [`hog`](perception.jl) | [`run_perception_tests.jl`](test/run_perception_tests.jl) |
| 26.6 | [MONTE-CARLO-LOCALIZATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Monte-Carlo-Localization.md) | [`monte_carlo_localization`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 29.1 (3e) | [POWERS-OF-2](https://github.com/aimacode/aima-pseudocode/blob/master/md/Powers-Of-2.md) | [`powers_of_2`](utils.jl) | [`run_util_tests.jl`](test/run_util_tests.jl) |

### Data structures

| Figure | Name (in 4th edition) | Code | Tests |
|:------:|:----------------------|:-----|:------|
| §2 | Agent | [`Agent`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| §2 | Environment | [`Environment`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| §2 | XY-Environment | [`XYEnvironment`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| §2 | Vacuum-World | [`TrivialVacuumEnvironment`](agents.jl), [`VacuumEnvironment`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| §3 | Problem | [`Problem`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3 | Node | [`Node`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3 | Queue | [`Queue`](utils.jl), [`FIFOQueue`](utils.jl), [`PQueue`](utils.jl), [`Stack`](utils.jl) | [`run_util_tests.jl`](test/run_util_tests.jl) |
| §5 | Stochastic-Game | [`AbstractStochasticGame`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| §5 | Game | [`AbstractGame`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| §6 | CSP | [`CSP`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| §7 | Wumpus-World | [`WumpusEnvironment`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| §7 | KB | [`AbstractKnowledgeBase`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| §7 | Propositional-Logic-Sentence | [`Expression`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| §11 | Planning-Problem | [`PDDL`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| §12 | Probability-Distribution | [`ProbabilityDistribution`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §13 | Bayesian-Network | [`BayesianNetwork`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §14 | Hidden-Markov-Model | [`HiddenMarkovModel`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §14 | Dynamic-Bayesian-Network | [`DynamicBayesianNetwork`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| §17 | Markov-Decision-Process | [`MarkovDecisionProcess`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| §19 | Data-Set | [`DataSet`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §20 | Counting-Probability-Distribution | [`CountingProbabilityDistribution`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| §23 | Grammar | [`Grammar`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| §23 | Probabilistic-Grammar | [`ProbabilityGrammar`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): every change comes with its tests in `test/`, `Pkg.test()` must pass, and each pull request makes one change.

## Authors

In order of the lines they wrote in the current files: [Mikhail Jin](https://github.com/mikhail-j), [Donato Meoli](https://github.com/dmeoli); see also [all the contributors](https://github.com/aimacode/aima-julia/graphs/contributors).

## Other aimacode projects

[`aima-python`](https://github.com/aimacode/aima-python) · [`aima-java`](https://github.com/aimacode/aima-java) · [`aima-csharp`](https://github.com/aimacode/aima-csharp) · [`aima-scala`](https://github.com/aimacode/aima-scala) · [`aima-lisp`](https://github.com/aimacode/aima-lisp) · [`aima-javascript`](https://github.com/aimacode/aima-javascript) · [`aima-pseudocode`](https://github.com/aimacode/aima-pseudocode) · [`aima-exercises`](https://github.com/aimacode/aima-exercises) · [`aima-data`](https://github.com/aimacode/aima-data) · [`aima-glossary`](https://github.com/aimacode/aima-glossary)
