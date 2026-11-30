# aima-julia [![tests](https://github.com/aimacode/aima-julia/actions/workflows/tests.yml/badge.svg)](https://github.com/aimacode/aima-julia/actions/workflows/tests.yml) [![license](https://img.shields.io/github/license/aimacode/aima-julia)](LICENSE)

Julia code for the book *[Artificial Intelligence: A Modern Approach](https://aima.cs.berkeley.edu)*.

## Installation

The code runs on Julia 1.10 (LTS) and later, and the CI runs the tests on the LTS and on the latest release. The package `aima` reads the datasets of the [`aima-data`](https://github.com/aimacode/aima-data) submodule when it is loaded, so it is installed from a clone that includes the submodule (`Pkg.add(url=...)` does not work, since Pkg cannot check out a repository with a submodule):

```
git clone --recursive https://github.com/aimacode/aima-julia.git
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

One row per algorithm, with the figure and the name of the 4th edition as in [aima-pseudocode](https://github.com/aimacode/aima-pseudocode); algorithms of the 3rd edition only and code that is not a figure of the book have Figure —.

| Figure | Name (in 4th edition) | Code | Tests |
|:------:|:----------------------|:-----|:------|
| 2.7 | [TABLE-DRIVEN-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Table-Driven-Agent.md) | [`TableDrivenAgentProgram`](agents.jl) | — |
| 2.8 | [REFLEX-VACUUM-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Reflex-Vacuum-Agent.md) | [`ReflexVacuumAgent`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| 2.10 | [SIMPLE-REFLEX-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Simple-Reflex-Agent.md) | [`SimpleReflexAgentProgram`](agents.jl) | — |
| 2.12 | [MODEL-BASED-REFLEX-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Model-Based-Reflex-Agent.md) | [`ModelBasedReflexAgentProgram`](agents.jl) | — |
| 3.7 | [BEST-FIRST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Tree-Search-and-Graph-Search.md) | [`best_first_graph_search`](search.jl) | — |
| 3.9 | [BREADTH-FIRST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Breadth-First-Search.md) | [`breadth_first_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.9 | [UNIFORM-COST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Uniform-Cost-Search.md) | [`uniform_cost_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.12 | [ITERATIVE-DEEPENING-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Iterative-Deepening-Search.md) | [`iterative_deepening_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.12 | [DEPTH-LIMITED-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Depth-Limited-Search.md) | [`depth_limited_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.14 | [BIBF-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/BiBF-Search.md) | [`bidirectional_best_first_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 3.22 | [RECURSIVE-BEST-FIRST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Recursive-Best-First-Search.md) | [`recursive_best_first_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| §3.5.5 | [SMA\*](https://github.com/aimacode/aima-pseudocode/blob/master/md/SMA-Star.md) | [`sma_star_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.2 | [HILL-CLIMBING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hill-Climbing.md) | [`hill_climbing`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.4 | [SIMULATED-ANNEALING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Simulated-Annealing.md) | [`simulated_annealing`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.7 | [GENETIC-ALGORITHM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Genetic-Algorithm.md) | [`genetic_algorithm`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.10 | [AND-OR-GRAPH-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/And-Or-Graph-Search.md) | [`and_or_graph_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 4.20 | [ONLINE-DFS-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Online-DFS-Agent.md) | [`OnlineDFSAgentProgram`](search.jl) | — |
| 4.23 | [LRTA\*-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/LRTAStar-Agent.md) | [`LRTAStarAgentProgram`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| 5.3 | [MINIMAX-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Minimax-Decision.md) | [`minimax_decision`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| 5.7 | [ALPHA-BETA-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Alpha-Beta-Search.md) | [`alphabeta_full_search`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| 5.11 | [MONTE-CARLO-TREE-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Monte-Carlo-Tree-Search.md) | [`monte_carlo_tree_search`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| 6.3 | [AC-3](https://github.com/aimacode/aima-pseudocode/blob/master/md/AC-3.md) | [`AC3`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| 6.5 | [BACKTRACKING-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Backtracking-Search.md) | [`backtracking_search`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| 6.9 | [MIN-CONFLICTS](https://github.com/aimacode/aima-pseudocode/blob/master/md/Min-Conflicts.md) | [`min_conflicts`](csp.jl) | — |
| 6.11 | [TREE-CSP-SOLVER](https://github.com/aimacode/aima-pseudocode/blob/master/md/Tree-CSP-Solver.md) | [`tree_csp_solver`](csp.jl) | — |
| 7.1 | [KB-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/KB-Agent.md) | [`KnowledgeBaseAgentProgram`](logic.jl) | — |
| 7.10 | [TT-ENTAILS](https://github.com/aimacode/aima-pseudocode/blob/master/md/TT-Entails.md) | [`tt_entails`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.13 | [PL-RESOLUTION](https://github.com/aimacode/aima-pseudocode/blob/master/md/PL-Resolution.md) | [`pl_resolution`](logic.jl) | — |
| 7.15 | [PL-FC-ENTAILS?](https://github.com/aimacode/aima-pseudocode/blob/master/md/PL-FC-Entails.md) | [`pl_fc_entails`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.17 | [DPLL-SATISFIABLE?](https://github.com/aimacode/aima-pseudocode/blob/master/md/DPLL-Satisfiable.md) | [`dpll_satisfiable`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.18 | [WALKSAT](https://github.com/aimacode/aima-pseudocode/blob/master/md/WalkSAT.md) | [`walksat`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 7.20 | [HYBRID-WUMPUS-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hybrid-Wumpus-Agent.md) | [`HybridWumpusAgentProgram`](logic.jl) | — |
| 7.22 | [SATPLAN](https://github.com/aimacode/aima-pseudocode/blob/master/md/SATPlan.md) | [`sat_plan`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 9.1 | [UNIFY](https://github.com/aimacode/aima-pseudocode/blob/master/md/Unify.md) | [`unify`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 9.3 | [FOL-FC-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/FOL-FC-Ask.md) | [`fol_fc_ask`](logic.jl) | — |
| 9.6 | [FOL-BC-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/FOL-BC-Ask.md) | [`fol_bc_ask`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| 9.8 | [APPEND](https://github.com/aimacode/aima-pseudocode/blob/master/md/Append.md) | [`append`](logic.jl) | — |
| 11.1 | [AIR-CARGO-TRANSPORT-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Air-Cargo-Transport-Problem.md) | [`air_cargo_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.2 | [SPARE-TIRE-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Spare-Tire-Problem.md) | [`spare_tire_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.4 | [BLOCKS-WORLD](https://github.com/aimacode/aima-pseudocode/blob/master/md/Blocks-World.md) | [`three_block_tower_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.7 | [REFINEMENT-HIGH-LEVEL-ACTIONS](https://github.com/aimacode/aima-pseudocode/blob/master/md/Refinement-High-Level-Actions.md) | [`refinements`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.8 | [HIERARCHICAL-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hierarchical-Search.md) | [`hierarchical_search`](planning.jl) | — |
| 11.11 | [ANGELIC-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Angelic-Search.md) | [`angelic_search`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 11.13 | [JOB-SHOP-SCHEDULING-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Job-Shop-Scheduling-Problem.md) | [`job_shop_scheduling_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 12.1 | [DT-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/DT-Agent.md) | [`DecisionTheoreticAgentProgram`](probability.jl) | — |
| 13.11 | [ENUMERATION-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/Enumeration-Ask.md) | [`enumeration_ask`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.13 | [ELIMINATION-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/Elimination-Ask.md) | [`elimination_ask`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.16 | [PRIOR-SAMPLE](https://github.com/aimacode/aima-pseudocode/blob/master/md/Prior-Sample.md) | [`prior_sample`](probability.jl) | — |
| 13.17 | [REJECTION-SAMPLING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Rejection-Sampling.md) | [`rejection_sampling`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.18 | [LIKELIHOOD-WEIGHTING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Likelihood-Weighting.md) | [`likelihood_weighting`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 13.20 | [GIBBS-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/Gibbs-Ask.md) | [`gibbs_ask`](probability.jl) | — |
| 14.4 | [FORWARD-BACKWARD](https://github.com/aimacode/aima-pseudocode/blob/master/md/Forward-Backward.md) | [`forward_backward`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 14.6 | [FIXED-LAG-SMOOTHING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Fixed-Lag-Smoothing.md) | [`fixed_lag_smoothing`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 14.17 | [PARTICLE-FILTERING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Particle-Filtering.md) | [`particle_filtering`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 15.5 | [OUPM](https://github.com/aimacode/aima-pseudocode/blob/master/md/oupm.md) | [`generate_citation_world`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 15.6 | [NET-VISA](https://github.com/aimacode/aima-pseudocode/blob/master/md/net-visa.md) | [`generate_seismic_world`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 15.9 | [RADAR](https://github.com/aimacode/aima-pseudocode/blob/master/md/radar.md) | [`generate_radar_world`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 15.11 | [GENERATE-IMAGE](https://github.com/aimacode/aima-pseudocode/blob/master/md/generate-image.md) | [`generate_image`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 15.15 | [GENERATE-MARKOV-LETTERS](https://github.com/aimacode/aima-pseudocode/blob/master/md/generate-markov-letters.md) | [`generate_markov_letters`](probabilistic_programming.jl) | [`run_probabilistic_programming_tests.jl`](test/run_probabilistic_programming_tests.jl) |
| 16.9 | [INFORMATION-GATHERING-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Information-Gathering-Agent.md) | [`InformationGatheringAgentProgram`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| 17.6 | [VALUE-ITERATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Value-Iteration.md) | [`value_iteration`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| 17.9 | [POLICY-ITERATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Policy-Iteration.md) | [`policy_iteration`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| 17.16 | [POMDP-VALUE-ITERATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/POMDP-Value-Iteration.md) | [`pomdp_value_iteration`](mdp.jl) | [`run_mdp_tests.jl`](test/run_mdp_tests.jl) |
| 18.1 | [DOUBLES-TENNIS-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Doubles-Tennis-Problem.md) | [`doubles_tennis_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| 19.5 | [LEARN-DECISION-TREE](https://github.com/aimacode/aima-pseudocode/blob/master/md/Decision-Tree-Learning.md) | [`decision_tree_learning`](learning.jl) | — |
| 19.8 | [MODEL-SELECTION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Model-Selection.md) | [`cross_validation_wrapper`](learning.jl) | — |
| 19.11 | [DECISION-LIST-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Decision-List-Learning.md) | [`decision_list_learning`](learning.jl) | — |
| 19.25 | [ADABOOST](https://github.com/aimacode/aima-pseudocode/blob/master/md/AdaBoost.md) | [`adaboost!`](learning.jl) | — |
| 22.2 | [PASSIVE-ADP-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Passive-ADP-Agent.md) | [`PassiveADPAgentProgram`](rl.jl) | [`run_rl_tests.jl`](test/run_rl_tests.jl) |
| 22.4 | [PASSIVE-TD-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Passive-TD-Agent.md) | [`PassiveTDAgentProgram`](rl.jl) | [`run_rl_tests.jl`](test/run_rl_tests.jl) |
| 22.8 | [Q-LEARNING-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Q-Learning-Agent.md) | [`QLearningAgentProgram`](rl.jl) | [`run_rl_tests.jl`](test/run_rl_tests.jl) |
| 23.5 | [CYK-PARSE](https://github.com/aimacode/aima-pseudocode/blob/master/md/CYK-Parse.md) | [`cyk_parse`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| 23.8 | [SENTENCE-TREE](https://github.com/aimacode/aima-pseudocode/blob/master/md/Sentence-Tree.md) | [`sentence_tree`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| 26.6 | [MONTE-CARLO-LOCALIZATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Monte-Carlo-Localization.md) | [`monte_carlo_localization`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |
| — | [SIMPLE-PROBLEM-SOLVING-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Simple-Problem-Solving-Agent.md) | [`SimpleProblemSolvingAgentProgram`](search.jl) | — |
| — | [HAVE-CAKE-AND-EAT-CAKE-TOO-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Have-Cake-And-Eat-Cake-Too.md) | [`have_cake_and_eat_cake_too_pddl`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| — | [GRAPHPLAN](https://github.com/aimacode/aima-pseudocode/blob/master/md/GraphPlan.md) | [`graphplan`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| — | [CURRENT-BEST-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Current-Best-Learning.md) | [`current_best_learning`](kl.jl) | [`run_kl_tests.jl`](test/run_kl_tests.jl) |
| — | [VERSION-SPACE-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Version-Space-Learning.md) | [`version_space_learning`](kl.jl) | [`run_kl_tests.jl`](test/run_kl_tests.jl) |
| — | [MINIMAL-CONSISTENT-DET](https://github.com/aimacode/aima-pseudocode/blob/master/md/Minimal-Consistent-Det.md) | [`minimal_consistent_determination`](kl.jl) | [`run_kl_tests.jl`](test/run_kl_tests.jl) |
| — | [FOIL](https://github.com/aimacode/aima-pseudocode/blob/master/md/Foil.md) | [`foil`](kl.jl) | [`run_kl_tests.jl`](test/run_kl_tests.jl) |
| — | [HITS](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hits.md) | [`HITS`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| — | [POWERS-OF-2](https://github.com/aimacode/aima-pseudocode/blob/master/md/Powers-Of-2.md) | [`powers_of_2`](utils.jl) | [`run_util_tests.jl`](test/run_util_tests.jl) |
| — | Depth-first search | [`depth_first_graph_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| — | A\* search | [`astar_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| — | Greedy best-first search | [`greedy_best_first_graph_search`](search.jl) | — |
| — | Bidirectional search | [`bidirectional_search`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| — | Heuristic alpha-beta with cutoff (H-MINIMAX) | [`alphabeta_search`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| — | Iterative-deepening alpha-beta | [`iterative_deepening_alphabeta_search`](games.jl) | [`run_game_tests.jl`](test/run_game_tests.jl) |
| — | Forward checking | [`forward_checking`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | Maintaining arc consistency (MAC) | [`maintain_arc_consistency`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | Conversion to CNF | [`to_conjunctive_normal_form`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | FOL resolution | [`fol_resolution`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | Demodulation / paramodulation | [`paramodulate`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | Forward state-space planning | [`ForwardPlan`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| — | Backward (regression) state-space planning | [`BackwardPlan`](planning.jl) | [`run_planning_tests.jl`](test/run_planning_tests.jl) |
| — | K-nearest neighbors | [`NearestNeighborLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| — | Naive Bayes | [`NaiveBayesLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| — | Perceptron learning | [`PerceptronLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| — | Neural network back-propagation | [`back_propagation_learning!`](learning.jl) | — |
| — | Linear regression | [`LinearRegressionLearner`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| — | Random forest | [`RandomForest`](learning.jl) | [`run_learning_tests.jl`](test/run_learning_tests.jl) |
| — | Weighted majority | [`weighted_majority`](learning.jl) | — |
| — | Learning curve | [`learning_curve`](learning.jl) | — |
| — | Policy evaluation | [`policy_evaluation`](mdp.jl) | — |
| — | N-gram models | [`NgramWordModel`](text.jl) | [`run_text_tests.jl`](test/run_text_tests.jl) |
| — | Viterbi word segmentation | [`viterbi_text_segmentation`](text.jl) | [`run_text_tests.jl`](test/run_text_tests.jl) |
| — | Chart parser | [`Chart`](nlp.jl) | [`run_nlp_tests.jl`](test/run_nlp_tests.jl) |
| — | Information retrieval (IR system) | [`InformationRetrievalSystem`](text.jl) | — |
| — | Environment | [`Environment`](agents.jl) | — |
| — | Agent | [`Agent`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| — | Table-Driven-Vacuum-Agent | [`TableDrivenVacuumAgent`](agents.jl) | [`run_agent_tests.jl`](test/run_agent_tests.jl) |
| — | Problem | [`Problem`](search.jl) | — |
| — | Node | [`Node`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| — | Queue | [`Queue`](utils.jl) | — |
| — | Romania | [`romania`](search.jl) | [`run_search_tests.jl`](test/run_search_tests.jl) |
| — | Tree-Search | [`tree_search`](search.jl) | — |
| — | Graph-Search | [`graph_search`](search.jl) | — |
| — | CSP | [`CSP`](csp.jl) | [`run_csp_tests.jl`](test/run_csp_tests.jl) |
| — | KB | [`AbstractKnowledgeBase`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | Propositional-Logic-Sentence | [`Expression`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | Subst | [`substitute`](logic.jl) | [`run_logic_tests.jl`](test/run_logic_tests.jl) |
| — | Discrete-Probability-Distribution | [`ProbabilityDistribution`](probability.jl) | [`run_probability_tests.jl`](test/run_probability_tests.jl) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): every change comes with its tests in `test/`, `Pkg.test()` must pass, and each pull request makes one change.

## Other aimacode projects

[`aima-python`](https://github.com/aimacode/aima-python) · [`aima-java`](https://github.com/aimacode/aima-java) · [`aima-csharp`](https://github.com/aimacode/aima-csharp) · [`aima-scala`](https://github.com/aimacode/aima-scala) · [`aima-lisp`](https://github.com/aimacode/aima-lisp) · [`aima-javascript`](https://github.com/aimacode/aima-javascript) · [`aima-pseudocode`](https://github.com/aimacode/aima-pseudocode) · [`aima-exercises`](https://github.com/aimacode/aima-exercises) · [`aima-data`](https://github.com/aimacode/aima-data) · [`aima-glossary`](https://github.com/aimacode/aima-glossary)
