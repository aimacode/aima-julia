
using Statistics;

using Random;

import Base: run;

export AgentProgram,
        TableDrivenAgentProgram,
        ReflexVacuumAgentProgram,
        ModelBasedVacuumAgentProgram,
        RandomAgentProgram,
        Rule, SimpleReflexAgentProgram,
        ModelBasedReflexAgentProgram,
        EnvironmentObject, EnvironmentAgent,
        Agent, Wumpus, Explorer,
        isAlive, setAlive,
        Obstacle, Wall, PolygonObstacle, ContinuousWorld, add_obstacle,
        polygon_entry, polygon_contains, PolygonWorld, visible_vertices,
        Dirt, Gold, Pit, Arrow,
        execute, rule_match, interpret_input, update_state,
        TableDrivenVacuumAgent,
        ReflexVacuumAgent,
        ModelBasedVacuumAgent,
        RandomVacuumAgent,
        Environment, TwoDimensionalEnvironment, XYEnvironment,
        VacuumEnvironment, TrivialVacuumEnvironment, WumpusEnvironment,
        percept, objects_near, get_objects_at, some_objects_at, is_done, step,
        run, exogenous_change, default_location, environment_objects, execute_action,
        add_object, delete_object, add_walls, move_to,
        run_once,
        test_agent, compare_agents;


#=

    Define a global execute() function to be implemented for each respective
    AgentProgram DataType implementation.
        
=#

"""
    execute(ap::T, p::Tuple{Any, Any}) where {T <: AgentProgram}

Return an action using the given agent program 'ap' and percept 'p'.
"""
function execute(ap::T, p::Tuple{Any, Any}) where {T <: AgentProgram}      # implement methods for other AgentPrograms later
    # comment the following line to reduce verbosity
    #println("execute() is not implemented yet for ", typeof(ap), "!");
    nothing;
end

#=

    TableDrivenAgentProgram is an agent program implementation consisting of a table of

    mappings of percepts to actions.

=#
struct TableDrivenAgentProgram <: AgentProgram
    isTracing::Bool
    percepts::Array{Tuple{Any, Any}, 1}
    table::Dict{Any, Any}

    function TableDrivenAgentProgram(;table_dict::Union{Nothing, Dict{Any, Any}}=nothing, trace::Bool=false)
        if (table_dict == nothing)           #no table given, create empty dictionary
            return new(Bool(trace), Array{Tuple{Any, Any}, 1}(), Dict{Any, Any}());
        else
            return new(Bool(trace), Array{Tuple{Any, Any}, 1}(), table_dict);
        end
    end
end

#=

    ReflexVacuumAgentProgram is an agent program implementation of AgentProgram

    in the two-state vacuum environment.

=#
struct ReflexVacuumAgentProgram <: AgentProgram
    isTracing::Bool

    function ReflexVacuumAgentProgram(;trace::Bool=false)
        return new(Bool(trace));
    end
end

#=

    ModelBasedVacuumAgentProgram is an agent program implementation that contains

    the model of the vacuum environment.

=#
mutable struct ModelBasedVacuumAgentProgram <: AgentProgram
    isTracing::Bool
    model::Dict{Any, Any}

    function ModelBasedVacuumAgentProgram(;trace::Bool=false, model::Union{Nothing, Dict{Any, Any}}=nothing)
        if (typeof(model) <: Dict{Any, Any})
            new_ap = new(Bool(trace));
            new_ap.model = deepcopy(model);
            return new_ap;
        else
            return new(Bool(trace), Dict{Any, Any}());
        end
    end
end

#=

    RandomAgentProgram is an agent program implementation that contains

    all possible actions in the environment of the agent.

=#
struct RandomAgentProgram <: AgentProgram
    isTracing::Bool
    actions::Array{String, 1}
    rng::AbstractRNG

    function RandomAgentProgram(actions::Array{String, 1}; trace::Bool=false, rng::AbstractRNG=RandomDeviceInstance)
        return new(Bool(trace), deepcopy(actions), rng);
    end
end

struct Rule   # condition-action rules
    condition::Any
    action::String

    function Rule(cond, action::String)
        return new(cond, action);
    end
end

#=

    SimpleReflexAgentProgram is an agent program implementation that contains

    a set of condition-action rules and the function 'interpret_input' that maps

    a percept to the state the rules are matched against.

=#
struct SimpleReflexAgentProgram <: AgentProgram
    isTracing::Bool
    rules::Array{Rule, 1}
    interpret_input::Function

    function SimpleReflexAgentProgram(rules_array::Array{Rule, 1}; interpret_input::Function=identity, trace::Bool=false)
        return new(Bool(trace), deepcopy(rules_array), interpret_input);
    end
end

#=

    ModelBasedReflexAgentProgram is an agent program implementation that contains

    a set of condition-action rules, the model of the environment and the function

    'update_state(state, action, percept, model)' that returns the new state.

=#
mutable struct ModelBasedReflexAgentProgram <: AgentProgram
    isTracing::Bool
    state::Any
    model::Any
    rules::Array{Rule, 1}
    update_state::Function
    action::String          # most recent action, initialized to empty string ""

    function ModelBasedReflexAgentProgram(state, model, rules::Array{Rule, 1}, update_state::Function; trace::Bool=false)
        return new(Bool(trace), deepcopy(state), deepcopy(model), deepcopy(rules), update_state, "");
    end
end

#=

    Agents can interact with the environment through percepts and actions.

=#

# Declare EnvironmentObject as a supertype for EnvironmentObject implementations
abstract type EnvironmentObject end;

# The EnvironmentAgent implementations exist in the environment like other EnvironmentObjects such as Gold or Dirt
abstract type EnvironmentAgent <: EnvironmentObject end;

mutable struct Agent <: EnvironmentAgent
    alive::Bool
    performance::Float64
    bump::Bool
    heading::Tuple{Any, Any}
    holding::Array{Any, 1}
    program::AgentProgram
    location::Tuple{Any, Any}       # initialized when adding agent to environment

    # an agent without a program does nothing: its program is a random program without actions
    function Agent()
        return new(Bool(true), Float64(0), Bool(false),
                                            rand(RandomDeviceInstance, [(1, 0), (0, 1), (-1, 0), (0, -1)]),
                                            Array{Any, 1}(), RandomAgentProgram(String[]));
    end

    function Agent(ap::T) where {T <: AgentProgram}
        new_agent = new(Bool(true), Float64(0), Bool(false),
                                                rand(RandomDeviceInstance, [(1, 0), (0, 1), (-1, 0), (0, -1)]),
                                                Array{Any, 1}());   # program is undefined
        new_agent.program = ap;
        return new_agent;
    end
end

mutable struct Wumpus <: EnvironmentAgent
    alive::Bool
    performance::Float64
    bump::Bool
    heading::Tuple{Any, Any}
    holding::Array{Any, 1}
    program::AgentProgram
    location::Tuple{Any, Any}       # initialized when adding agent to environment

    function Wumpus()
        return new(Bool(true), Float64(0), Bool(false),
                                            rand(RandomDeviceInstance, [(1, 0), (0, 1), (-1, 0), (0, -1)]),
                                            Array{Any, 1}());
    end

    function Wumpus(ap::T) where {T <: AgentProgram}
        new_agent = new(Bool(true), Float64(0), Bool(false),
                                                rand(RandomDeviceInstance, [(1, 0), (0, 1), (-1, 0), (0, -1)]),
                                                Array{Any, 1}());   # program is undefined
        new_agent.program = ap;
        return new_agent;
    end
end

mutable struct Explorer <: EnvironmentAgent
    alive::Bool
    performance::Float64
    bump::Bool
    heading::Tuple{Any, Any}
    holding::Array{Any, 1}
    program::AgentProgram
    location::Tuple{Any, Any}       # initialized when adding agent to environment

    function Explorer()
        return new(Bool(true), Float64(0), Bool(false),
                                            rand(RandomDeviceInstance, [(1, 0), (0, 1), (-1, 0), (0, -1)]),
                                            Array{Any, 1}());
    end

    function Explorer(ap::T) where {T <: AgentProgram}
        new_agent = new(Bool(true), Float64(0), Bool(false),
                                                rand(RandomDeviceInstance, [(1, 0), (0, 1), (-1, 0), (0, -1)]),
                                                Array{Any, 1}());   # program is undefined
        new_agent.program = ap;
        return new_agent;
    end
end

function isAlive(a::T) where {T <: Agent}
    return a.alive;
end

function setAlive(a::T, bv::Bool) where {T <: Agent}
    a.alive = bv;
    nothing;
end

#=

    Obstacle Environment Objects

=#

abstract type Obstacle <: EnvironmentObject end;

mutable struct Wall <: Obstacle
    location::Tuple{Any, Any}

    function Wall()
        return new();
    end
end

#=

    Vacuum Environment Objects

=#

mutable struct Dirt <: EnvironmentObject
    location::Tuple{Any, Any}

    function Dirt()
        return new();
    end
end

#=

    Wumpus Environment Objects

=#

mutable struct Gold <: EnvironmentObject
    location::Tuple{Any, Any}

    function Gold()
        return new();
    end
end

mutable struct Pit <: EnvironmentObject
    location::Tuple{Any, Any}

    function Pit()
        return new();
    end
end

mutable struct Arrow <: EnvironmentObject
    location::Tuple{Any, Any}

    function Arrow()
        return new();
    end
end

#=

    Implement execute() methods for implemented AgentPrograms.

=#

loc_A = (0, 0)
loc_B = (1, 0)

"""
    execute(ap::TableDrivenAgentProgram, percept::Tuple{Any, Any})

Return an action by using the given table driven agent program 'ap' (Fig. 2.7),
percept 'percept', and table 'ap.table'.
"""
function execute(ap::TableDrivenAgentProgram, percept::Tuple{Any, Any})
    push!(ap.percepts, percept);
    local action;
    if (haskey(ap.table, Tuple((ap.percepts...,))))
        action = ap.table[Tuple((ap.percepts...,))]  # convert percept sequence to tuple
        if (ap.isTracing)
            @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(percept), action);
        end
    else
        # A percept sequence missing from the table has no action (Fig. 2.7 looks
        # the action up and finds none), as in aima-python.
        action = "NoOp";
    end
    return action;
end

"""
    execute(ap::ReflexVacuumAgentProgram, location_status::Tuple{Any, Any})

Return an action by using the given reflex agent program 'ap' (Fig. 2.8) and
percept 'location_status'.
"""
function execute(ap::ReflexVacuumAgentProgram, location_status::Tuple{Any, Any})
    local location = location_status[1];
    local status = location_status[2];
    if (status == "Dirty")
        if (ap.isTracing)
            @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(location_status), "Suck");
        end
        return "Suck";
    elseif (location == loc_A)
        if (ap.isTracing)
            @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(location_status), "Right");
        end
        return "Right";
    elseif (location == loc_B)
        if (ap.isTracing)
            @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(location_status), "Left");
        end
        return "Left";
    end
end

"""
    execute(ap::ModelBasedVacuumAgentProgram, location_status::Tuple{Any, Any})

Return an action by using the given model-based agent program 'ap' and
percept 'location_status'.
"""
function execute(ap::ModelBasedVacuumAgentProgram, location_status::Tuple{Any, Any})
    local location = location_status[1];
    local status = location_status[2];
    ap.model[location] = status;                            # update existing model
    if (ap.model[loc_A] == ap.model[loc_B] == "Clean")      # return "NoOp" when no work is necessary
        if (ap.isTracing)
            @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(location_status), "NoOp");
        end
        return "NoOp";
    elseif (status == "Dirty")
        if (ap.isTracing)
            @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(location_status), "Suck");
        end
        return "Suck";
    elseif (location == loc_A)
        if (ap.isTracing)
            @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(location_status), "Right");
        end
        return "Right";
    elseif (location == loc_B)
        if (ap.isTracing)
            @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(location_status), "Left");
        end
        return "Left";
    end
end

"""
    execute(ap::RandomAgentProgram, percept::Tuple{Any, Any})

Return an action by using the given random agent program 'ap' and percept 'percept', or "NoOp"
when the program has no actions.
"""
function execute(ap::RandomAgentProgram, percept::Tuple{Any, Any})
    return isempty(ap.actions) ? "NoOp" : rand(ap.rng, ap.actions);
end

execute(ap::RandomAgentProgram, percept::AbstractVector) = isempty(ap.actions) ? "NoOp" : rand(ap.rng, ap.actions);

function rule_match(state, rules::Array{Rule, 1})
    for element in rules
        if (state == element.condition)
            return element;
        end
    end
    return nothing;                 # the function did not find a matching rule
end

"""
    interpret_input(ap::T, percept::Tuple{Any, Any}) where {T <: AgentProgram}

Return a new state for the given agent program 'ap' and percept 'percept'.
"""
function interpret_input(ap::T, percept::Tuple{Any, Any}) where {T <: AgentProgram}
    println("interpret_input() is not implemented yet for ", typeof(ap), "!");
    nothing;
end

"""
    update_state(ap::T, percept::Tuple{Any, Any}) where {T <: AgentProgram}

Return a new state for the given agent program 'ap' and percept 'percept'.
"""
function update_state(ap::T, percept::Tuple{Any, Any}) where {T <: AgentProgram}
    println("update_state() is not implemented yet for ", typeof(ap), "!");
    nothing;
end

interpret_input(ap::SimpleReflexAgentProgram, percept::Tuple{Any, Any}) = ap.interpret_input(percept);

update_state(ap::ModelBasedReflexAgentProgram, percept::Tuple{Any, Any}) = ap.update_state(ap.state, ap.action, percept, ap.model);

"""
    execute(ap::SimpleReflexAgentProgram, percept::Tuple{Any, Any})

Return an action by using the given simple reflex agent program 'ap' (Fig. 2.10),
percept 'percept', and rules 'ap.rules'.
"""
function execute(ap::SimpleReflexAgentProgram, percept::Tuple{Any, Any})
    # Generate condition string from given percept
    local state = interpret_input(ap, percept);
    local rule = rule_match(state, ap.rules);
    # Fig. 2.10 assumes that some rule matches; when none does the agent does nothing,
    # as the table-driven agent does on a percept sequence missing from its table.
    local action = (rule === nothing) ? "NoOp" : rule.action;
    if (ap.isTracing)
        @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(percept), action);
    end
    return action;
end

"""
    execute(ap::ModelBasedReflexAgentProgram, percept::Tuple{Any, Any})

Return the most recent action made by using the given model-based reflex agent
program 'ap' (Fig. 2.12) and percept 'percept'.
"""
function execute(ap::ModelBasedReflexAgentProgram, percept::Tuple{Any, Any})
    # Set new state
    ap.state = update_state(ap, percept);
    local rule = rule_match(ap.state, ap.rules);
    ap.action = (rule === nothing) ? "NoOp" : rule.action;
    if (ap.isTracing)
        @printf("%s perceives %s and does %s\n", string(typeof(ap)), string(percept), ap.action);
    end
    return ap.action;
end

#=

    Load a implemented AgentProgram into a Agent.

=#
"""
    TableDrivenVacuumAgent()

Return an Agent that uses the dictionary representation of a table (Fig. 2.3)
of percept sequences (key) mappings to actions (value).
"""
function TableDrivenVacuumAgent()
    local table = Dict{Any, Any}([
                Pair(((loc_A, "Clean"),), "Right"),
                Pair(((loc_A, "Dirty"),), "Suck"),
                Pair(((loc_B, "Clean"),), "Left"),
                Pair(((loc_B, "Dirty"),), "Suck"),
                Pair(((loc_A, "Dirty"), (loc_A, "Clean")), "Right"),
                Pair(((loc_A, "Clean"), (loc_B, "Dirty")), "Suck"),
                Pair(((loc_B, "Clean"), (loc_A, "Dirty")), "Suck"),
                Pair(((loc_B, "Dirty"), (loc_B, "Clean")), "Left"),
                Pair(((loc_A, "Dirty"), (loc_A, "Clean"), (loc_B, "Dirty")), "Suck"),
                Pair(((loc_B, "Dirty"), (loc_B, "Clean"), (loc_A, "Dirty")), "Suck"),
                ]);
    return Agent(TableDrivenAgentProgram(table_dict=table));
end

"""
    ReflexVacuumAgent()

Return an agent for the two-state vacuum environment (Fig. 2.8).
"""
function ReflexVacuumAgent()
    return Agent(ReflexVacuumAgentProgram());
end

"""
    ModelBasedVacuumAgent()

Return an agent that tracks statuses of clean and dirty locations.
"""
function ModelBasedVacuumAgent()
    return Agent(ModelBasedVacuumAgentProgram(model=Dict{Any, Any}([
            Pair(loc_A, Nothing),
            Pair(loc_B, Nothing),
            ])));
end

"""
    RandomVacuumAgent()

Return an agent that randomly chooses one of the possible actions in the
vacuum environment.
"""
function RandomVacuumAgent(; rng::AbstractRNG=RandomDeviceInstance)
    return Agent(RandomAgentProgram(["Right", "Left", "Suck", "NoOp"], rng=rng));
end

# Declare Environment as a supertype for Environment implementations
abstract type Environment end;

abstract type TwoDimensionalEnvironment <: Environment end;

#=

    XYEnvironment is a 2-dimensional Environment implementation with obstacles.
    
    Agents perceive their location as a tuple of objects within perceptible_distance radius.
    
    This environment does not update agent performance measures.

=#
mutable struct XYEnvironment <: TwoDimensionalEnvironment
    objects::Array{EnvironmentObject, 1}
    agents::Array{Agent, 1}                 #agents found in this field should also be found in the objects field
    width::Float64
    height::Float64
    perceptible_distance::Float64

    function XYEnvironment()
        local xy = new(Array{EnvironmentObject, 1}(), Array{Agent, 1}(), Float64(10), Float64(10), Float64(1));
        add_walls(xy);
        return xy;
    end
end

#=

    VacuumEnvironment is a 2-dimensional Environment implementation with obstacles.

    Agents can perceive their location as "Dirty" or "Clean". Agent performance measures

    are updated when Dirt is removed or a non-NoOp action is executed.
=#
mutable struct VacuumEnvironment <: TwoDimensionalEnvironment
    objects::Array{EnvironmentObject, 1}
    agents::Array{Agent, 1}                 #agents found in this field should also be found in the objects field
    width::Float64
    height::Float64
    perceptible_distance::Float64

    function VacuumEnvironment()
        local ve = new(Array{EnvironmentObject, 1}(), Array{Agent, 1}(), Float64(10), Float64(10), Float64(1));
        add_walls(ve);
        return ve;
    end
end

#=

    TrivialVacuumEnvironment has 2 possible locations: loc_A and loc_B.
    
    The status of those locations can be either "Dirty" or "Clean".

=#
mutable struct TrivialVacuumEnvironment <: Environment
    objects::Array{EnvironmentObject, 1}
    agents::Array{Agent, 1}
    status::Dict{Tuple{Any, Any}, String}
    perceptible_distance::Float64

    function TrivialVacuumEnvironment()
        local tve = new(
                Array{EnvironmentObject, 1}(),
                Array{Agent, 1}(),
                Dict{Tuple{Any, Any}, String}([
                    Pair(loc_A, rand(RandomDeviceInstance, ["Clean", "Dirty"])),
                    Pair(loc_B, rand(RandomDeviceInstance, ["Clean", "Dirty"])),
                    ]), Float64(1));
        return tve;
    end
end

#=

    WumpusEnvironment is the wumpus world (section 7.2) of 'dimrow' x 'dimrow' squares, from

    [1, 1] to [dimrow, dimrow] inside a border of walls; by default it is the world of Fig. 7.2,

    with the wumpus in [1, 3], the gold in [2, 3] and the pits in [3, 1], [3, 3] and [4, 4].

    The Explorer starts in [1, 1] facing east with one arrow, and perceives a vector of the names

    of its percepts among "Stench", "Breeze", "Glitter", "Bump" and "Scream".

=#
mutable struct WumpusEnvironment <: TwoDimensionalEnvironment
    objects::Array{EnvironmentObject, 1}
    agents::Array{EnvironmentAgent, 1}
    width::Float64
    height::Float64
    perceptible_distance::Float64
    scream::Bool                            # the wumpus was killed by the last action

    function WumpusEnvironment(;dimrow::Int64=4, wumpus::Tuple{Any, Any}=(1, 3), gold::Tuple{Any, Any}=(2, 3),
                                pits::AbstractVector=[(3, 1), (3, 3), (4, 4)])
        local we = new(Array{EnvironmentObject, 1}(), Array{EnvironmentAgent, 1}(), Float64(dimrow + 2), Float64(dimrow + 2), Float64(1), false);
        add_walls(we);
        for location in pits
            add_object(we, Pit(), location=location);
        end
        add_object(we, Gold(), location=gold);
        # the wumpus does not act, so it is an object of the world but not one of its agents
        local w = Wumpus();
        w.location = wumpus;
        push!(we.objects, w);
        return we;
    end
end

"""
    percept(e, agent, act)

Returns a percept representing what the agent perceives in the environment.
"""
function percept(e::T1, a::T2, act::T3) where {T1 <: Environment, T2 <: EnvironmentAgent, T3 <: String}    #implement this later
    println("percept() is not implemented yet for ", typeof(e), "!");
    nothing;
end

function percept(e::VacuumEnvironment, a::Agent)
    local status = some_objects_at(e, a.location, Dirt) ? "Dirty" : "Clean";
    local bump = a.bump ? "Bump" : "None";
    return (status, bump)
end

"""
    objects_near(e, location)
    objects_near(e, location, radius)

Return a list of EnvironmentObjects within the radius of a given location.
"""
function objects_near(e::XYEnvironment, loc::Tuple{Any, Any}; radius::Union{Nothing, Float64}=nothing)
    if (typeof(radius) <: Nothing)
        radius = e.perceptible_distance;
    end
    sq_radius = radius * radius;
    return [obj for obj in e.objects if (utils.distance2(loc, obj.location) <= sq_radius)];
end

function percept(e::XYEnvironment, a::Agent)
    # this percept might not consist of exactly 2 elements
    return Tuple(([string(typeof(obj)) for obj in objects_near(e, a.location)]...,));
end

function percept(e::TrivialVacuumEnvironment, a::Agent)
    return (a.location, e.status[a.location]);
end

function get_objects_at(e::T, loc::Tuple{Any, Any}, objType::DataType) where {T <: Environment}
    if (objType <: EnvironmentObject)
        return [obj for obj in e.objects if (typeof(obj) <: objType && obj.location == loc)];
    else
        error(@sprintf("InvalidEnvironmentObjectError: %s is not a subtype of EnvironmentObject!", string(typeof(objType))));
    end
end

function some_objects_at(e::T, loc::Tuple{Any, Any}, objType::DataType) where {T <: Environment}
    object_array = get_objects_at(e, loc, objType);
    if (length(object_array) == 0)
        return false;
    else
        return true;
    end
end

function is_done(e::T) where {T <: Environment}
    for a in e.agents
        if (a.alive)
            return false;
        end
    end
    return true;
end

function step(e::T) where {T <: Environment}
    if (!is_done(e))
        local actions = [execute(agent.program, percept(e, agent)) for agent in e.agents];
        for t in zip(e.agents, actions)
            local agent = t[1];
            local action = t[2];
            execute_action(e, agent, action);
        end
        exogenous_change(e);
    end
end

function run(e::T; steps::Int64=1000) where {T <: Environment}
    for i in range(0, stop=(steps - 1))
        if (is_done(e))
            break;
        end
        step(e);
    end
end

function exogenous_change(e::T) where {T <: Environment}   # implement this later
    # comment the following line to reduce verbosity
    #println("exogenous_change() not yet implemented for ", typeof(e), "!");
    nothing;
end

function default_location(e::T1, obj::T2) where {T1 <: Environment, T2 <: EnvironmentObject}   #implement this later
    return false;
end

function default_location(e::TrivialVacuumEnvironment, obj::T) where {T <: EnvironmentObject}
    return rand(RandomDeviceInstance, [loc_A, loc_B]);
end

function default_location(e::XYEnvironment, obj::T) where {T <: EnvironmentObject}
    return (rand(RandomDeviceInstance, range(0, stop=(e.width - 1))), rand(RandomDeviceInstance, range(0, stop=(e.height - 1))));
end

function environment_objects(e::T) where {T <: Environment}
    return [];
end

function environment_objects(e::VacuumEnvironment)
    # ReflexVacuumAgent, RandomVacuumAgent, TableDrivenVacuumAgent, and ModelBasedVacuumAgent
    # are functions that generate new agents with their respective AgentPrograms
    return [Wall, Dirt, ReflexVacuumAgent, RandomVacuumAgent, TableDrivenVacuumAgent, ModelBasedVacuumAgent];
end

function environment_objects(e::TrivialVacuumEnvironment)
    # ReflexVacuumAgent, RandomVacuumAgent, TableDrivenVacuumAgent, and ModelBasedVacuumAgent
    # are functions that generate new agents with their respective AgentPrograms
    return [Wall, Dirt, ReflexVacuumAgent, RandomVacuumAgent, TableDrivenVacuumAgent, ModelBasedVacuumAgent];
end

function environment_objects(e::WumpusEnvironment)
    return [Wall, Gold, Pit, Arrow, Wumpus, Explorer];
end

default_location(e::WumpusEnvironment, obj::T) where {T <: EnvironmentObject} = (1, 1);

"""
    add_object(e::WumpusEnvironment, explorer::Explorer; location=(1, 1))

Add the Explorer to the wumpus world, facing east and holding an arrow.
"""
function add_object(e::WumpusEnvironment, explorer::Explorer; location::Union{Nothing, Tuple{Any, Any}}=(1, 1))
    explorer.heading = (1, 0);
    push!(explorer.holding, Arrow());
    invoke(add_object, Tuple{Environment, EnvironmentObject}, e, explorer; location=location);
end

wumpus_neighbors(loc::Tuple{Any, Any}) = [loc, (loc[1] + 1, loc[2]), (loc[1] - 1, loc[2]), (loc[1], loc[2] + 1), (loc[1], loc[2] - 1)];

function percept(e::WumpusEnvironment, a::EnvironmentAgent)
    local percepts = String[];
    any(some_objects_at(e, l, Wumpus) for l in wumpus_neighbors(a.location)) && push!(percepts, "Stench");
    any(some_objects_at(e, l, Pit) for l in wumpus_neighbors(a.location)) && push!(percepts, "Breeze");
    some_objects_at(e, a.location, Gold) && push!(percepts, "Glitter");
    a.bump && push!(percepts, "Bump");
    e.scream && push!(percepts, "Scream");
    return percepts;
end

"""
    is_done(e::WumpusEnvironment)

Return true when no Explorer is alive in the cave, i.e., it died or climbed out.
"""
function is_done(e::WumpusEnvironment)
    return !any((a isa Explorer) && a.alive for a in e.agents);
end

function execute_action(e::WumpusEnvironment, a::EnvironmentAgent, act::String)
    a.bump = false;
    e.scream = false;
    a.performance = a.performance - 1;
    if (act == "TurnRight")
        a.heading = utils.turn_heading(a.heading, -1);
    elseif (act == "TurnLeft")
        a.heading = utils.turn_heading(a.heading, 1);
    elseif (act == "Forward")
        move_to(e, a, utils.vector_add_tuples(a.heading, a.location));
        if (some_objects_at(e, a.location, Pit) || any(w.alive for w in get_objects_at(e, a.location, Wumpus)))
            a.alive = false;
            a.performance = a.performance - 1000;
        end
    elseif (act == "Grab")
        for gold in get_objects_at(e, a.location, Gold)
            delete_object(e, gold);
            push!(a.holding, gold);
        end
    elseif (act == "Shoot")
        local i = findfirst(x -> x isa Arrow, a.holding);
        if (!(i === nothing))
            deleteat!(a.holding, i);
            a.performance = a.performance - 9;
            # the arrow flies straight ahead until it hits a wall or kills the wumpus
            local loc = utils.vector_add_tuples(a.heading, a.location);
            while (!some_objects_at(e, loc, Wall))
                for w in get_objects_at(e, loc, Wumpus)
                    if (w.alive)
                        w.alive = false;
                        e.scream = true;
                    end
                end
                loc = utils.vector_add_tuples(a.heading, loc);
            end
        end
    elseif (act == "Climb")
        if (a.location == (1, 1))
            if (any(x isa Gold for x in a.holding))
                a.performance = a.performance + 1000;
            end
            delete_object(e, a);
        end
    end
    nothing;
end

function execute_action(e::T1, a::T2, act::String) where {T1 <: Environment, T2 <: EnvironmentAgent}   #implement this later
    println("execute_action() is not implemented yet for ", string(typeof(e)), "!");
    nothing;
end

function execute_action(e::XYEnvironment, a::EnvironmentAgent, act::String)
    a.bump = false;
    if (act == "TurnRight")
        a.heading = utils.turn_heading(a.heading, -1);
    elseif (act == "TurnLeft")
        a.heading = utils.turn_heading(a.heading, 1);
    elseif (act == "Forward")
        move_to(e, a, utils.vector_add_tuples(a.heading, a.location));
    elseif (act == "Release")
        if (length(a.holding) > 0)
            pop!(a.holding);
        end
    end
    nothing;
end

function execute_action(e::VacuumEnvironment, a::EnvironmentAgent, act::String)
    if (act == "Suck")
        local dirt_array = get_objects_at(e, a.location, Dirt);
        if (length(dirt_array) > 0)
            local dirt = pop!(dirt_array);
            delete_object(e, dirt);
            a.performance = a.performance + 100;
        end
    else
        a.bump = false;
        if (act == "TurnRight")
            a.heading = utils.turn_heading(a.heading, -1);
        elseif (act == "TurnLeft")
            a.heading = utils.turn_heading(a.heading, 1);
        elseif (act == "Forward")
            move_to(e, a, utils.vector_add_tuples(a.heading, a.location));
        elseif (act == "Release")
            if (length(a.holding) > 0)
                pop!(a.holding);
            end
        end
    end
    if (act != "NoOp")
        a.performance = a.performance - 1;
    end
    nothing;
end

function execute_action(e::TrivialVacuumEnvironment, a::EnvironmentAgent, act::String)
    if (act == "Right")
        a.location = loc_B;
        a.performance = a.performance - 1;
    elseif (act == "Left")
        a.location = loc_A;
        a.performance = a.performance - 1;
    elseif (act == "Suck")
        if (e.status[a.location] == "Dirty")
            a.performance = a.performance + 10;
        end
        e.status[a.location] = "Clean";
    end
    nothing;
end

function add_object(e::T1, obj::T2; location::Union{Nothing, Tuple{Any, Any}}=nothing) where {T1 <: Environment, T2 <: EnvironmentObject}
    if (!(obj in e.objects))
        if (!(typeof(location) <: Nothing))
            obj.location = location;
        else
            obj.location = default_location(e, obj);
        end
        push!(e.objects, obj);
        if (typeof(obj) <: EnvironmentAgent)
            obj.performance = Float64(0);
            push!(e.agents, obj);
        end
    else
        println("add_object(): object already exists in environment!");
    end
    nothing;
end

function delete_object(e::T1, obj::T2) where {T1 <: Environment, T2 <: EnvironmentObject}
    filter!(x -> x !== obj, e.objects);
    filter!(x -> x !== obj, e.agents);
    nothing;
end

function add_walls(e::T) where {T <: TwoDimensionalEnvironment}
    for x in range(0, stop=(e.width - 1))
        add_object(e, Wall(), location=(x, 0));
        add_object(e, Wall(), location=(x, e.height - 1));
    end
    for y in range(1, stop=(e.height - 2))
        add_object(e, Wall(), location=(0, y));
        add_object(e, Wall(), location=(e.width - 1, y));
    end
    nothing;
end

"""
    move_to(e, obj, dest)

Move the EnvironmentObject to the destination given.
"""
function move_to(e::T, obj::EnvironmentObject, destination::Tuple{Any, Any}) where {T <: TwoDimensionalEnvironment}
    obj.bump = some_objects_at(e, destination, Wall);   # Wall is a subtype of Obstacle, not an alias
    if (!obj.bump)
        obj.location = destination;
    end
    nothing;
end

function run_once(e::Environment, AgentGen::Function, step_count::Int)
    local agent = AgentGen();
    add_object(e, agent);
    run(e, steps=step_count);
    return agent.performance;
end

"""
    test_agent(agentgeneratorfunction, steps, envs)

Calculates the average of the scores of running the given Agent in each of the environments.
"""
function test_agent(AgentGenerator::Function, steps::Int, envs::Array{T, 1}) where {T <: Environment}
    return mean([run_once(envs[i], AgentGenerator, steps) for i in 1:length(envs)]);
end

"""
    compare_agents()

Creates an array of 'n' Environments and runs each Agent in each separate copy of the Environment
array for 'steps' times. Then, return a list of (agent, average_score) tuples.
"""
function compare_agents(EnvironmentGenerator::DataType, AgentGenerators::Array{Function, 1}; n::Int64=10, steps::Int64=1000)
    local envs = [EnvironmentGenerator() for i in range(0, stop=(n - 1))];
    return [(string(typeof(A)), test_agent(A, steps, deepcopy(envs))) for A in AgentGenerators];
end


#=

    PolygonObstacle is an obstacle of a ContinuousWorld whose shape is the polygon with the

    vertices 'coordinates'.

=#
mutable struct PolygonObstacle <: Obstacle
    coordinates::Vector{Tuple{Float64, Float64}}

    PolygonObstacle(coordinates::AbstractVector) = new([(Float64(x), Float64(y)) for (x, y) in coordinates]);
end

#=

    ContinuousWorld is an environment of the given width and height whose obstacles are polygons.

=#
mutable struct ContinuousWorld <: Environment
    objects::Array{EnvironmentObject, 1}
    agents::Array{Agent, 1}
    width::Float64
    height::Float64

    ContinuousWorld(;width::Real=10, height::Real=10) = new(EnvironmentObject[], Agent[], Float64(width), Float64(height));
end

"""
    add_obstacle(e::ContinuousWorld, coordinates::AbstractVector)

Add to the world the polygonal obstacle with the vertices 'coordinates'.
"""
function add_obstacle(e::ContinuousWorld, coordinates::AbstractVector)
    push!(e.objects, PolygonObstacle(coordinates));
    nothing;
end

# The geometric tests of a PolygonObstacle assume a convex polygon.

# the sides of the polygon, as pairs of consecutive vertices
polygon_edges(o::PolygonObstacle) = zip(o.coordinates, vcat(o.coordinates[2:end], o.coordinates[1:1]));

# 1 if the vertices go counterclockwise, -1 otherwise
polygon_orientation(o::PolygonObstacle) =
    (sum((x1 * y2 - x2 * y1) for ((x1, y1), (x2, y2)) in polygon_edges(o)) > 0) ? 1 : -1;

"""
    polygon_entry(o::PolygonObstacle, p, q; eps=1e-9)

Return the fraction t of the segment p -> q at which it first enters the interior of the convex
polygon, or nothing if it never does (touching a side or a vertex is not entering).
"""
function polygon_entry(o::PolygonObstacle, p, q; eps::Float64=1e-9)
    # p + t (q - p) is inside iff a + t b > 0 for every side (Cyrus-Beck clipping)
    local orientation = polygon_orientation(o);
    local d = (q[1] - p[1], q[2] - p[2]);
    local lo, hi = 0.0, 1.0;
    for ((x1, y1), (x2, y2)) in polygon_edges(o)
        local ex, ey = x2 - x1, y2 - y1;
        local a = orientation * (ex * (p[2] - y1) - ey * (p[1] - x1));
        local b = orientation * (ex * d[2] - ey * d[1]);
        if (abs(b) < 1e-12)
            if (a <= eps)
                return nothing;
            end
        elseif (b > 0)
            lo = max(lo, (eps - a) / b);
        else
            hi = min(hi, (eps - a) / b);
        end
    end
    return (lo < hi - 1e-9) ? lo : nothing;
end

"""
    polygon_contains(o::PolygonObstacle, point)

Return whether the point is strictly inside the convex polygon.
"""
function polygon_contains(o::PolygonObstacle, point)
    local orientation = polygon_orientation(o);
    return all(orientation * ((x2 - x1) * (point[2] - y1) - (y2 - y1) * (point[1] - x1)) > 1e-9
                for ((x1, y1), (x2, y2)) in polygon_edges(o));
end

#=

    PolygonWorld is the navigation problem of exercise 3.9 as an environment (exercise 4.12):

    convex polygonal obstacles and a fixed goal. The percept is the array of the positions,

    relative to the agent, of the visible vertices, and an action is a vector: the agent moves

    along it until it first meets an obstacle. With probability 'error' the agent ends instead

    at another visible vertex chosen at random by 'rng' (or does not move, if there is none). An

    agent at the goal that returns the zero vector gains 1000 and is teleported to a random point

    outside the obstacles; every unit of distance costs 1. The environment counts the goals

    reached and the distance travelled.

=#
mutable struct PolygonWorld <: Environment
    objects::Array{EnvironmentObject, 1}
    agents::Array{Agent, 1}
    width::Float64
    height::Float64
    goal::Tuple{Float64, Float64}
    error::Float64
    rng::AbstractRNG
    goals_reached::Int64
    distance::Float64

    function PolygonWorld(polygons::AbstractVector, goal; width::Real=10, height::Real=10, error::Real=0.0,
                        rng::AbstractRNG=RandomDeviceInstance)
        local world = new(EnvironmentObject[], Agent[], Float64(width), Float64(height),
                        (Float64(goal[1]), Float64(goal[2])), Float64(error), rng, 0, 0.0);
        for polygon in polygons
            push!(world.objects, PolygonObstacle(polygon));
        end
        return world;
    end
end

# the PolygonObstacles of the world and all their vertices
polygon_obstacles(e::PolygonWorld) = PolygonObstacle[o for o in e.objects if (o isa PolygonObstacle)];

polygon_vertices(e::PolygonWorld) = [v for o in polygon_obstacles(e) for v in o.coordinates];

# can one go from p to q in a straight line without entering an obstacle?
polygon_visible(obstacles::AbstractVector, p, q) = all(polygon_entry(o, p, q) === nothing for o in obstacles);

"""
    visible_vertices(e::PolygonWorld, p)

Return the vertices of the obstacles that can be seen from the point p.
"""
visible_vertices(e::PolygonWorld, p) = [v for v in polygon_vertices(e) if polygon_visible(polygon_obstacles(e), p, v)];

# a random point of the world that is not inside an obstacle
function random_location(e::PolygonWorld)
    while (true)
        local point = (rand(e.rng) * e.width, rand(e.rng) * e.height);
        if (!any(polygon_contains(o, point) for o in polygon_obstacles(e)))
            return point;
        end
    end
end

default_location(e::PolygonWorld, obj::EnvironmentObject) = random_location(e);

function percept(e::PolygonWorld, a::EnvironmentAgent)
    local (x, y) = a.location;
    return [(vx - x, vy - y) for (vx, vy) in visible_vertices(e, a.location)];
end

execute_action(e::PolygonWorld, a::EnvironmentAgent, action::Nothing) = nothing;

function execute_action(e::PolygonWorld, a::EnvironmentAgent, action::Tuple{Any, Any})
    local p = a.location;
    if (action[1] == 0 && action[2] == 0)
        if (distance2(p, e.goal) < 1e-12)
            a.performance = a.performance + 1000;
            e.goals_reached = e.goals_reached + 1;
            a.location = random_location(e);
        end
        return nothing;
    end
    local q = (p[1] + action[1], p[2] + action[2]);
    if (rand(e.rng) < e.error)
        local others = [v for v in visible_vertices(e, p) if (distance2(v, q) > 1e-12 && v != p)];
        # the index is drawn from a float, the same on every version of Julia
        q = isempty(others) ? p : others[min(length(others), 1 + floor(Int64, rand(e.rng) * length(others)))];
    end
    local entries = [t for t in (polygon_entry(o, p, q) for o in polygon_obstacles(e)) if (t !== nothing)];
    local t = minimum(vcat([1.0], entries));
    local destination = (p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2]));
    local travelled = distance(p, destination);
    a.performance = a.performance - travelled;
    e.distance = e.distance + travelled;
    a.location = destination;
    return nothing;
end
