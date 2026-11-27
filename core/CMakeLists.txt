# Headless simulation core. No engine dependencies: links into the Godot extension,
# the tests/benchmarks, and (next phase) Python bindings for training.
add_library(sf_core STATIC
    src/map.cpp
    src/map_spec.cpp
    src/unit_types.cpp
    src/pathfinding.cpp
    src/world.cpp
    src/game.cpp
    src/obs.cpp
    src/env.cpp
    src/spawn.cpp
    src/body_env.cpp
    src/json.cpp
    src/unit_loader.cpp
)
target_include_directories(sf_core PUBLIC include)
set_target_properties(sf_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(sf_core PRIVATE
    $<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-Wall -Wextra -Wno-unused-parameter>
)
