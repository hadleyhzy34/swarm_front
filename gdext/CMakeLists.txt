# Godot 4 GDExtension: exposes the headless core to the Godot client as `SimWorld`.
add_library(swarmfront_gdext SHARED
    src/register_types.cpp
    src/sim_world.cpp
    src/crowd_animator.cpp
)
target_link_libraries(swarmfront_gdext PRIVATE sf_core godot-cpp)

get_target_property(GODOTCPP_TARGET godot-cpp GODOTCPP_TARGET)
set(SF_GODOT_BIN "${PROJECT_SOURCE_DIR}/game/bin")

set_target_properties(swarmfront_gdext PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    PREFIX "lib"
    OUTPUT_NAME "swarmfront.${GODOTCPP_TARGET}"
    LIBRARY_OUTPUT_DIRECTORY "$<1:${SF_GODOT_BIN}>"
    RUNTIME_OUTPUT_DIRECTORY "$<1:${SF_GODOT_BIN}>"
)
