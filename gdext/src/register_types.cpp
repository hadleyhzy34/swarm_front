#include <gdextension_interface.h>

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/defs.hpp>
#include <godot_cpp/godot.hpp>

#include "crowd_animator.h"
#include "sim_world.h"

using namespace godot;

static void initialize_swarmfront(ModuleInitializationLevel level) {
    if (level != MODULE_INITIALIZATION_LEVEL_SCENE) return;
    GDREGISTER_CLASS(SimWorld);
    GDREGISTER_CLASS(CrowdAnimator);
}

static void uninitialize_swarmfront(ModuleInitializationLevel level) {}

extern "C" {
GDExtensionBool GDE_EXPORT swarmfront_library_init(GDExtensionInterfaceGetProcAddress get_proc_address,
                                                   GDExtensionClassLibraryPtr library,
                                                   GDExtensionInitialization* r_initialization) {
    GDExtensionBinding::InitObject init_obj(get_proc_address, library, r_initialization);
    init_obj.register_initializer(initialize_swarmfront);
    init_obj.register_terminator(uninitialize_swarmfront);
    init_obj.set_minimum_library_initialization_level(MODULE_INITIALIZATION_LEVEL_SCENE);
    return init_obj.init();
}
}
