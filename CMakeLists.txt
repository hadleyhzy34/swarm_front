cmake_minimum_required(VERSION 3.24)

if(APPLE AND NOT CMAKE_OSX_ARCHITECTURES)
    set(CMAKE_OSX_ARCHITECTURES "${CMAKE_HOST_SYSTEM_PROCESSOR}" CACHE STRING "" FORCE)
endif()

project(swarmfront LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(SF_BUILD_TESTS "Build core unit tests and benchmark" ON)
option(SF_BUILD_GDEXT "Build the Godot GDExtension" ON)
option(SF_BUILD_PYTHON "Build the Python module (needs the uv venv: see python/CMakeLists.txt)" OFF)

add_subdirectory(core)

if(SF_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(SF_BUILD_GDEXT)
    add_subdirectory(third_party/godot-cpp EXCLUDE_FROM_ALL)
    add_subdirectory(gdext)
endif()

if(SF_BUILD_PYTHON)
    add_subdirectory(python)
endif()
