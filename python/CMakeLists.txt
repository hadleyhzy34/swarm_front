# Python module `swarmfront._swarmfront` (nanobind). Configure with the project venv:
#   cmake -S . -B build -DSF_BUILD_PYTHON=ON -DPython_EXECUTABLE=$PWD/.venv/bin/python
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_swarmfront NB_STATIC src/bindings.cpp)
target_link_libraries(_swarmfront PRIVATE sf_core)
# Write the module next to the package's __init__.py so `import swarmfront` works with PYTHONPATH=python.
set_target_properties(_swarmfront PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/swarmfront")
