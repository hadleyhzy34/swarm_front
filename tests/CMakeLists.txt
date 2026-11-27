add_executable(sf_tests test_core.cpp)
target_link_libraries(sf_tests PRIVATE sf_core)
target_compile_definitions(sf_tests PRIVATE SF_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME sf_tests COMMAND sf_tests)

add_executable(sf_bench bench.cpp)
target_link_libraries(sf_bench PRIVATE sf_core)
