add_executable(cc3d_unit_simulator
    test_simulator.cpp
)

target_link_libraries(cc3d_unit_simulator
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
)

gtest_discover_tests(cc3d_unit_simulator
    TEST_PREFIX cc3d_unit_simulator.
)

add_dependencies(cc3d_unit_all cc3d_unit_simulator)
