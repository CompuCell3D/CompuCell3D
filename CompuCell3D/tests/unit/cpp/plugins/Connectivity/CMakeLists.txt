add_executable(cc3d_unit_connectivity
    test_connectivity_simulator.cpp
)

target_link_libraries(cc3d_unit_connectivity
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::Connectivity
)
cc3d_keep_plugin_registration(cc3d_unit_connectivity CellTypeShared ConnectivityShared)

gtest_discover_tests(cc3d_unit_connectivity
    TEST_PREFIX cc3d_unit_connectivity.
)

add_dependencies(cc3d_unit_all cc3d_unit_connectivity)
