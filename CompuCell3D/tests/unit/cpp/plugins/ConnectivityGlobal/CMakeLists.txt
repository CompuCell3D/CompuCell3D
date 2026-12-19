add_executable(cc3d_unit_connectivity_global
    test_connectivity_global_simulator.cpp
)

target_link_libraries(cc3d_unit_connectivity_global
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::ConnectivityGlobal
)
cc3d_keep_plugin_registration(cc3d_unit_connectivity_global CellTypeShared VolumeTrackerShared ConnectivityGlobalShared)

gtest_discover_tests(cc3d_unit_connectivity_global
    TEST_PREFIX cc3d_unit_connectivity_global.
)

add_dependencies(cc3d_unit_all cc3d_unit_connectivity_global)
