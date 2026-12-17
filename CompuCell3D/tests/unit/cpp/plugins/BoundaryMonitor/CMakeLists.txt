add_executable(cc3d_unit_boundary_monitor
    test_boundary_monitor_simulator.cpp
)

target_link_libraries(cc3d_unit_boundary_monitor
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::BoundaryMonitor
)
cc3d_keep_plugin_registration(cc3d_unit_boundary_monitor CellTypeShared BoundaryMonitorShared)

gtest_discover_tests(cc3d_unit_boundary_monitor
    TEST_PREFIX cc3d_unit_boundary_monitor.
)

add_dependencies(cc3d_unit_all cc3d_unit_boundary_monitor)
