add_executable(cc3d_unit_cell_type_monitor
    test_cell_type_monitor_simulator.cpp
)

target_link_libraries(cc3d_unit_cell_type_monitor
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::CellTypeMonitor
)
cc3d_keep_plugin_registration(cc3d_unit_cell_type_monitor CellTypeShared CellTypeMonitorShared)

gtest_discover_tests(cc3d_unit_cell_type_monitor
    TEST_PREFIX cc3d_unit_cell_type_monitor.
)

add_dependencies(cc3d_unit_all cc3d_unit_cell_type_monitor)
