add_executable(cc3d_unit_neighbor_tracker
    test_neighbor_tracker_simulator.cpp
)

target_link_libraries(cc3d_unit_neighbor_tracker
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::NeighborTracker
)
cc3d_keep_plugin_registration(cc3d_unit_neighbor_tracker CellTypeShared NeighborTrackerShared)

gtest_discover_tests(cc3d_unit_neighbor_tracker
    TEST_PREFIX cc3d_unit_neighbor_tracker.
)

add_dependencies(cc3d_unit_all cc3d_unit_neighbor_tracker)
