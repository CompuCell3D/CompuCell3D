add_executable(cc3d_unit_cluster_surface_tracker
    test_cluster_surface_tracker_simulator.cpp
)

target_link_libraries(cc3d_unit_cluster_surface_tracker
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::PixelTracker
        cc3d::ClusterSurfaceTracker
)
cc3d_keep_plugin_registration(cc3d_unit_cluster_surface_tracker CellTypeShared PixelTrackerShared ClusterSurfaceTrackerShared)

gtest_discover_tests(cc3d_unit_cluster_surface_tracker
    TEST_PREFIX cc3d_unit_cluster_surface_tracker.
)

add_dependencies(cc3d_unit_all cc3d_unit_cluster_surface_tracker)
