add_executable(cc3d_unit_cluster_surface
    test_cluster_surface_simulator.cpp
)

target_link_libraries(cc3d_unit_cluster_surface
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::PixelTracker
        cc3d::ClusterSurfaceTracker
        cc3d::ClusterSurface
)
cc3d_keep_plugin_registration(cc3d_unit_cluster_surface CellTypeShared PixelTrackerShared ClusterSurfaceTrackerShared ClusterSurfaceShared)

gtest_discover_tests(cc3d_unit_cluster_surface
    TEST_PREFIX cc3d_unit_cluster_surface.
)

add_dependencies(cc3d_unit_all cc3d_unit_cluster_surface)
