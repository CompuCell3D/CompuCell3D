add_executable(cc3d_unit_boundary_pixel_tracker
    test_boundary_pixel_tracker_simulator.cpp
)

target_link_libraries(cc3d_unit_boundary_pixel_tracker
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::BoundaryPixelTracker
)
cc3d_keep_plugin_registration(cc3d_unit_boundary_pixel_tracker CellTypeShared BoundaryPixelTrackerShared)

gtest_discover_tests(cc3d_unit_boundary_pixel_tracker
    TEST_PREFIX cc3d_unit_boundary_pixel_tracker.
)

add_dependencies(cc3d_unit_all cc3d_unit_boundary_pixel_tracker)
