add_executable(cc3d_unit_potts3d
    test_potts3d.cpp
)

target_link_libraries(cc3d_unit_potts3d
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::GlobalBoundaryPixelTracker
)
cc3d_keep_plugin_registration(cc3d_unit_potts3d CellTypeShared GlobalBoundaryPixelTrackerShared)

gtest_discover_tests(cc3d_unit_potts3d
    TEST_PREFIX cc3d_unit_potts3d.
)

add_dependencies(cc3d_unit_all cc3d_unit_potts3d)
