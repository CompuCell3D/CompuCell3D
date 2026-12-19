add_executable(cc3d_unit_oriented_growth
    test_oriented_growth_simulator.cpp
)

target_link_libraries(cc3d_unit_oriented_growth
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::OrientedGrowth
)
cc3d_keep_plugin_registration(cc3d_unit_oriented_growth CellTypeShared VolumeTrackerShared CenterOfMassShared OrientedGrowthShared)

gtest_discover_tests(cc3d_unit_oriented_growth
    TEST_PREFIX cc3d_unit_oriented_growth.
)

add_dependencies(cc3d_unit_all cc3d_unit_oriented_growth)
