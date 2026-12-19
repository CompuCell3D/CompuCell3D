add_executable(cc3d_unit_moment_of_inertia
    test_moment_of_inertia_simulator.cpp
)

target_link_libraries(cc3d_unit_moment_of_inertia
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::MomentOfInertia
)
cc3d_keep_plugin_registration(cc3d_unit_moment_of_inertia CellTypeShared VolumeTrackerShared CenterOfMassShared MomentOfInertiaShared)

gtest_discover_tests(cc3d_unit_moment_of_inertia
    TEST_PREFIX cc3d_unit_moment_of_inertia.
)

add_dependencies(cc3d_unit_all cc3d_unit_moment_of_inertia)
