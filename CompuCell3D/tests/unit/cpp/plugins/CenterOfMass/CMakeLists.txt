add_executable(cc3d_unit_center_of_mass
    test_center_of_mass_simulator.cpp
)

target_link_libraries(cc3d_unit_center_of_mass
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
)
cc3d_keep_plugin_registration(cc3d_unit_center_of_mass CellTypeShared VolumeTrackerShared CenterOfMassShared)

gtest_discover_tests(cc3d_unit_center_of_mass
    TEST_PREFIX cc3d_unit_center_of_mass.
)

add_dependencies(cc3d_unit_all cc3d_unit_center_of_mass)
