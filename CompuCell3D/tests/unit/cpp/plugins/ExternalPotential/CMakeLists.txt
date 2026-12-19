add_executable(cc3d_unit_external_potential
    test_external_potential_simulator.cpp
)

target_link_libraries(cc3d_unit_external_potential
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::ExternalPotential
)
cc3d_keep_plugin_registration(cc3d_unit_external_potential CellTypeShared VolumeTrackerShared CenterOfMassShared ExternalPotentialShared)

gtest_discover_tests(cc3d_unit_external_potential
    TEST_PREFIX cc3d_unit_external_potential.
)

add_dependencies(cc3d_unit_all cc3d_unit_external_potential)
