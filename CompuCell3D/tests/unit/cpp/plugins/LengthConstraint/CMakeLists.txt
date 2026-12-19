add_executable(cc3d_unit_length_constraint
    test_length_constraint_simulator.cpp
)

target_link_libraries(cc3d_unit_length_constraint
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::MomentOfInertia
        cc3d::LengthConstraint
)
cc3d_keep_plugin_registration(cc3d_unit_length_constraint CellTypeShared VolumeTrackerShared CenterOfMassShared MomentOfInertiaShared LengthConstraintShared)

gtest_discover_tests(cc3d_unit_length_constraint
    TEST_PREFIX cc3d_unit_length_constraint.
)

add_dependencies(cc3d_unit_all cc3d_unit_length_constraint)
