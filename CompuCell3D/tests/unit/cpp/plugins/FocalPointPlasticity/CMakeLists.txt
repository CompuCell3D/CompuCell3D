add_executable(cc3d_unit_focal_point_plasticity
    test_focal_point_plasticity_simulator.cpp
)

target_link_libraries(cc3d_unit_focal_point_plasticity
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::FocalPointPlasticity
)
cc3d_keep_plugin_registration(cc3d_unit_focal_point_plasticity CellTypeShared VolumeTrackerShared CenterOfMassShared FocalPointPlasticityShared)

gtest_discover_tests(cc3d_unit_focal_point_plasticity
    TEST_PREFIX cc3d_unit_focal_point_plasticity.
)

add_dependencies(cc3d_unit_all cc3d_unit_focal_point_plasticity)
