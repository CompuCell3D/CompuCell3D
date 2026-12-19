add_executable(cc3d_unit_curvature
    test_curvature_simulator.cpp
)

target_link_libraries(cc3d_unit_curvature
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::Curvature
)
cc3d_keep_plugin_registration(cc3d_unit_curvature CellTypeShared VolumeTrackerShared CenterOfMassShared CurvatureShared)

gtest_discover_tests(cc3d_unit_curvature
    TEST_PREFIX cc3d_unit_curvature.
)

add_dependencies(cc3d_unit_all cc3d_unit_curvature)
