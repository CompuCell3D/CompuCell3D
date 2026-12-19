add_executable(cc3d_unit_curvature_calculator
    test_curvature_calculator_simulator.cpp
)

target_link_libraries(cc3d_unit_curvature_calculator
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::CurvatureCalculator
        cc3d::NeighborTracker
        cc3d::BoundaryPixelTracker
)
cc3d_keep_plugin_registration(cc3d_unit_curvature_calculator CellTypeShared CurvatureCalculatorShared NeighborTrackerShared BoundaryPixelTrackerShared)

gtest_discover_tests(cc3d_unit_curvature_calculator
    TEST_PREFIX cc3d_unit_curvature_calculator.
)

add_dependencies(cc3d_unit_all cc3d_unit_curvature_calculator)
