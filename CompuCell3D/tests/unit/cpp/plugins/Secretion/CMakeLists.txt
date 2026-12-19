add_executable(cc3d_unit_secretion_secretor
    test_secretion_secretor.cpp
)

target_link_libraries(cc3d_unit_secretion_secretor
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::PixelTracker
        cc3d::BoundaryPixelTracker
        cc3d::Secretion
)
cc3d_keep_plugin_registration(cc3d_unit_secretion_secretor CellTypeShared PixelTrackerShared BoundaryPixelTrackerShared SecretionShared)

gtest_discover_tests(cc3d_unit_secretion_secretor
    TEST_PREFIX cc3d_unit_secretion_secretor.
)

add_dependencies(cc3d_unit_all cc3d_unit_secretion_secretor)
