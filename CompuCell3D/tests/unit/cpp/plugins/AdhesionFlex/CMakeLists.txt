add_executable(cc3d_unit_adhesion_flex
    test_adhesion_flex_simulator.cpp
)

target_link_libraries(cc3d_unit_adhesion_flex
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::AdhesionFlex
)
cc3d_keep_plugin_registration(cc3d_unit_adhesion_flex CellTypeShared AdhesionFlexShared)

gtest_discover_tests(cc3d_unit_adhesion_flex
    TEST_PREFIX cc3d_unit_adhesion_flex.
)

add_dependencies(cc3d_unit_all cc3d_unit_adhesion_flex)
