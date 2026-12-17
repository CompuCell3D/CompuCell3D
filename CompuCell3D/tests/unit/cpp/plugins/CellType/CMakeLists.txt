add_executable(cc3d_unit_cell_type
    test_cell_type_simulator.cpp
)

target_link_libraries(cc3d_unit_cell_type
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
)
cc3d_keep_plugin_registration(cc3d_unit_cell_type CellTypeShared)

gtest_discover_tests(cc3d_unit_cell_type
    TEST_PREFIX cc3d_unit_cell_type.
)

add_dependencies(cc3d_unit_all cc3d_unit_cell_type)
