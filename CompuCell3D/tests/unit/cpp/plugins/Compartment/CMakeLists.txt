add_executable(cc3d_unit_compartment
    test_compartment_simulator.cpp
)

target_link_libraries(cc3d_unit_compartment
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::Compartment
)
cc3d_keep_plugin_registration(cc3d_unit_compartment CellTypeShared CompartmentShared)

gtest_discover_tests(cc3d_unit_compartment
    TEST_PREFIX cc3d_unit_compartment.
)

add_dependencies(cc3d_unit_all cc3d_unit_compartment)
