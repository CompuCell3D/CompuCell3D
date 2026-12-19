add_executable(cc3d_unit_contact_internal
    test_contact_internal_simulator.cpp
)

target_link_libraries(cc3d_unit_contact_internal
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::ContactInternal
)
cc3d_keep_plugin_registration(cc3d_unit_contact_internal CellTypeShared ContactInternalShared)

gtest_discover_tests(cc3d_unit_contact_internal
    TEST_PREFIX cc3d_unit_contact_internal.
)

add_dependencies(cc3d_unit_all cc3d_unit_contact_internal)
