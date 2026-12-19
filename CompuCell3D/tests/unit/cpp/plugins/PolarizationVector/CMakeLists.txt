add_executable(cc3d_unit_polarization_vector
    test_polarization_vector_simulator.cpp
)

target_link_libraries(cc3d_unit_polarization_vector
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::PolarizationVector
)
cc3d_keep_plugin_registration(cc3d_unit_polarization_vector CellTypeShared PolarizationVectorShared)

gtest_discover_tests(cc3d_unit_polarization_vector
    TEST_PREFIX cc3d_unit_polarization_vector.
)

add_dependencies(cc3d_unit_all cc3d_unit_polarization_vector)
