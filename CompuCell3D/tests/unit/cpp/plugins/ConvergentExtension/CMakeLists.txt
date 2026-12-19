add_executable(cc3d_unit_convergent_extension
    test_convergent_extension_simulator.cpp
)

target_link_libraries(cc3d_unit_convergent_extension
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::MomentOfInertia
        cc3d::ConvergentExtension
)
cc3d_keep_plugin_registration(cc3d_unit_convergent_extension CellTypeShared VolumeTrackerShared CenterOfMassShared MomentOfInertiaShared ConvergentExtensionShared)

gtest_discover_tests(cc3d_unit_convergent_extension
    TEST_PREFIX cc3d_unit_convergent_extension.
)

add_dependencies(cc3d_unit_all cc3d_unit_convergent_extension)
