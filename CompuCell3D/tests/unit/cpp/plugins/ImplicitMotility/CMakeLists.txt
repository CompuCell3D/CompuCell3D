add_executable(cc3d_unit_implicit_motility
    test_implicit_motility_simulator.cpp
)

target_link_libraries(cc3d_unit_implicit_motility
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::BiasVectorSteppable
        cc3d::ImplicitMotility
)
cc3d_keep_plugin_registration(cc3d_unit_implicit_motility CellTypeShared VolumeTrackerShared CenterOfMassShared BiasVectorSteppableShared ImplicitMotilityShared)

gtest_discover_tests(cc3d_unit_implicit_motility
    TEST_PREFIX cc3d_unit_implicit_motility.
)

add_dependencies(cc3d_unit_all cc3d_unit_implicit_motility)
