add_executable(cc3d_unit_chemotaxis
    test_chemotaxis_simulator.cpp
)

target_link_libraries(cc3d_unit_chemotaxis
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::Chemotaxis
)
cc3d_keep_plugin_registration(cc3d_unit_chemotaxis CellTypeShared VolumeTrackerShared CenterOfMassShared ChemotaxisShared)

gtest_discover_tests(cc3d_unit_chemotaxis
    TEST_PREFIX cc3d_unit_chemotaxis.
)

add_dependencies(cc3d_unit_all cc3d_unit_chemotaxis)
