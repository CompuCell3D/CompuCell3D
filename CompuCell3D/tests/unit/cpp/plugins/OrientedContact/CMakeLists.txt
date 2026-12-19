add_executable(cc3d_unit_oriented_contact
    test_oriented_contact_simulator.cpp
)

target_link_libraries(cc3d_unit_oriented_contact
    PRIVATE
        cc3d_unit_test_defaults
        cc3d_unit_fixtures
        GTest::gtest
        GTest::gtest_main
        cc3d::CellType
        cc3d::VolumeTracker
        cc3d::CenterOfMass
        cc3d::MomentOfInertia
        cc3d::OrientedContact
)
cc3d_keep_plugin_registration(cc3d_unit_oriented_contact CellTypeShared VolumeTrackerShared CenterOfMassShared MomentOfInertiaShared OrientedContactShared)

gtest_discover_tests(cc3d_unit_oriented_contact
    TEST_PREFIX cc3d_unit_oriented_contact.
)

add_dependencies(cc3d_unit_all cc3d_unit_oriented_contact)
