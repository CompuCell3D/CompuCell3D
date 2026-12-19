# Native C++ unit and conformance test targets.
#
# Aggregate build targets:
#   cc3d_unit_fixtures
#   cc3d_unit_contact
#   cc3d_unit_volume
#   cc3d_unit_surface

add_library(cc3d_unit_test_defaults INTERFACE)
target_compile_features(cc3d_unit_test_defaults INTERFACE cxx_std_17)
if(APPLE)
    # CompuCellLib uses dynamic_lookup for Python symbols on macOS. Keep
    # libpython loaded in the unit test process even when the linker sees no
    # direct Python references in the executable itself.
    target_link_options(cc3d_unit_test_defaults INTERFACE
        "LINKER:-needed_library,$<TARGET_FILE:Python3::Python>"
    )
else()
    target_link_libraries(cc3d_unit_test_defaults INTERFACE Python3::Python)
endif()

function(cc3d_keep_plugin_registration target)
    if(APPLE)
        foreach(plugin_target IN LISTS ARGN)
            target_link_options(${target} PRIVATE
                "LINKER:-needed_library,$<TARGET_FILE:${plugin_target}>"
            )
        endforeach()
    endif()
endfunction()

set_target_properties(cc3d_unit_test_defaults PROPERTIES
    CXX_EXTENSIONS OFF
)

add_custom_target(cc3d_unit_all)
add_custom_target(cc3d_conformance_all)

add_subdirectory(fixtures)
add_subdirectory(conformance)
add_subdirectory(core)
add_subdirectory(plugins)

if(TARGET TestsPDESolvers)
    add_dependencies(cc3d_unit_all TestsPDESolvers)
endif()
