# Unit and conformance tests are enabled from the top-level CMakeLists.txt
# when COMPUCELL3D_TEST is ON.
#
# Current targets live under cpp/. Python orchestration is planned but is not
# currently wired into the build.

add_subdirectory(cpp)
