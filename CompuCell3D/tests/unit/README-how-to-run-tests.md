# Running Unit Tests

The supported configure, build, and CTest commands are maintained in
[`README.md`](README.md). Use that guide to avoid having two copies of the
Conda and platform-specific setup instructions drift apart.

For the full registered C++ unit and YAML conformance suite, build both
aggregate targets and run CTest:

```bash
cmake --build build-unit --target cc3d_unit_all cc3d_conformance_all -j4
ctest --test-dir build-unit --output-on-failure
```

The native tests currently cover selected Contact, Volume, Surface, and
tracker plugin behavior. This is an expanding test suite, not yet complete
unit coverage of all CC3D libraries and plugins.
