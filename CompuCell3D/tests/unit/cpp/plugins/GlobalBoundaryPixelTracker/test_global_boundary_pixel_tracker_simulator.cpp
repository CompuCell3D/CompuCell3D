#include <gtest/gtest.h>

#include <CompuCell3D/plugins/GlobalBoundaryPixelTracker/GlobalBoundaryPixelTrackerPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}});
        testSim.addPluginData("GlobalBoundaryPixelTracker");
        testSim.initializeSimulator();
    }
}

TEST(GlobalBoundaryPixelTrackerPluginSimulatorTest, TracksPixelWhenCellIsCreated) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    const Point3D point(5, 5, 0);
    testSim.createCell(point, 1);
    auto *pixels = testSim.getPotts()->getBoundaryPixelSetPtr();

    EXPECT_EQ(pixels->count(point), 1u);
}

TEST(GlobalBoundaryPixelTrackerPluginSimulatorTest, OmitsInteriorPixelFromGlobalBoundary) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    const Point3D center(5, 5, 0);
    CellG *cell = testSim.createCell(center, 1, {Point3D(4, 5, 0), Point3D(6, 5, 0),
                                                Point3D(5, 4, 0), Point3D(5, 6, 0)});
    (void)cell;
    auto *pixels = testSim.getPotts()->getBoundaryPixelSetPtr();

    EXPECT_EQ(pixels->count(center), 0u);
}
