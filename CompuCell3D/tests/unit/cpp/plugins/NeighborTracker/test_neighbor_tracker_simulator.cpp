#include <gtest/gtest.h>

#include <CompuCell3D/plugins/NeighborTracker/NeighborTrackerPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
        testSim.addPluginData("NeighborTracker");
        testSim.initializeSimulator();
    }

    int sharedSurfaceArea(NeighborTrackerPlugin *plugin, CellG *cell, CellG *neighbor) {
        auto &neighbors = plugin->getNeighborTrackerAccessorPtr()->get(cell->extraAttribPtr)->cellNeighbors;
        auto it = neighbors.find(NeighborSurfaceData(neighbor));
        return it == neighbors.end() ? 0 : it->commonSurfaceArea;
    }
}

TEST(NeighborTrackerPluginSimulatorTest, TracksSharedSurfaceWithCellsAndMedium) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    NeighborTrackerPlugin *plugin = testSim.getPlugin<NeighborTrackerPlugin>("NeighborTracker");
    ASSERT_NE(plugin, nullptr);
    CellG *cellA = testSim.createCell(Point3D(5, 5, 0), 1);
    CellG *cellB = testSim.createCell(Point3D(6, 5, 0), 2);

    EXPECT_EQ(sharedSurfaceArea(plugin, cellA, cellB), 1);
    EXPECT_EQ(sharedSurfaceArea(plugin, cellB, cellA), 1);
    EXPECT_EQ(sharedSurfaceArea(plugin, cellA, nullptr), 3);
    EXPECT_EQ(sharedSurfaceArea(plugin, cellB, nullptr), 3);
}

TEST(NeighborTrackerPluginSimulatorTest, UpdatesSharedSurfaceWhenCellLosesPixelToMedium) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    NeighborTrackerPlugin *plugin = testSim.getPlugin<NeighborTrackerPlugin>("NeighborTracker");
    ASSERT_NE(plugin, nullptr);
    CellG *cellA = testSim.createCell(Point3D(5, 5, 0), 1);
    CellG *cellB = testSim.createCell(Point3D(6, 5, 0), 2);
    ASSERT_EQ(sharedSurfaceArea(plugin, cellA, cellB), 1);

    testSim.getCellField()->set(Point3D(6, 5, 0), nullptr);

    EXPECT_EQ(sharedSurfaceArea(plugin, cellA, cellB), 0);
    EXPECT_EQ(sharedSurfaceArea(plugin, cellA, nullptr), 4);
}
