#include <gtest/gtest.h>

#include <CompuCell3D/plugins/BoundaryPixelTracker/BoundaryPixelTrackerPlugin.h>

#include <set>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({
                                               {"Medium", 0},
                                               {"A",      1},
                                               {"B",      2},
                                       });
        testSim.addPluginData("BoundaryPixelTracker");
        testSim.initializeSimulator();
    }

    bool containsPixel(const std::set<BoundaryPixelTrackerData> &pixels, const Point3D &point) {
        return pixels.find(BoundaryPixelTrackerData(point)) != pixels.end();
    }
}

TEST(BoundaryPixelTrackerPluginSimulatorTest, TracksNewCellBoundaryPixel) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    BoundaryPixelTrackerPlugin *plugin = testSim.getPlugin<BoundaryPixelTrackerPlugin>("BoundaryPixelTracker");
    ASSERT_NE(plugin, nullptr);

    const Point3D point(5, 5, 0);
    CellG *cell = testSim.createCell(point, 1);
    std::set<BoundaryPixelTrackerData> *pixels = plugin->getPixelSetForNeighborOrderPtr(cell, 1);
    ASSERT_NE(pixels, nullptr);

    ASSERT_EQ(pixels->size(), 1);
    EXPECT_TRUE(containsPixel(*pixels, point));
}

TEST(BoundaryPixelTrackerPluginSimulatorTest, TracksAdjacentPixelsInTheSameCell) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    BoundaryPixelTrackerPlugin *plugin = testSim.getPlugin<BoundaryPixelTrackerPlugin>("BoundaryPixelTracker");
    ASSERT_NE(plugin, nullptr);

    const Point3D firstPoint(5, 5, 0);
    const Point3D secondPoint(6, 5, 0);
    CellG *cell = testSim.createCell(firstPoint, 1);
    testSim.getCellField()->set(secondPoint, cell);

    std::set<BoundaryPixelTrackerData> *pixels = plugin->getPixelSetForNeighborOrderPtr(cell, 1);
    ASSERT_NE(pixels, nullptr);
    ASSERT_EQ(pixels->size(), 2);
    EXPECT_TRUE(containsPixel(*pixels, firstPoint));
    EXPECT_TRUE(containsPixel(*pixels, secondPoint));
}

TEST(BoundaryPixelTrackerPluginSimulatorTest, RemovesPixelWhenCellLosesItToMedium) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    BoundaryPixelTrackerPlugin *plugin = testSim.getPlugin<BoundaryPixelTrackerPlugin>("BoundaryPixelTracker");
    ASSERT_NE(plugin, nullptr);

    const Point3D point(5, 5, 0);
    CellG *cell = testSim.createCell(point, 1);
    std::set<BoundaryPixelTrackerData> *pixels = plugin->getPixelSetForNeighborOrderPtr(cell, 1);
    ASSERT_NE(pixels, nullptr);
    ASSERT_TRUE(containsPixel(*pixels, point));

    testSim.getCellField()->set(point, nullptr);

    EXPECT_TRUE(pixels->empty());
}
