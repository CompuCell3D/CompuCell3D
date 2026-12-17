#include <gtest/gtest.h>

#include <CompuCell3D/plugins/BoundaryMonitor/BoundaryMonitorPlugin.h>
#include <CompuCell3D/Field3D/Array3D.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({
                                               {"Medium", 0},
                                               {"A",      1},
                                       });
        testSim.addPluginData("BoundaryMonitor");
        testSim.initializeSimulator();
    }
}

TEST(BoundaryMonitorPluginSimulatorTest, StartsWithNoBoundaryPixelsMarked) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    BoundaryMonitorPlugin *plugin = testSim.getPlugin<BoundaryMonitorPlugin>("BoundaryMonitor");
    ASSERT_NE(plugin, nullptr);
    ASSERT_NE(plugin->getBoundaryArray(), nullptr);

    EXPECT_EQ(plugin->getBoundaryArray()->get(Point3D(5, 5, 0)), 0);
    EXPECT_EQ(plugin->getBoundaryArray()->get(Point3D(6, 5, 0)), 0);
}

TEST(BoundaryMonitorPluginSimulatorTest, MarksChangedPixelAndAdjacentMediumAsBoundary) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    BoundaryMonitorPlugin *plugin = testSim.getPlugin<BoundaryMonitorPlugin>("BoundaryMonitor");
    ASSERT_NE(plugin, nullptr);

    const Point3D cellPoint(5, 5, 0);
    testSim.createCell(cellPoint, 1);

    Array3DCUDA<unsigned char> *boundaryArray = plugin->getBoundaryArray();
    ASSERT_NE(boundaryArray, nullptr);
    EXPECT_EQ(boundaryArray->get(cellPoint), 1);
    EXPECT_EQ(boundaryArray->get(Point3D(6, 5, 0)), 1);
    EXPECT_EQ(boundaryArray->get(Point3D(4, 5, 0)), 1);
    EXPECT_EQ(boundaryArray->get(Point3D(5, 6, 0)), 1);
    EXPECT_EQ(boundaryArray->get(Point3D(5, 4, 0)), 1);
}

TEST(BoundaryMonitorPluginSimulatorTest, IgnoresFieldChangeThatKeepsSameCell) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    BoundaryMonitorPlugin *plugin = testSim.getPlugin<BoundaryMonitorPlugin>("BoundaryMonitor");
    ASSERT_NE(plugin, nullptr);

    const Point3D cellPoint(5, 5, 0);
    CellG *cell = testSim.createCell(cellPoint, 1);
    Array3DCUDA<unsigned char> *boundaryArray = plugin->getBoundaryArray();
    ASSERT_NE(boundaryArray, nullptr);
    ASSERT_EQ(boundaryArray->get(cellPoint), 1);

    plugin->field3DChange(cellPoint, cell, cell);

    EXPECT_EQ(boundaryArray->get(cellPoint), 1);
    EXPECT_EQ(boundaryArray->get(Point3D(6, 5, 0)), 1);
}
