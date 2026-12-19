#include <gtest/gtest.h>

#include <CompuCell3D/plugins/Connectivity/ConnectivityPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

TEST(ConnectivityPluginSimulatorTest, BlocksBridgeRemovalIn2D) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
    testSim.addPluginData("Connectivity");
    testSim.initializeSimulator();

    CellG *targetCell = testSim.createCell(Point3D(4, 5, 0), 1,
                                           {Point3D(5, 5, 0), Point3D(6, 5, 0)});
    CellG *sourceCell = testSim.createCell(Point3D(5, 4, 0), 2, {Point3D(6, 4, 0)});
    const Point3D copyPoint(5, 5, 0);

    ConnectivityPlugin *plugin = testSim.getPlugin<ConnectivityPlugin>("Connectivity");
    ASSERT_NE(plugin, nullptr);
    EXPECT_GT(plugin->changeEnergy(copyPoint, sourceCell, targetCell), 0.0);
    EXPECT_EQ(testSim.getCellField()->get(copyPoint), targetCell);
}
