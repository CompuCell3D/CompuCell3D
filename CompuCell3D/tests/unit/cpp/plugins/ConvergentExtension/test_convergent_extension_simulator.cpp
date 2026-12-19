#include <gtest/gtest.h>

#include <CompuCell3D/plugins/ConvergentExtension/ConvergentExtensionPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

TEST(ConvergentExtensionPluginSimulatorTest, IgnoresNeighborsWithUnconfiguredTypes) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
    testSim.addPluginData("VolumeTracker");
    testSim.addPluginData("CenterOfMass");
    testSim.addPluginData("MomentOfInertia");
    testSim.addPluginData("MomentOfInertia");
    CC3DXMLElement *pluginData = testSim.addPluginData("ConvergentExtension");
    CC3DXMLElement *alpha = pluginData->attachElement("Alpha", "1.5");
    alpha->attachAttribute("Type", "A");
    testSim.initializeSimulator();

    CellG *neighbor = testSim.createCell(Point3D(6, 5, 0), 2);
    CellG *newCell = testSim.createCell(Point3D(3, 5, 0), 1, {Point3D(4, 5, 0)});
    ConvergentExtensionPlugin *plugin = testSim.getPlugin<ConvergentExtensionPlugin>("ConvergentExtension");
    ASSERT_NE(plugin, nullptr);

    // Type B has no Alpha coefficient, so its contact contributes nothing.
    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(5, 5, 0), newCell, nullptr), 0.0);
    EXPECT_NE(neighbor, nullptr);
}
