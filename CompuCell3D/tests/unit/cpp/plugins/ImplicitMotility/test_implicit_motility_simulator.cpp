#include <gtest/gtest.h>

#include <CompuCell3D/plugins/ImplicitMotility/ImplicitMotilityPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}});
        CC3DXMLElement *data = testSim.addPluginData("ImplicitMotility");
        CC3DXMLElement *parameters = data->attachElement("MotilityEnergyParameters");
        parameters->attachAttribute("CellType", "A");
        parameters->attachAttribute("LambdaMotility", "2");
        testSim.initializeSimulator();
    }
}

TEST(ImplicitMotilityPluginSimulatorTest, FavorsCopyAlongConfiguredBiasDirection) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    ImplicitMotilityPlugin *plugin = testSim.getPlugin<ImplicitMotilityPlugin>("ImplicitMotility");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);
    cell->biasVecX = 1.0;

    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(6, 5, 0), cell, nullptr), -2.0);
}

TEST(ImplicitMotilityPluginSimulatorTest, ReturnsZeroWhenCopyDoesNotChangeCellIdentity) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    ImplicitMotilityPlugin *plugin = testSim.getPlugin<ImplicitMotilityPlugin>("ImplicitMotility");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);

    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(5, 5, 0), cell, cell), 0.0);
}
