#include <gtest/gtest.h>

#include <CompuCell3D/plugins/ExternalPotential/ExternalPotentialPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 3));
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
        testSim.addPluginData("CenterOfMass");
        CC3DXMLElement *data = testSim.addPluginData("ExternalPotential");
        data->attachElement("Algorithm", "PixelBased");
        CC3DXMLElement *parameters = data->attachElement("ExternalPotentialParameters");
        parameters->attachAttribute("CellType", "A");
        parameters->attachAttribute("x", "2");
        parameters->attachAttribute("y", "0");
        parameters->attachAttribute("z", "0");
        testSim.initializeSimulator();
    }
}

TEST(ExternalPotentialPluginSimulatorTest, InitializesTypeSpecificPotentialConfiguration) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    ExternalPotentialPlugin *plugin = testSim.getPlugin<ExternalPotentialPlugin>("ExternalPotential");
    ASSERT_NE(plugin, nullptr);
    EXPECT_EQ(plugin->steerableName(), "ExternalPotential");
    EXPECT_EQ(plugin->toString(), "ExternalPotential");
}

TEST(ExternalPotentialPluginSimulatorTest, AppliesConfiguredCellTypePotential) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    ExternalPotentialPlugin *plugin = testSim.getPlugin<ExternalPotentialPlugin>("ExternalPotential");
    ASSERT_NE(plugin, nullptr);
    const Point3D copyPoint(5, 5, 1);
    CellG *cellA = testSim.createCell(Point3D(6, 5, 1), 1);

    EXPECT_DOUBLE_EQ(plugin->changeEnergy(copyPoint, cellA, nullptr), -2.0);
}

TEST(ExternalPotentialPluginSimulatorTest, IgnoresCellTypesWithoutConfiguredPotential) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    ExternalPotentialPlugin *plugin = testSim.getPlugin<ExternalPotentialPlugin>("ExternalPotential");
    ASSERT_NE(plugin, nullptr);
    CellG *cellB = testSim.createCell(Point3D(6, 5, 1), 2);

    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(5, 5, 1), cellB, nullptr), 0.0);
}
