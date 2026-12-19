#include <gtest/gtest.h>

#include <CompuCell3D/plugins/OrientedContact/OrientedContactPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1), 2);
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
        testSim.addPluginData("CenterOfMass");
        testSim.addPluginData("MomentOfInertia");
        CC3DXMLElement *data = testSim.addPluginData("OrientedContact");
        auto addEnergy = [data](const std::string &type1, const std::string &type2, const std::string &value) {
            CC3DXMLElement *energy = data->attachElement("Energy", value);
            energy->attachAttribute("Type1", type1);
            energy->attachAttribute("Type2", type2);
        };
        addEnergy("Medium", "Medium", "0");
        addEnergy("A", "A", "3");
        addEnergy("A", "B", "7");
        addEnergy("A", "Medium", "5");
        testSim.initializeSimulator();
    }
}

TEST(OrientedContactPluginSimulatorTest, StoresSymmetricTypePairEnergies) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    OrientedContactPlugin *plugin = testSim.getPlugin<OrientedContactPlugin>("OrientedContact");
    ASSERT_NE(plugin, nullptr);
    CellG *cellA = testSim.createCell(Point3D(4, 5, 0), 1);
    CellG *cellB = testSim.createCell(Point3D(8, 5, 0), 2);

    EXPECT_DOUBLE_EQ(plugin->orientedContactEnergy(cellA, cellB), 7.0);
    EXPECT_DOUBLE_EQ(plugin->orientedContactEnergy(cellB, cellA), 7.0);
    EXPECT_DOUBLE_EQ(plugin->orientedContactEnergy(cellA, nullptr), 5.0);
}

TEST(OrientedContactPluginSimulatorTest, ReturnsZeroForUnchangedCellIdentity) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    OrientedContactPlugin *plugin = testSim.getPlugin<OrientedContactPlugin>("OrientedContact");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);

    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(5, 5, 0), cell, cell), 0.0);
}
