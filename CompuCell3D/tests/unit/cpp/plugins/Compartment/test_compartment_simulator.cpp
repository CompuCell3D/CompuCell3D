#include <gtest/gtest.h>
#include <stdexcept>

#include <CompuCell3D/plugins/Compartment/CompartmentPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void addEnergy(CC3DXMLElement *pluginData, const char *elementName, const char *type1, const char *type2,
                   double energy) {
        CC3DXMLElement *element = pluginData->attachElement(elementName, std::to_string(energy));
        element->attachAttribute("Type1", type1);
        element->attachAttribute("Type2", type2);
    }

    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({
                                               {"Medium", 0},
                                               {"A",      1},
                                               {"B",      2},
                                       });

        CC3DXMLElement *compartmentData = testSim.addPluginData("ContactCompartment");
        addEnergy(compartmentData, "Energy", "Medium", "A", 1.0);
        addEnergy(compartmentData, "Energy", "A", "B", 11.0);
        addEnergy(compartmentData, "InternalEnergy", "A", "B", 7.0);
        testSim.initializeSimulator();
    }

    double energyForClusterRelation(CC3DTestSimulator &testSim, long newClusterId, long neighborClusterId) {
        CellG *newCell = testSim.getPotts()->createCell(newClusterId);
        newCell->type = 1;
        testSim.getCellField()->set(Point3D(3, 5, 0), newCell);
        CellG *neighborCell = testSim.getPotts()->createCell(neighborClusterId);
        neighborCell->type = 2;
        testSim.getCellField()->set(Point3D(6, 5, 0), neighborCell);

        CompartmentPlugin *plugin = testSim.getPlugin<CompartmentPlugin>("ContactCompartment");
        if (!plugin) {
            throw std::runtime_error("Compartment plugin was not registered");
        }
        EXPECT_DOUBLE_EQ(plugin->contactEnergy(newCell, nullptr), 1.0);
        EXPECT_DOUBLE_EQ(plugin->contactEnergy(newCell, neighborCell), 11.0);
        EXPECT_DOUBLE_EQ(plugin->internalEnergy(newCell, neighborCell), 7.0);
        return plugin->changeEnergy(Point3D(5, 5, 0), newCell, nullptr);
    }
}

TEST(CompartmentPluginSimulatorTest, UsesInternalEnergyBetweenCompartmentsInOneCluster) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    // One same-cluster neighbor contributes internal energy 7; three medium neighbors contribute contact energy 1.
    EXPECT_DOUBLE_EQ(energyForClusterRelation(testSim, 51, 51), 10.0);
}

TEST(CompartmentPluginSimulatorTest, UsesContactEnergyBetweenDifferentClusters) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    // One external cluster neighbor contributes contact energy 11; three medium neighbors contribute 1 each.
    EXPECT_DOUBLE_EQ(energyForClusterRelation(testSim, 51, 52), 14.0);
}
