#include <gtest/gtest.h>

#include <CompuCell3D/plugins/ContactInternal/ContactInternalPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

TEST(ContactInternalPluginSimulatorTest, AddsEnergyForSameClusterCompartments) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
    CC3DXMLElement *pluginData = testSim.addPluginData("ContactInternal");
    CC3DXMLElement *energy = pluginData->attachElement("Energy", "2.5");
    energy->attachAttribute("Type1", "A");
    energy->attachAttribute("Type2", "B");
    testSim.initializeSimulator();

    CellG *newCompartment = testSim.getPotts()->createCell(17);
    newCompartment->type = 1;
    CellG *sameClusterNeighbor = testSim.getPotts()->createCell(17);
    sameClusterNeighbor->type = 2;
    CellG *oldCell = testSim.getPotts()->createCell(23);
    oldCell->type = 1;
    testSim.getCellField()->set(Point3D(3, 5, 0), newCompartment);
    testSim.getCellField()->set(Point3D(4, 5, 0), sameClusterNeighbor);
    testSim.getCellField()->set(Point3D(6, 5, 0), oldCell);

    ContactInternalPlugin *plugin = testSim.getPlugin<ContactInternalPlugin>("ContactInternal");
    ASSERT_NE(plugin, nullptr);
    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(5, 5, 0), newCompartment, oldCell), 2.5);
}
