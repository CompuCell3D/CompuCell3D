#include <gtest/gtest.h>

#include <CompuCell3D/plugins/FocalPointPlasticity/FocalPointPlasticityPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(20, 20, 1), 2);
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
        testSim.addPluginData("CenterOfMass");
        CC3DXMLElement *data = testSim.addPluginData("FocalPointPlasticity");
        data->attachElement("Local");
        testSim.initializeSimulator();
    }
}

TEST(FocalPointPlasticityPluginSimulatorTest, CreatesAndDeletesCellCellLink) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    FocalPointPlasticityPlugin *plugin = testSim.getPlugin<FocalPointPlasticityPlugin>("FocalPointPlasticity");
    ASSERT_NE(plugin, nullptr);
    CellG *cellA = testSim.createCell(Point3D(4, 5, 0), 1);
    CellG *cellB = testSim.createCell(Point3D(8, 5, 0), 2);

    plugin->createFocalPointPlasticityLink(cellA, cellB, 2.0, 1.0, 10.0);
    ASSERT_EQ(plugin->getFPPLinkCount(), 1u);
    ASSERT_EQ(plugin->getFPPLinkCount(cellA), 1u);
    ASSERT_NE(plugin->getFPPLinkByCells(cellB, cellA), nullptr);
    EXPECT_DOUBLE_EQ(plugin->getPlasticityParametersLambdaDistance(cellA, cellB), 2.0);
    EXPECT_DOUBLE_EQ(plugin->getPlasticityParametersTargetDistance(cellA, cellB), 1.0);

    plugin->deleteFocalPointPlasticityLink(cellA, cellB);
    EXPECT_EQ(plugin->getFPPLinkCount(), 0u);
    EXPECT_EQ(plugin->getFPPLinkByCells(cellA, cellB), nullptr);
}

TEST(FocalPointPlasticityPluginSimulatorTest, TracksInternalCompartmentLinksSeparately) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    FocalPointPlasticityPlugin *plugin = testSim.getPlugin<FocalPointPlasticityPlugin>("FocalPointPlasticity");
    ASSERT_NE(plugin, nullptr);
    CellG *cellA = testSim.createCell(Point3D(4, 5, 0), 1);
    CellG *cellB = testSim.createCell(Point3D(8, 5, 0), 2);

    plugin->createInternalFocalPointPlasticityLink(cellA, cellB, 3.0, 2.0, 12.0);

    EXPECT_EQ(plugin->getFPPLinkCount(), 0u);
    ASSERT_EQ(plugin->getFPPInternalLinkCount(), 1u);
    ASSERT_NE(plugin->getFPPInternalLinkByCells(cellA, cellB), nullptr);
    EXPECT_EQ(plugin->getFPPLinkedCells(cellA, true).size(), 1u);

    plugin->deleteInternalFocalPointPlasticityLink(cellB, cellA);
    EXPECT_EQ(plugin->getFPPInternalLinkCount(), 0u);
}

TEST(FocalPointPlasticityPluginSimulatorTest, CreatesAndDeletesAnchorLinks) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    FocalPointPlasticityPlugin *plugin = testSim.getPlugin<FocalPointPlasticityPlugin>("FocalPointPlasticity");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1, {Point3D(6, 5, 0)});

    const int anchorId = plugin->createAnchor(cell, 2.0, 1.0, 10.0, 1.0f, 5.0f, 0.0f);
    ASSERT_EQ(plugin->getFPPAnchorCount(cell), 1u);
    ASSERT_EQ(plugin->getFPPAnchorCount(), 1u);

    const double energy = plugin->changeEnergy(Point3D(6, 5, 0), nullptr, cell);
    EXPECT_LT(energy, 0.0);

    plugin->deleteAnchor(cell, anchorId);
    EXPECT_EQ(plugin->getFPPAnchorCount(), 0u);
}
