#include <gtest/gtest.h>

#include <CompuCell3D/plugins/OrientedGrowth/OrientedGrowthPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}});
        testSim.addPluginData("CenterOfMass");
        CC3DXMLElement *data = testSim.addPluginData("OrientedGrowth");
        data->attachElement("Penalty", "20");
        data->attachElement("Falloff", "2");
        testSim.initializeSimulator();
    }
}

TEST(OrientedGrowthPluginSimulatorTest, PenalizesGrowthOutsideConfiguredWidth) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    OrientedGrowthPlugin *plugin = testSim.getPlugin<OrientedGrowthPlugin>("OrientedGrowth");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);
    plugin->setElongationAxis(cell, 3.0f, 0.0f);
    plugin->setConstraintWidth(cell, 1.0f);
    plugin->setElongationEnabled(cell, true);

    EXPECT_FLOAT_EQ(plugin->getElongationAxis_X(cell), 1.0f);
    EXPECT_FLOAT_EQ(plugin->getElongationAxis_Y(cell), 0.0f);
    EXPECT_TRUE(plugin->getElongationEnabled(cell));
    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(5, 7, 0), cell, nullptr), 20.5);
    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(7, 5, 0), cell, nullptr), 0.0);
}

TEST(OrientedGrowthPluginSimulatorTest, DisablesElongationForZeroAxis) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    OrientedGrowthPlugin *plugin = testSim.getPlugin<OrientedGrowthPlugin>("OrientedGrowth");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);
    plugin->setElongationAxis(cell, 0.0f, 0.0f);

    EXPECT_FALSE(plugin->getElongationEnabled(cell));
    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(5, 8, 0), cell, nullptr), 0.0);
}
