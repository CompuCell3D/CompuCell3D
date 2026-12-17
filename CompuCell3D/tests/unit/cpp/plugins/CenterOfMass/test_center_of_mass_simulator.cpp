#include <gtest/gtest.h>

#include <CompuCell3D/plugins/CenterOfMass/CenterOfMassPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

TEST(CenterOfMassPluginSimulatorTest, TracksCentroidAsPixelsAreAddedAndRemoved) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    testSim.addCellTypePluginData({
                                           {"Medium", 0},
                                           {"A",      1},
                                   });
    testSim.addPluginData("CenterOfMass");
    testSim.initializeSimulator();

    CenterOfMassPlugin *plugin = testSim.getPlugin<CenterOfMassPlugin>("CenterOfMass");
    ASSERT_NE(plugin, nullptr);

    const Point3D firstPoint(2, 3, 0);
    const Point3D secondPoint(3, 3, 0);
    CellG *cell = testSim.createCell(firstPoint, 1);
    testSim.getCellField()->set(secondPoint, cell);

    float center[3]{};
    plugin->getCenterOfMass(cell, center);
    EXPECT_FLOAT_EQ(center[0], 2.5f);
    EXPECT_FLOAT_EQ(center[1], 3.0f);
    EXPECT_FLOAT_EQ(center[2], 0.0f);

    testSim.getCellField()->set(secondPoint, nullptr);
    plugin->getCenterOfMass(cell, center);
    EXPECT_FLOAT_EQ(center[0], 2.0f);
    EXPECT_FLOAT_EQ(center[1], 3.0f);
    EXPECT_FLOAT_EQ(center[2], 0.0f);
}

TEST(CenterOfMassPluginSimulatorTest, RejectsNullCell) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    testSim.addCellTypePluginData({{"Medium", 0}});
    testSim.addPluginData("CenterOfMass");
    testSim.initializeSimulator();

    CenterOfMassPlugin *plugin = testSim.getPlugin<CenterOfMassPlugin>("CenterOfMass");
    ASSERT_NE(plugin, nullptr);
    float center[3]{};
    EXPECT_THROW(plugin->getCenterOfMass(nullptr, center), CC3DException);
}
