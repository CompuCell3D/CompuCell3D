#include <gtest/gtest.h>

#include <CompuCell3D/plugins/PolarizationVector/PolarizationVectorPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

TEST(PolarizationVectorPluginSimulatorTest, DefaultsToZeroAndStoresConfiguredVector) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}});
    testSim.addPluginData("PolarizationVector");
    testSim.initializeSimulator();

    PolarizationVectorPlugin *plugin = testSim.getPlugin<PolarizationVectorPlugin>("PolarizationVector");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);

    auto vector = plugin->getPolarizationVector(cell);
    ASSERT_EQ(vector.size(), 3u);
    EXPECT_FLOAT_EQ(vector[0], 0.0f);
    EXPECT_FLOAT_EQ(vector[1], 0.0f);
    EXPECT_FLOAT_EQ(vector[2], 0.0f);

    plugin->setPolarizationVector(cell, 1.25f, -2.5f, 0.75f);
    vector = plugin->getPolarizationVector(cell);
    ASSERT_EQ(vector.size(), 3u);
    EXPECT_FLOAT_EQ(vector[0], 1.25f);
    EXPECT_FLOAT_EQ(vector[1], -2.5f);
    EXPECT_FLOAT_EQ(vector[2], 0.75f);
}
