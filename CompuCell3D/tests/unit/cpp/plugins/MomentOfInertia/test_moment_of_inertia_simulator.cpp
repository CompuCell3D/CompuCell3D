#include <gtest/gtest.h>

#include <CompuCell3D/plugins/MomentOfInertia/MomentOfInertiaPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}});
        testSim.addPluginData("MomentOfInertia");
        testSim.initializeSimulator();
    }
}

TEST(MomentOfInertiaPluginSimulatorTest, TracksTensorAndSemiaxesForHorizontalCell) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    MomentOfInertiaPlugin *plugin = testSim.getPlugin<MomentOfInertiaPlugin>("MomentOfInertia");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);
    testSim.getCellField()->set(Point3D(6, 5, 0), cell);

    float moments[3]{};
    plugin->getMomentOfInertia(cell, moments);
    EXPECT_FLOAT_EQ(moments[0], 0.0f);
    EXPECT_FLOAT_EQ(moments[1], 0.5f);
    EXPECT_FLOAT_EQ(moments[2], 0.5f);

    const std::vector<double> axes = plugin->getSemiaxes(cell);
    ASSERT_EQ(axes.size(), 3u);
    EXPECT_DOUBLE_EQ(axes[0], 0.0);
    EXPECT_DOUBLE_EQ(axes[1], 0.0);
    EXPECT_DOUBLE_EQ(axes[2], 1.0);
}

TEST(MomentOfInertiaPluginSimulatorTest, RejectsNullAndEmptyCells) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    MomentOfInertiaPlugin *plugin = testSim.getPlugin<MomentOfInertiaPlugin>("MomentOfInertia");
    ASSERT_NE(plugin, nullptr);
    float moments[3]{};
    EXPECT_THROW(plugin->getMomentOfInertia(nullptr, moments), CC3DException);

    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);
    testSim.getCellField()->set(Point3D(5, 5, 0), nullptr);
    EXPECT_THROW(plugin->getMomentOfInertia(cell, moments), CC3DException);
}
