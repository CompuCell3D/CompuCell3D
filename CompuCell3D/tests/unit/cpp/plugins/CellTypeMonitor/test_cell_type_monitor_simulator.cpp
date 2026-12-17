#include <gtest/gtest.h>

#include <CompuCell3D/Field3D/Array3D.h>
#include <CompuCell3D/plugins/CellTypeMonitor/CellTypeMonitorPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({
                                               {"Medium", 0},
                                               {"A",      1},
                                       });
        testSim.addPluginData("CellTypeMonitor");
        testSim.initializeSimulator();
    }
}

TEST(CellTypeMonitorPluginSimulatorTest, InitializesMediumAndTracksCellTypeAndId) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    CellTypeMonitorPlugin *plugin = testSim.getPlugin<CellTypeMonitorPlugin>("CellTypeMonitor");
    ASSERT_NE(plugin, nullptr);
    ASSERT_NE(plugin->getCellTypeArray(), nullptr);
    ASSERT_NE(plugin->getCellIdArray(), nullptr);

    const Point3D point(5, 5, 0);
    EXPECT_EQ(plugin->getCellTypeArray()->get(point), 0);
    EXPECT_FLOAT_EQ(plugin->getCellIdArray()->get(point), -1.0f);

    CellG *cell = testSim.getPotts()->createCell();
    cell->type = 1;
    testSim.getCellField()->set(point, cell);

    EXPECT_EQ(plugin->getCellTypeArray()->get(point), 1);
    EXPECT_FLOAT_EQ(plugin->getCellIdArray()->get(point), static_cast<float>(cell->id));
}

TEST(CellTypeMonitorPluginSimulatorTest, ResetsRemovedCellPixelToMediumValues) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    CellTypeMonitorPlugin *plugin = testSim.getPlugin<CellTypeMonitorPlugin>("CellTypeMonitor");
    ASSERT_NE(plugin, nullptr);

    const Point3D point(5, 5, 0);
    CellG *cell = testSim.getPotts()->createCell();
    cell->type = 1;
    testSim.getCellField()->set(point, cell);
    testSim.getCellField()->set(point, nullptr);

    EXPECT_EQ(plugin->getCellTypeArray()->get(point), 0);
    EXPECT_FLOAT_EQ(plugin->getCellIdArray()->get(point), 0.0f);
}
