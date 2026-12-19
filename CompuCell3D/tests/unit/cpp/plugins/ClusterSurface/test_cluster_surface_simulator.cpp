#include <gtest/gtest.h>

#include <CompuCell3D/plugins/ClusterSurface/ClusterSurfacePlugin.h>
#include <CompuCell3D/plugins/ClusterSurfaceTracker/ClusterSurfaceTrackerPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({
                                               {"Medium", 0},
                                               {"A",      1},
                                       });
        testSim.addPluginData("PixelTracker");
        testSim.addPluginData("ClusterSurfaceTracker");
        testSim.addPluginData("ClusterSurface");
        testSim.initializeSimulator();
    }
}

TEST(ClusterSurfacePluginSimulatorTest, ComputesEnergyFromClusterSurfaceChange) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    ClusterSurfacePlugin *plugin = testSim.getPlugin<ClusterSurfacePlugin>("ClusterSurface");
    ClusterSurfaceTrackerPlugin *tracker =
            testSim.getPlugin<ClusterSurfaceTrackerPlugin>("ClusterSurfaceTracker");
    ASSERT_NE(plugin, nullptr);
    ASSERT_NE(tracker, nullptr);

    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);
    const double surfaceMF = tracker->getLatticeMultiplicativeFactors().surfaceMF;
    plugin->setTargetAndLambdaClusterSurface(cell, static_cast<float>(cell->clusterSurface), 2.0f);

    const Point3D gainingPoint(6, 5, 0);
    const double surfaceDiff = 2.0 * surfaceMF;
    const double expectedEnergy = 2.0 * surfaceDiff * surfaceDiff;
    EXPECT_NEAR(plugin->changeEnergy(gainingPoint, cell, nullptr), expectedEnergy, 1e-12);
}
