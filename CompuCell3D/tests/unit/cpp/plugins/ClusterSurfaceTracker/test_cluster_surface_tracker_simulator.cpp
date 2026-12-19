#include <gtest/gtest.h>

#include <CompuCell3D/plugins/ClusterSurfaceTracker/ClusterSurfaceTrackerPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({
                                               {"Medium", 0},
                                               {"A",      1},
                                               {"B",      2},
                                       });
        testSim.addPluginData("PixelTracker");
        testSim.addPluginData("ClusterSurfaceTracker");
        testSim.initializeSimulator();
    }

    CellG *placeClusterCell(CC3DTestSimulator &testSim, long clusterId, unsigned char type, const Point3D &point) {
        CellG *cell = testSim.getPotts()->createCell(clusterId);
        cell->type = type;
        testSim.getCellField()->set(point, cell);
        return cell;
    }
}

TEST(ClusterSurfaceTrackerPluginSimulatorTest, SharesSurfaceAcrossCompartmentsAndRecalculatesIt) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    ClusterSurfaceTrackerPlugin *plugin =
            testSim.getPlugin<ClusterSurfaceTrackerPlugin>("ClusterSurfaceTracker");
    ASSERT_NE(plugin, nullptr);

    CellG *firstCompartment = placeClusterCell(testSim, 41, 1, Point3D(5, 5, 0));
    CellG *secondCompartment = placeClusterCell(testSim, 41, 2, Point3D(6, 5, 0));
    const double surfaceMF = plugin->getLatticeMultiplicativeFactors().surfaceMF;

    EXPECT_NEAR(firstCompartment->clusterSurface, 6.0 * surfaceMF, 1e-12);
    EXPECT_NEAR(secondCompartment->clusterSurface, 6.0 * surfaceMF, 1e-12);

    plugin->updateClusterSurface(41);

    EXPECT_NEAR(firstCompartment->clusterSurface, 6.0 * surfaceMF, 1e-12);
    EXPECT_NEAR(secondCompartment->clusterSurface, 6.0 * surfaceMF, 1e-12);
}
