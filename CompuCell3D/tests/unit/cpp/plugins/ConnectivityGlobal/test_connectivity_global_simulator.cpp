#include <gtest/gtest.h>

#include <CompuCell3D/plugins/ConnectivityGlobal/ConnectivityGlobalPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim, const Dim3D &dim, bool fastAlgorithm) {
        testSim.addPottsData(dim);
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
        testSim.addPluginData("VolumeTracker");
        CC3DXMLElement *data = testSim.addPluginData("ConnectivityGlobal");
        if (fastAlgorithm) {
            data->attachElement("FastAlgorithm");
        }
        data->attachElement("ConnectivityOn")->attachAttribute("Type", "A");
        testSim.initializeSimulator();
    }

    void placeFragmentingCopy(CC3DTestSimulator &testSim, Point3D &copyPoint, CellG *&targetCell,
                              CellG *&sourceCell) {
        copyPoint = Point3D(5, 5, 0);
        targetCell = testSim.createCell(Point3D(4, 5, 0), 1, {Point3D(5, 5, 0), Point3D(6, 5, 0)});
        sourceCell = testSim.createCell(Point3D(5, 4, 0), 2, {Point3D(6, 4, 0)});
    }

    void expectCopyBlocked(CC3DTestSimulator &testSim, const Point3D &copyPoint,
                           CellG *targetCell, CellG *sourceCell, bool fastAlgorithm) {
        Potts3D *potts = testSim.getPotts();
        EnergyFunction *constraint = potts->getConnectivityConstraint();
        ASSERT_NE(constraint, nullptr);
        if (!fastAlgorithm) {
            auto *plugin = dynamic_cast<ConnectivityGlobalPlugin *>(constraint);
            ASSERT_NE(plugin, nullptr);
            EXPECT_FALSE(plugin->checkIfCellIsFragmented(targetCell, copyPoint));
            EXPECT_EQ(targetCell->volume, 3);
        }

        // This mirrors Potts3D's final pre-copy check: a nonzero connectivity result
        // rejects the copy, leaving the bridge pixel owned by the original cell.
        const double connectivityPenalty = constraint->changeEnergy(copyPoint, sourceCell, targetCell);
        ASSERT_GT(connectivityPenalty, 0.0);
        if (connectivityPenalty == 0.0) {
            testSim.getCellField()->set(copyPoint, sourceCell);
        }
        EXPECT_EQ(testSim.getCellField()->get(copyPoint), targetCell);
    }
}

TEST(ConnectivityGlobalPluginSimulatorTest, FastAlgorithmBlocksBridgeRemovalIn2D) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, Dim3D(12, 12, 1), true);

    Point3D copyPoint;
    CellG *targetCell = nullptr;
    CellG *sourceCell = nullptr;
    placeFragmentingCopy(testSim, copyPoint, targetCell, sourceCell);

    expectCopyBlocked(testSim, copyPoint, targetCell, sourceCell, true);
}

TEST(ConnectivityGlobalPluginSimulatorTest, BreadthFirstAlgorithmBlocksBridgeRemovalIn2D) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, Dim3D(12, 12, 1), false);

    Point3D copyPoint;
    CellG *targetCell = nullptr;
    CellG *sourceCell = nullptr;
    placeFragmentingCopy(testSim, copyPoint, targetCell, sourceCell);

    expectCopyBlocked(testSim, copyPoint, targetCell, sourceCell, false);
}

TEST(ConnectivityGlobalPluginSimulatorTest, FastAlgorithmBlocksBridgeRemovalIn3D) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, Dim3D(12, 12, 12), true);

    Point3D copyPoint;
    CellG *targetCell = nullptr;
    CellG *sourceCell = nullptr;
    placeFragmentingCopy(testSim, copyPoint, targetCell, sourceCell);

    expectCopyBlocked(testSim, copyPoint, targetCell, sourceCell, true);
}

TEST(ConnectivityGlobalPluginSimulatorTest, BreadthFirstAlgorithmBlocksBridgeRemovalIn3D) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, Dim3D(12, 12, 12), false);

    Point3D copyPoint;
    CellG *targetCell = nullptr;
    CellG *sourceCell = nullptr;
    placeFragmentingCopy(testSim, copyPoint, targetCell, sourceCell);

    expectCopyBlocked(testSim, copyPoint, targetCell, sourceCell, false);
}
