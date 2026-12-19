#include <gtest/gtest.h>

#include <cmath>

#include <CompuCell3D/plugins/CurvatureCalculator/CurvatureCalculatorPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

TEST(CurvatureCalculatorPluginSimulatorTest, ComputesBoltzmannProbabilityForHigherEnergyGrowth) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
    CC3DXMLElement *pluginData = testSim.addPluginData("CurvatureCalculator");
    pluginData->attachElement("NeighborOrderProbCalc", "1");
    testSim.initializeSimulator();

    CellG *currentCell = testSim.createCell(Point3D(5, 5, 0), 2,
                                            {Point3D(4, 5, 0), Point3D(5, 4, 0), Point3D(5, 6, 0)});
    CellG *targetCell = testSim.createCell(Point3D(6, 5, 0), 1);

    CurvatureCalculatorPlugin *plugin = testSim.getPlugin<CurvatureCalculatorPlugin>("CurvatureCalculator");
    ASSERT_NE(plugin, nullptr);

    const float probability = plugin->getGrowthProbability(Point3D(5, 5, 0), currentCell, targetCell, 1.0f, 2.0f);
    EXPECT_NEAR(probability, std::exp(-1.0), 1e-6);
}
