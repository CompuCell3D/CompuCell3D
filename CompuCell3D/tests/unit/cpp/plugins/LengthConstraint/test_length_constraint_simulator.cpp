#include <gtest/gtest.h>

#include <CompuCell3D/plugins/LengthConstraint/LengthConstraintPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}});
        CC3DXMLElement *data = testSim.addPluginData("LengthConstraint");
        CC3DXMLElement *parameters = data->attachElement("LengthEnergyParameters");
        parameters->attachAttribute("CellType", "A");
        parameters->attachAttribute("TargetLength", "2");
        parameters->attachAttribute("LambdaLength", "1");
        testSim.initializeSimulator();
    }
}

TEST(LengthConstraintPluginSimulatorTest, ComputesSpringEnergyForLengthChange) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    LengthConstraintPlugin *plugin = testSim.getPlugin<LengthConstraintPlugin>("LengthConstraint");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);

    // A single pixel has length zero; adding an adjacent pixel produces length two.
    EXPECT_NEAR(plugin->changeEnergy(Point3D(6, 5, 0), cell, nullptr), -4.0, 1e-12);
}

TEST(LengthConstraintPluginSimulatorTest, UsesPerCellParametersWhenSet) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    LengthConstraintPlugin *plugin = testSim.getPlugin<LengthConstraintPlugin>("LengthConstraint");
    ASSERT_NE(plugin, nullptr);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);
    plugin->setLengthConstraintData(cell, 3.0, 4.0, 1.0);

    EXPECT_DOUBLE_EQ(plugin->getLambdaLength(cell), 3.0);
    EXPECT_DOUBLE_EQ(plugin->getTargetLength(cell), 4.0);
    EXPECT_DOUBLE_EQ(plugin->getMinorTargetLength(cell), 1.0);
    EXPECT_NEAR(plugin->changeEnergy(Point3D(6, 5, 0), cell, nullptr), -36.0, 1e-12);
}
