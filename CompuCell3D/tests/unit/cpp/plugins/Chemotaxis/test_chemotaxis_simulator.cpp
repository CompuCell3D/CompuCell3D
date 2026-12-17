#include <gtest/gtest.h>

#include <CompuCell3D/Field3D/Array3D.h>
#include <CompuCell3D/plugins/Chemotaxis/ChemotaxisPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim, Field3D<float> *concentrationField) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({
                                               {"Medium", 0},
                                               {"A",      1},
                                               {"B",      2},
                                       });
        testSim.getSimulator()->registerConcentrationField("signal", concentrationField);

        CC3DXMLElement *chemotaxisData = testSim.addPluginData("Chemotaxis");
        CC3DXMLElement *chemicalField = chemotaxisData->attachElement("ChemicalField");
        chemicalField->attachAttribute("Name", "signal");
        CC3DXMLElement *typeData = chemicalField->attachElement("ChemotaxisByType");
        typeData->attachAttribute("Type", "A");
        typeData->attachAttribute("Lambda", "2.0");
        typeData->attachAttribute("ChemotactTowards", "B");

        testSim.initializeSimulator();
        // Potts allocates its per-thread flip-neighbor storage when Metropolis starts.
        // A zero-step call prepares that state without changing the lattice.
        testSim.getPotts()->metropolis(0, 10.0);
    }
}

TEST(ChemotaxisPluginSimulatorTest, ComputesSimpleChemotaxisEnergyWhenTargetTypeMatches) {
    Array3DField3DAdapter<float> concentrationField;
    concentrationField.setDim(Dim3D(12, 12, 1));
    concentrationField.set(Point3D(0, 0, 0), 5.0f);
    concentrationField.set(Point3D(2, 2, 0), 2.0f);

    CC3DTestSimulator testSim;
    configureSimulator(testSim, &concentrationField);

    ChemotaxisPlugin *plugin = testSim.getPlugin<ChemotaxisPlugin>("Chemotaxis");
    ASSERT_NE(plugin, nullptr);

    CellG *newCell = testSim.createCell(Point3D(3, 2, 0), 1);
    CellG *oldCell = testSim.createCell(Point3D(4, 2, 0), 2);

    // (concentration at flip neighbor - concentration at copy point) * lambda = (5 - 2) * 2.
    EXPECT_FLOAT_EQ(plugin->changeEnergy(Point3D(2, 2, 0), newCell, oldCell), 6.0f);
}

TEST(ChemotaxisPluginSimulatorTest, DoesNotChemotaxTowardUnlistedCellType) {
    Array3DField3DAdapter<float> concentrationField;
    concentrationField.setDim(Dim3D(12, 12, 1));
    concentrationField.set(Point3D(0, 0, 0), 5.0f);
    concentrationField.set(Point3D(2, 2, 0), 2.0f);

    CC3DTestSimulator testSim;
    configureSimulator(testSim, &concentrationField);

    ChemotaxisPlugin *plugin = testSim.getPlugin<ChemotaxisPlugin>("Chemotaxis");
    ASSERT_NE(plugin, nullptr);

    CellG *newCell = testSim.createCell(Point3D(3, 2, 0), 1);
    CellG *oldCell = testSim.createCell(Point3D(4, 2, 0), 1);

    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(2, 2, 0), newCell, oldCell), 0.0);
}
