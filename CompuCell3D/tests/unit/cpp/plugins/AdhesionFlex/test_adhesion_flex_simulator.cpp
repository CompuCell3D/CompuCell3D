#include <gtest/gtest.h>

#include <CompuCell3D/plugins/AdhesionFlex/AdhesionFlexPlugin.h>

#include <cmath>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim, unsigned int neighborOrder, bool weightByDistance,
                            double mediumDensity) {
        testSim.addPottsData(Dim3D(20, 20, 1), neighborOrder);
        testSim.addCellTypePluginData({
                                               {"Medium", 0},
                                               {"A",      1},
                                               {"B",      2},
                                       });

        CC3DXMLElement *adhesionData = testSim.addPluginData("AdhesionFlex");
        adhesionData->attachElement("AdhesionMolecule")->attachAttribute("Molecule", "M");

        const auto addDensity = [adhesionData](const char *cellType, double density) {
            CC3DXMLElement *densityData = adhesionData->attachElement("AdhesionMoleculeDensity");
            densityData->attachAttribute("CellType", cellType);
            densityData->attachAttribute("Molecule", "M");
            densityData->attachAttribute("Density", std::to_string(density));
        };
        addDensity("A", 2.0);
        addDensity("B", 3.0);
        addDensity("Medium", mediumDensity);

        CC3DXMLElement *bindingFormula = adhesionData->attachElement("BindingFormula");
        bindingFormula->attachElement("Formula", "Molecule1*Molecule2");
        CC3DXMLElement *variables = bindingFormula->attachElement("Variables");
        CC3DXMLElement *matrix = variables->attachElement("AdhesionInteractionMatrix");
        CC3DXMLElement *parameter = matrix->attachElement("BindingParameter", "0.5");
        parameter->attachAttribute("Molecule1", "M");
        parameter->attachAttribute("Molecule2", "M");

        adhesionData->attachElement("NeighborOrder", std::to_string(neighborOrder));
        if (weightByDistance) {
            adhesionData->attachElement("WeightEnergyByDistance");
        }

        testSim.initializeSimulator();
    }
}

TEST(AdhesionFlexPluginSimulatorTest, ComputesBindingFormulaEnergyForCellContact) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, 1, false, 0.0);

    AdhesionFlexPlugin *plugin = testSim.getPlugin<AdhesionFlexPlugin>("AdhesionFlex");
    ASSERT_NE(plugin, nullptr);

    CellG *newCell = testSim.createCell(Point3D(1, 1, 0), 1);
    testSim.createCell(Point3D(6, 5, 0), 1);
    CellG *oldCell = testSim.createCell(Point3D(5, 5, 0), 2);

    // B-A has energy -(3 * 2 * 0.5) = -3; A-A has energy -(2 * 2 * 0.5) = -2.
    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(5, 5, 0), newCell, oldCell), 1.0);
}

TEST(AdhesionFlexPluginSimulatorTest, IncludesConfiguredMediumDensity) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, 1, false, 1.0);

    AdhesionFlexPlugin *plugin = testSim.getPlugin<AdhesionFlexPlugin>("AdhesionFlex");
    ASSERT_NE(plugin, nullptr);

    CellG *newCell = testSim.createCell(Point3D(1, 1, 0), 1);
    testSim.createCell(Point3D(6, 5, 0), 1);
    CellG *oldCell = testSim.createCell(Point3D(5, 5, 0), 2);

    // One A neighbor contributes +1 to the delta. Each of three medium neighbors contributes +0.5.
    EXPECT_DOUBLE_EQ(plugin->changeEnergy(Point3D(5, 5, 0), newCell, oldCell), 2.5);
    EXPECT_FLOAT_EQ(plugin->getMediumAdhesionMoleculeDensity("M"), 1.0f);
}

TEST(AdhesionFlexPluginSimulatorTest, WeightsNeighborEnergyByDistance) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, 2, true, 0.0);

    AdhesionFlexPlugin *plugin = testSim.getPlugin<AdhesionFlexPlugin>("AdhesionFlex");
    ASSERT_NE(plugin, nullptr);

    CellG *newCell = testSim.createCell(Point3D(1, 1, 0), 1);
    testSim.createCell(Point3D(6, 6, 0), 1);
    CellG *oldCell = testSim.createCell(Point3D(5, 5, 0), 2);

    // The only nonzero contribution is the diagonal A neighbor, whose distance is sqrt(2).
    EXPECT_NEAR(plugin->changeEnergy(Point3D(5, 5, 0), newCell, oldCell), 1.0 / std::sqrt(2.0), 2e-8);
}
