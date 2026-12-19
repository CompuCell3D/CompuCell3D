#include <gtest/gtest.h>

#include <CompuCell3D/Field3D/Array3D.h>
#include <CompuCell3D/Boundary/BoundaryStrategy.h>
#include <CompuCell3D/plugins/BoundaryPixelTracker/BoundaryPixelTrackerPlugin.h>
#include <CompuCell3D/plugins/PixelTracker/PixelTrackerPlugin.h>
#include <CompuCell3D/plugins/Secretion/FieldSecretor.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
        testSim.addPluginData("PixelTracker");
        testSim.addPluginData("BoundaryPixelTracker");
        testSim.initializeSimulator();
    }

    FieldSecretor makeSecretor(CC3DTestSimulator &testSim, Field3D<float> *field) {
        FieldSecretor secretor;
        secretor.concentrationFieldPtr = field;
        secretor.pixelTrackerPlugin = testSim.getPlugin<PixelTrackerPlugin>("PixelTracker");
        secretor.boundaryPixelTrackerPlugin = testSim.getPlugin<BoundaryPixelTrackerPlugin>("BoundaryPixelTracker");
        secretor.boundaryStrategy = BoundaryStrategy::getInstance();
        secretor.maxNeighborIndex = secretor.boundaryStrategy->getMaxNeighborIndexFromNeighborOrder(1);
        secretor.cellFieldG = testSim.getCellField();
        return secretor;
    }
}

TEST(SecretionSecretorSimulatorTest, SecretesIntoCellAndReportsFieldAmounts) {
    Array3DField3DAdapter<float> concentrationField;
    concentrationField.setDim(Dim3D(12, 12, 1));

    CC3DTestSimulator testSim;
    configureSimulator(testSim);
    FieldSecretor secretor = makeSecretor(testSim, &concentrationField);
    ASSERT_NE(secretor.pixelTrackerPlugin, nullptr);

    const Point3D first(5, 5, 0);
    const Point3D second(6, 5, 0);
    CellG *cell = testSim.createCell(first, 1, {second});
    concentrationField.set(first, 2.0f);
    concentrationField.set(second, 3.0f);

    const FieldSecretorResult result = secretor._secreteInsideCellTotalCount(cell, 4.0f);
    ASSERT_TRUE(result.success_flag);
    EXPECT_FLOAT_EQ(result.tot_amount, 8.0f);
    EXPECT_FLOAT_EQ(concentrationField.get(first), 6.0f);
    EXPECT_FLOAT_EQ(concentrationField.get(second), 7.0f);
    EXPECT_FLOAT_EQ(secretor._amountSeenByCell(cell), 13.0f);
    EXPECT_FLOAT_EQ(secretor.totalFieldIntegral(), 13.0f);
}

TEST(SecretionSecretorSimulatorTest, SupportsConstantConcentrationAndCappedCellUptake) {
    Array3DField3DAdapter<float> concentrationField;
    concentrationField.setDim(Dim3D(12, 12, 1));

    CC3DTestSimulator testSim;
    configureSimulator(testSim);
    FieldSecretor secretor = makeSecretor(testSim, &concentrationField);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1, {Point3D(6, 5, 0)});
    concentrationField.set(Point3D(5, 5, 0), 2.0f);
    concentrationField.set(Point3D(6, 5, 0), 3.0f);

    const FieldSecretorResult secretion = secretor._secreteInsideCellConstantConcentrationTotalCount(cell, 5.0f);
    ASSERT_TRUE(secretion.success_flag);
    EXPECT_FLOAT_EQ(secretion.tot_amount, 5.0f);
    EXPECT_FLOAT_EQ(concentrationField.get(Point3D(5, 5, 0)), 5.0f);
    EXPECT_FLOAT_EQ(concentrationField.get(Point3D(6, 5, 0)), 5.0f);

    concentrationField.set(Point3D(5, 5, 0), 20.0f);
    concentrationField.set(Point3D(6, 5, 0), 4.0f);
    const FieldSecretorResult uptake = secretor._uptakeInsideCellTotalCount(cell, 3.0f, 0.5f);
    ASSERT_TRUE(uptake.success_flag);
    EXPECT_FLOAT_EQ(uptake.tot_amount, -5.0f);
    EXPECT_FLOAT_EQ(concentrationField.get(Point3D(5, 5, 0)), 17.0f);
    EXPECT_FLOAT_EQ(concentrationField.get(Point3D(6, 5, 0)), 2.0f);
}

TEST(SecretionSecretorSimulatorTest, SecretesAndUptakesAtCellCenterOfMass) {
    Array3DField3DAdapter<float> concentrationField;
    concentrationField.setDim(Dim3D(12, 12, 1));

    CC3DTestSimulator testSim;
    configureSimulator(testSim);
    FieldSecretor secretor = makeSecretor(testSim, &concentrationField);
    const Point3D point(5, 5, 0);
    CellG *cell = testSim.createCell(point, 1);
    cell->volume = 1;
    cell->xCM = 5.0;
    cell->yCM = 5.0;
    cell->zCM = 0.0;

    const FieldSecretorResult secretion = secretor.secreteInsideCellAtCOMTotalCount(cell, 7.0f);
    EXPECT_TRUE(secretion.success_flag);
    EXPECT_FLOAT_EQ(secretion.tot_amount, 7.0f);
    EXPECT_FLOAT_EQ(concentrationField.get(point), 7.0f);

    const FieldSecretorResult uptake = secretor.uptakeInsideCellAtCOMTotalCount(cell, 2.0f, 0.5f);
    EXPECT_TRUE(uptake.success_flag);
    EXPECT_FLOAT_EQ(uptake.tot_amount, -2.0f);
    EXPECT_FLOAT_EQ(concentrationField.get(point), 5.0f);
}

TEST(SecretionSecretorSimulatorTest, BoundaryAndContactModesReportActualFieldChange) {
    Array3DField3DAdapter<float> concentrationField;
    concentrationField.setDim(Dim3D(12, 12, 1));

    CC3DTestSimulator testSim;
    configureSimulator(testSim);
    FieldSecretor secretor = makeSecretor(testSim, &concentrationField);
    CellG *cell = testSim.createCell(Point3D(5, 5, 0), 1);
    testSim.createCell(Point3D(6, 5, 0), 2);

    const float initialIntegral = secretor.totalFieldIntegral();
    const FieldSecretorResult insideBoundary = secretor._secreteInsideCellAtBoundaryTotalCount(cell, 2.0f);
    ASSERT_TRUE(insideBoundary.success_flag);
    EXPECT_GT(insideBoundary.tot_amount, 0.0f);
    EXPECT_FLOAT_EQ(secretor.totalFieldIntegral() - initialIntegral, insideBoundary.tot_amount);

    const float beforeInsideContact = secretor.totalFieldIntegral();
    const FieldSecretorResult insideContactSecretion =
            secretor._secreteInsideCellAtBoundaryOnContactWithTotalCount(cell, 1.0f, {2});
    ASSERT_TRUE(insideContactSecretion.success_flag);
    EXPECT_GT(insideContactSecretion.tot_amount, 0.0f);
    EXPECT_FLOAT_EQ(secretor.totalFieldIntegral() - beforeInsideContact, insideContactSecretion.tot_amount);

    concentrationField.set(Point3D(5, 5, 0), 5.0f);
    const FieldSecretorResult insideBoundaryUptake = secretor._uptakeInsideCellAtBoundaryTotalCount(cell, 1.0f, 0.5f);
    ASSERT_TRUE(insideBoundaryUptake.success_flag);
    EXPECT_LT(insideBoundaryUptake.tot_amount, 0.0f);

    concentrationField.set(Point3D(5, 5, 0), 5.0f);
    const FieldSecretorResult insideContactUptake =
            secretor._uptakeInsideCellAtBoundaryOnContactWithTotalCount(cell, 1.0f, 0.5f, {2});
    ASSERT_TRUE(insideContactUptake.success_flag);
    EXPECT_LT(insideContactUptake.tot_amount, 0.0f);

    const float beforeContact = secretor.totalFieldIntegral();
    const FieldSecretorResult contactSecretion =
            secretor._secreteOutsideCellAtBoundaryOnContactWithTotalCount(cell, 3.0f, {2});
    ASSERT_TRUE(contactSecretion.success_flag);
    EXPECT_GT(contactSecretion.tot_amount, 0.0f);
    EXPECT_FLOAT_EQ(secretor.totalFieldIntegral() - beforeContact, contactSecretion.tot_amount);

    const float beforeOutside = secretor.totalFieldIntegral();
    const FieldSecretorResult outsideSecretion = secretor._secreteOutsideCellAtBoundaryTotalCount(cell, 1.0f);
    ASSERT_TRUE(outsideSecretion.success_flag);
    EXPECT_GT(outsideSecretion.tot_amount, 0.0f);
    EXPECT_FLOAT_EQ(secretor.totalFieldIntegral() - beforeOutside, outsideSecretion.tot_amount);

    const float beforeOutsideUptake = secretor.totalFieldIntegral();
    const FieldSecretorResult outsideUptake = secretor._uptakeOutsideCellAtBoundaryTotalCount(cell, 1.0f, 0.5f);
    ASSERT_TRUE(outsideUptake.success_flag);
    EXPECT_LT(outsideUptake.tot_amount, 0.0f);
    EXPECT_FLOAT_EQ(secretor.totalFieldIntegral() - beforeOutsideUptake, outsideUptake.tot_amount);

    const float beforeUptake = secretor.totalFieldIntegral();
    const FieldSecretorResult contactUptake =
            secretor._uptakeOutsideCellAtBoundaryOnContactWithTotalCount(cell, 1.0f, 1.0f, {2});
    ASSERT_TRUE(contactUptake.success_flag);
    EXPECT_LT(contactUptake.tot_amount, 0.0f);
    EXPECT_FLOAT_EQ(secretor.totalFieldIntegral() - beforeUptake, contactUptake.tot_amount);
}
