#include <gtest/gtest.h>

#include <CompuCell3D/Field3D/Array3D.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim, const Dim3D &dim = Dim3D(16, 16, 1)) {
        testSim.addPottsData(dim, 1, 10.0, 3);
        testSim.initializeSimulator();
    }
}

TEST(SimulatorTest, OwnsPottsAndExposesBasicRuntimeState) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    Simulator *simulator = testSim.getSimulator();
    ASSERT_NE(simulator, nullptr);
    EXPECT_EQ(simulator->getPotts()->getCellFieldG()->getDim(), Dim3D(16, 16, 1));
    EXPECT_EQ(simulator->getSimulatorPtr(), simulator);
    EXPECT_DOUBLE_EQ(simulator->getPotts()->getTemperature(), 10.0);
    EXPECT_EQ(simulator->getNumSteps(), 3u);
    EXPECT_DOUBLE_EQ(simulator->getFlip2DimRatio(), 1.0);

    simulator->setOutputDirectory("test-output");
    EXPECT_EQ(simulator->getOutputDirectory(), "test-output");
    simulator->setBasePath("test-base");
    EXPECT_EQ(simulator->getBasePath(), "test-base");
    simulator->setRestartEnabled(true);
    EXPECT_TRUE(simulator->getRestartEnabled());
    simulator->setNewPlayerFlag(true);
    EXPECT_TRUE(simulator->getNewPlayerFlag());
    simulator->setStep(7);
    EXPECT_EQ(simulator->getStep(), 7);

    simulator->add_step_output("first\n");
    simulator->add_step_output("second\n");
    EXPECT_EQ(simulator->get_step_output(), "first\nsecond\n");
}

TEST(SimulatorTest, RegistersAndOwnsScalarAndVectorFields) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, Dim3D(16, 16, 1));
    Simulator *simulator = testSim.getSimulator();

    Array3DField3DAdapter<float> externalField;
    externalField.setDim(Dim3D(16, 16, 1));
    simulator->registerConcentrationField("external", &externalField);
    EXPECT_EQ(simulator->getConcentrationFieldByName("external"), &externalField);
    EXPECT_EQ(simulator->getConcentrationFieldByName("missing"), nullptr);
    EXPECT_THROW(simulator->registerConcentrationField("external", &externalField), CC3DException);

    auto *ownedField = simulator->createSharedNumpyConcentrationField("owned");
    ASSERT_NE(ownedField, nullptr);
    ownedField->set(Point3D(2, 1, 0), 6.5f);
    EXPECT_FLOAT_EQ(simulator->getConcentrationFieldByName("owned")->get(Point3D(2, 1, 0)), 6.5f);
    EXPECT_EQ(simulator->getSharedNumpyConcentrationFieldName("owned"), ownedField);
    EXPECT_EQ(simulator->getSharedNumpyConcentrationFieldName("external"), nullptr);
    EXPECT_THROW(simulator->createSharedNumpyConcentrationField("external"), CC3DException);

    auto *vectorField = simulator->createVectorField("velocity");
    ASSERT_NE(vectorField, nullptr);
    EXPECT_EQ(simulator->getVectorFieldByName("velocity"), vectorField);
    EXPECT_EQ(simulator->getVectorFieldByName("missing"), nullptr);
    EXPECT_EQ(simulator->getVectorFieldNameVectorEngineOwned(), std::vector<std::string>{"velocity"});
    EXPECT_THROW(simulator->createVectorField("velocity"), CC3DException);

    simulator->createGenericScalarField<int>("labels");
    EXPECT_NE(simulator->getGenericScalarField<int>("labels"), nullptr);
    EXPECT_EQ(simulator->getGenericScalarField<float>("labels"), nullptr);
    EXPECT_EQ(simulator->getGenericScalarField<int>("missing"), nullptr);
    EXPECT_EQ(simulator->getGenericScalarFieldNameVectorEngineOwned(), std::vector<std::string>{"labels"});
    EXPECT_THROW(simulator->createGenericScalarField<int>("labels"), CC3DException);
    EXPECT_THROW(simulator->createGenericScalarField<int>("external"), CC3DException);

    const auto concentrationNames = simulator->getConcentrationFieldNameVector();
    EXPECT_EQ(concentrationNames, (std::vector<std::string>{"external", "owned"}));
    EXPECT_EQ(simulator->getConcentrationSharedNumpyFieldNameVectorEngineOwned(), std::vector<std::string>{"owned"});
}

TEST(SimulatorTest, StartAndStepAdvanceTheInitializedPottsSimulation) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, Dim3D(16, 16, 1));
    Simulator *simulator = testSim.getSimulator();

    EXPECT_EQ(simulator->getStep(), -1);
    EXPECT_FALSE(simulator->isStepping());
    simulator->start();
    EXPECT_EQ(simulator->getStep(), 0);
    EXPECT_TRUE(simulator->isStepping());

    simulator->step(1);
    EXPECT_EQ(simulator->getStep(), 1);
    const std::string output = simulator->get_step_output();
    EXPECT_NE(output.find("Step 1"), std::string::npos);
    EXPECT_NE(output.find("Cells 0"), std::string::npos);
    EXPECT_NO_THROW(simulator->finish());
}
