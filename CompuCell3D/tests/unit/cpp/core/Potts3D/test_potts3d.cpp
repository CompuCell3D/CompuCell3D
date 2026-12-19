#include <gtest/gtest.h>

#include <CompuCell3D/Potts3D/DefaultAcceptanceFunction.h>
#include <CompuCell3D/Potts3D/EnergyFunction.h>
#include <CompuCell3D/Potts3D/AcceptanceFunction.h>
#include <CompuCell3D/Potts3D/FirstOrderExpansionAcceptanceFunction.h>
#include <CompuCell3D/Potts3D/FixedStepper.h>
#include <CompuCell3D/Potts3D/Stepper.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    class ConstantEnergy final : public EnergyFunction {
    public:
        ConstantEnergy(std::string name, double local, double change)
                : name(std::move(name)), local(local), change(change) {}

        double localEnergy(const Point3D &) override { return local; }
        double changeEnergy(const Point3D &, const CellG *, const CellG *) override { return change; }
        std::string toString() override { return name; }

    private:
        std::string name;
        double local;
        double change;
    };

    class RecordingStepper final : public Stepper, public FixedStepper {
    public:
        void step() override { ++calls; }
        unsigned int calls = 0;
    };

    void configureSimulator(CC3DTestSimulator &testSim, const std::string &algorithm = "Fast",
                            bool trackGlobalBoundary = false, const Dim3D &dim = Dim3D(16, 16, 1)) {
        CC3DXMLElement *pottsData = testSim.addPottsData(dim, 1, 10.0, 1);
        pottsData->attachElement("RandomSeed", "12345");
        pottsData->attachElement("MetropolisAlgorithm", algorithm);
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}});
        if (trackGlobalBoundary) {
            CC3DXMLElement *trackerData = testSim.addPluginData("GlobalBoundaryPixelTracker");
            trackerData->attachElement("NeighborOrder", "1");
        }
        testSim.initializeSimulator();
    }
}

TEST(Potts3DTest, CreatesCellsTracksInventoryAndAssignsIds) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);
    Potts3D *potts = testSim.getPotts();

    ASSERT_EQ(potts->getNumCells(), 0u);
    CellG *first = potts->createCell(12);
    CellG *second = potts->createCell(12);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(first->id, 1);
    EXPECT_EQ(first->clusterId, 12);
    EXPECT_EQ(second->id, 2);
    EXPECT_EQ(second->clusterId, 12);
    EXPECT_EQ(potts->getCellInventory().getCellInventorySize(), 2u);

    const Point3D cellPoint(3, 4, 0);
    CellG *located = potts->createCellG(cellPoint, 30);
    EXPECT_EQ(testSim.getCellField()->get(cellPoint), located);

    CellG *specified = potts->createCellSpecifiedIds(50, 20);
    EXPECT_EQ(specified->id, 50);
    EXPECT_EQ(specified->clusterId, 20);
    EXPECT_EQ(potts->getCellInventory().getCellInventorySize(), 4u);
    EXPECT_THROW(potts->createCellG(Point3D(16, 0, 0)), CC3DException);

    potts->destroyCellG(first);
    EXPECT_EQ(potts->getCellInventory().getCellInventorySize(), 3u);
    EXPECT_EQ(potts->getCellInventory().getCellById(1), nullptr);
    testSim.getCellField()->set(cellPoint, nullptr);
    potts->destroyCellG(located);
    EXPECT_EQ(potts->getCellInventory().getCellInventorySize(), 2u);
}

TEST(Potts3DTest, AggregatesRegisteredEnergyAndSupportsUnregistration) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);
    Potts3D *potts = testSim.getPotts();
    ConstantEnergy first("first", 2.0, -3.0);
    ConstantEnergy second("second", 1.5, 4.0);

    potts->registerEnergyFunctionWithName(&first, "first");
    potts->registerEnergyFunctionWithName(&second, "second");
    EXPECT_DOUBLE_EQ(potts->changeEnergy(Point3D(1, 1, 0), nullptr, nullptr), 1.0);
    EXPECT_DOUBLE_EQ(potts->totalEnergy(), 16 * 16 * 3.5);
    EXPECT_EQ(potts->getEnergyFunctionNames(), (std::vector<std::string>{"first", "second"}));

    potts->unregisterEnergyFunction("first");
    EXPECT_DOUBLE_EQ(potts->changeEnergy(Point3D(1, 1, 0), nullptr, nullptr), 4.0);
    EXPECT_DOUBLE_EQ(potts->totalEnergy(), 16 * 16 * 1.5);
    EXPECT_EQ(potts->getEnergyFunctionNames(), std::vector<std::string>{"second"});
}

TEST(Potts3DTest, ConfiguresAcceptanceMotilityAndMetropolisDispatch) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);
    Potts3D *potts = testSim.getPotts();

    EXPECT_EQ(potts->metropolisFcnPtr, &Potts3D::metropolisFast);
    potts->setMetropolisAlgorithm("bOuNdArYwAlKeR");
    EXPECT_EQ(potts->metropolisFcnPtr, &Potts3D::metropolisBoundaryWalker);
    potts->setMetropolisAlgorithm("not-a-supported-algorithm");
    EXPECT_EQ(potts->metropolisFcnPtr, &Potts3D::metropolisFast);

    potts->setAcceptanceFunctionByName("FirstOrderExpansion");
    EXPECT_NE(dynamic_cast<FirstOrderExpansionAcceptanceFunction *>(potts->getAcceptanceFunction()), nullptr);
    potts->setAcceptanceFunctionByName("unknown");
    EXPECT_NE(dynamic_cast<DefaultAcceptanceFunction *>(potts->getAcceptanceFunction()), nullptr);
    EXPECT_DOUBLE_EQ(potts->getCellTypeMotility(1), 10.0f);
    potts->setCellTypeMotility(static_cast<unsigned char>(1), 3.5f);
    EXPECT_FLOAT_EQ(potts->getCellTypeMotility(1), 3.5f);
    EXPECT_TRUE(potts->hasCellTypeMotility());

    std::vector<unsigned char> frozenTypes{1};
    potts->setFrozenTypeVector(frozenTypes);
    EXPECT_TRUE(potts->checkIfFrozen(1));
    EXPECT_FALSE(potts->checkIfFrozen(0));
}

TEST(Potts3DTest, MetropolisFastPerformsCopiesAndRunsRegisteredSteppers) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, "Fast", false, Dim3D(16, 16, 1));
    Potts3D *potts = testSim.getPotts();
    testSim.getSimulator()->start();
    testSim.createCell(Point3D(4, 4, 0), 1);
    RecordingStepper stepper;
    RecordingStepper fixedStepper;
    potts->registerStepper(&stepper);
    potts->registerFixedStepper(&fixedStepper);

    const unsigned int flips = potts->metropolis(1, 10.0);
    EXPECT_GT(potts->getNumberOfAttemptedEnergyCalculations(), 0u);
    EXPECT_GT(flips, 0u);
    EXPECT_EQ(potts->getNumberOfAcceptedSpinFlips(), flips);
    EXPECT_EQ(fixedStepper.calls, potts->getNumberOfAttempts());
    EXPECT_GT(stepper.calls, 0u);
    EXPECT_EQ(potts->getTemperature(), 10.0);
}

TEST(Potts3DTest, MetropolisBoundaryWalkerUsesGlobalBoundaryPixels) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, "BoundaryWalker", true, Dim3D(16, 16, 1));
    Potts3D *potts = testSim.getPotts();
    testSim.getSimulator()->start();
    testSim.createCell(Point3D(4, 4, 0), 1);
    ASSERT_EQ(potts->metropolisFcnPtr, &Potts3D::metropolisBoundaryWalker);
    ASSERT_FALSE(potts->getBoundaryPixelSetPtr()->empty());

    RecordingStepper stepper;
    potts->registerStepper(&stepper);
    const unsigned int boundaryCount = static_cast<unsigned int>(potts->getBoundaryPixelSetPtr()->size());
    const unsigned int flips = potts->metropolis(1, 10.0);

    EXPECT_GT(potts->getNumberOfAttemptedEnergyCalculations(), 0u);
    EXPECT_GT(flips, 0u);
    EXPECT_EQ(potts->getNumberOfAcceptedSpinFlips(), flips);
    EXPECT_EQ(potts->getNumberOfAttempts(), boundaryCount);
    EXPECT_GT(stepper.calls, 0u);
}
