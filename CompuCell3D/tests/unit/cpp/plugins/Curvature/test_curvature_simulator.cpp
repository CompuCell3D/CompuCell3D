#include <gtest/gtest.h>

#include <CompuCell3D/CC3DExceptions.h>
#include <CompuCell3D/plugins/Curvature/CurvaturePlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

TEST(CurvaturePluginSimulatorTest, RejectsDuplicateInternalTypeParameters) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}, {"B", 2}});
    testSim.addPluginData("VolumeTracker");
    CC3DXMLElement *pluginData = testSim.addPluginData("Curvature");
    for (int i = 0; i < 2; ++i) {
        CC3DXMLElement *parameters = pluginData->attachElement("InternalParameters");
        parameters->attachAttribute("Type1", "A");
        parameters->attachAttribute("Type2", "B");
        parameters->attachElement("Lambda", "2.0");
    }

    EXPECT_THROW(testSim.initializeSimulator(), CC3DException);
}
