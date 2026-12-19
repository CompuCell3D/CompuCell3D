#include <gtest/gtest.h>

#include <CompuCell3D/plugins/PixelTracker/PixelTrackerPlugin.h>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    void configureSimulator(CC3DTestSimulator &testSim, bool trackMedium = false) {
        testSim.addPottsData(Dim3D(12, 12, 1));
        testSim.addCellTypePluginData({{"Medium", 0}, {"A", 1}});
        CC3DXMLElement *data = testSim.addPluginData("PixelTracker");
        if (trackMedium) {
            data->attachElement("TrackMedium");
        }
        testSim.initializeSimulator();
    }

    bool cellTracksPixel(PixelTrackerPlugin *plugin, CellG *cell, const Point3D &point) {
        const auto &pixels = plugin->getPixelTrackerAccessorPtr()->get(cell->extraAttribPtr)->pixelSet;
        return pixels.find(PixelTrackerData(point)) != pixels.end();
    }
}

TEST(PixelTrackerPluginSimulatorTest, TracksCellPixelsWhenAddedAndRemoved) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim);

    PixelTrackerPlugin *plugin = testSim.getPlugin<PixelTrackerPlugin>("PixelTracker");
    ASSERT_NE(plugin, nullptr);
    const Point3D first(5, 5, 0);
    const Point3D second(6, 5, 0);
    CellG *cell = testSim.createCell(first, 1);
    EXPECT_TRUE(cellTracksPixel(plugin, cell, first));
    EXPECT_FALSE(plugin->trackingMedium());

    testSim.getCellField()->set(second, cell);
    EXPECT_TRUE(cellTracksPixel(plugin, cell, second));

    testSim.getCellField()->set(second, nullptr);
    EXPECT_FALSE(cellTracksPixel(plugin, cell, second));
}

TEST(PixelTrackerPluginSimulatorTest, TracksMediumPixelsWhenEnabled) {
    CC3DTestSimulator testSim;
    configureSimulator(testSim, true);

    PixelTrackerPlugin *plugin = testSim.getPlugin<PixelTrackerPlugin>("PixelTracker");
    ASSERT_NE(plugin, nullptr);
    ASSERT_TRUE(plugin->trackingMedium());
    const Point3D point(5, 5, 0);
    auto mediumPixels = plugin->getMediumPixelSet();
    EXPECT_EQ(mediumPixels.count(PixelTrackerData(point)), 1u);

    CellG *cell = testSim.createCell(point, 1);
    mediumPixels = plugin->getMediumPixelSet();
    EXPECT_EQ(mediumPixels.count(PixelTrackerData(point)), 0u);
    EXPECT_TRUE(cellTracksPixel(plugin, cell, point));

    testSim.getCellField()->set(point, nullptr);
    mediumPixels = plugin->getMediumPixelSet();
    EXPECT_EQ(mediumPixels.count(PixelTrackerData(point)), 1u);
    EXPECT_FALSE(cellTracksPixel(plugin, cell, point));
}
