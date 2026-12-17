#include <gtest/gtest.h>

#include <CompuCell3D/plugins/CellType/CellTypePlugin.h>

#include <algorithm>
#include <string>
#include <vector>

#include "CC3DTestSimulator.h"

using namespace CompuCell3D;

namespace {
    CC3DXMLElement *addCellType(CC3DXMLElement *cellTypeData, const std::string &name, int typeId = -1,
                                bool freeze = false) {
        CC3DXMLElement *cellType = cellTypeData->attachElement("CellType");
        cellType->attachAttribute("TypeName", name);
        if (typeId >= 0) {
            cellType->attachAttribute("TypeId", std::to_string(typeId));
        }
        if (freeze) {
            cellType->attachAttribute("Freeze", "");
        }
        return cellType;
    }
}

TEST(CellTypePluginSimulatorTest, MapsExplicitAndImplicitIdsAndFreezesConfiguredTypes) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));

    CC3DXMLElement *cellTypeData = testSim.addPluginData("CellType");
    addCellType(cellTypeData, "Medium", 0);
    addCellType(cellTypeData, "A", 2, true);
    addCellType(cellTypeData, "B");
    testSim.initializeSimulator();

    CellTypePlugin *plugin = testSim.getPlugin<CellTypePlugin>("CellType");
    ASSERT_NE(plugin, nullptr);
    EXPECT_EQ(plugin->getTypeId("Medium"), 0);
    EXPECT_EQ(plugin->getTypeId("B"), 1);
    EXPECT_EQ(plugin->getTypeId("A"), 2);
    EXPECT_EQ(plugin->getTypeName(0), "Medium");
    EXPECT_EQ(plugin->getTypeName(1), "B");
    EXPECT_EQ(plugin->getTypeName(2), "A");
    EXPECT_EQ(plugin->getMaxTypeId(), 2);

    CellG *cell = testSim.createCell(Point3D(5, 5, 0), plugin->getTypeId("A"));
    EXPECT_EQ(plugin->getCellType(cell), 2);
    EXPECT_EQ(plugin->getCellType(nullptr), 0);

    const std::vector<unsigned char> frozenTypes = testSim.getPotts()->getFrozenTypeVector();
    ASSERT_EQ(frozenTypes.size(), 1);
    EXPECT_EQ(frozenTypes.front(), 2);

    const std::vector<unsigned char> typeIds = plugin->getTypeIds();
    EXPECT_EQ(typeIds.size(), 3);
    EXPECT_TRUE(std::find(typeIds.begin(), typeIds.end(), 0) != typeIds.end());
    EXPECT_TRUE(std::find(typeIds.begin(), typeIds.end(), 1) != typeIds.end());
    EXPECT_TRUE(std::find(typeIds.begin(), typeIds.end(), 2) != typeIds.end());
}

TEST(CellTypePluginSimulatorTest, RejectsDuplicateTypeIds) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    CC3DXMLElement *cellTypeData = testSim.addPluginData("CellType");
    addCellType(cellTypeData, "Medium", 0);
    addCellType(cellTypeData, "A", 1);
    addCellType(cellTypeData, "B", 1);

    EXPECT_THROW(testSim.initializeSimulator(), CC3DException);
}

TEST(CellTypePluginSimulatorTest, RejectsDuplicateTypeNames) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    CC3DXMLElement *cellTypeData = testSim.addPluginData("CellType");
    addCellType(cellTypeData, "Medium", 0);
    addCellType(cellTypeData, "A", 1);
    addCellType(cellTypeData, "A", 2);

    EXPECT_THROW(testSim.initializeSimulator(), CC3DException);
}

TEST(CellTypePluginSimulatorTest, RequiresMediumToHaveTypeIdZero) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    CC3DXMLElement *cellTypeData = testSim.addPluginData("CellType");
    addCellType(cellTypeData, "Medium", 1);
    addCellType(cellTypeData, "A", 0);

    EXPECT_THROW(testSim.initializeSimulator(), CC3DException);
}

TEST(CellTypePluginSimulatorTest, ThrowsForUnknownNamesAndIds) {
    CC3DTestSimulator testSim;
    testSim.addPottsData(Dim3D(12, 12, 1));
    testSim.addCellTypePluginData({
                                           {"Medium", 0},
                                           {"A",      1},
                                   });
    testSim.initializeSimulator();

    CellTypePlugin *plugin = testSim.getPlugin<CellTypePlugin>("CellType");
    ASSERT_NE(plugin, nullptr);
    EXPECT_THROW(plugin->getTypeId("Missing"), CC3DException);
    EXPECT_THROW(plugin->getTypeName(2), CC3DException);
}
