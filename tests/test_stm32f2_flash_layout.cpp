// Sector map of the STM32F2 flash driver, with the values of the STM32F207IG (1 MiB,
// RM0033 table 3): 4 x 16 KiB, 64 KiB, 7 x 128 KiB in one bank. The HAL calls need the board.
#include "test_support.hpp"

#include "edgeist/platform/stm32f2/flash_layout.hpp"

namespace {

using namespace edgeist::platform::stm32f2;

constexpr FlashLayout kF207IG { 0x08000000U, 0x100000U };

void test_sector_map()
{
    Sector s {};
    EXPECT_TRUE(sector_by_index(kF207IG, 0U, s));
    EXPECT_EQ(s.number, 0U);
    EXPECT_EQ(s.address, 0x08000000U);
    EXPECT_EQ(s.bytes, 0x4000U);
    EXPECT_TRUE(sector_by_index(kF207IG, 3U, s));
    EXPECT_EQ(s.address, 0x0800C000U);
    EXPECT_EQ(s.bytes, 0x4000U);
    EXPECT_TRUE(sector_by_index(kF207IG, 4U, s));
    EXPECT_EQ(s.address, 0x08010000U);
    EXPECT_EQ(s.bytes, 0x10000U);
    EXPECT_TRUE(sector_by_index(kF207IG, 5U, s));
    EXPECT_EQ(s.address, 0x08020000U);
    EXPECT_EQ(s.bytes, 0x20000U);
    EXPECT_TRUE(sector_by_index(kF207IG, 11U, s));
    EXPECT_EQ(s.number, 11U);
    EXPECT_EQ(s.address, 0x080E0000U);
    EXPECT_EQ(s.bytes, 0x20000U);
    EXPECT_TRUE(!sector_by_index(kF207IG, 12U, s));
    // A 512 KiB device ends with sector 7; 128 KiB with sector 4; other sizes are not STM32F2.
    EXPECT_TRUE(sector_by_index(FlashLayout { 0x08000000U, 0x80000U }, 7U, s));
    EXPECT_EQ(s.address, 0x08060000U);
    EXPECT_TRUE(!sector_by_index(FlashLayout { 0x08000000U, 0x80000U }, 8U, s));
    EXPECT_TRUE(sector_by_index(FlashLayout { 0x08000000U, 0x20000U }, 4U, s));
    EXPECT_TRUE(!sector_by_index(FlashLayout { 0x08000000U, 0x20000U }, 5U, s));
    EXPECT_TRUE(!sector_by_index(FlashLayout { 0x08000000U, 0x200000U }, 0U, s));
    EXPECT_TRUE(!sector_by_index(FlashLayout { 0x08000000U, 0x30000U }, 0U, s));
}

void test_checkpoint_region()
{
    Sector first {};
    std::uint32_t count = 0;
    // The checkpoint region of the MCBSTM32F200 firmware: sectors 10 and 11, the last 256 KiB.
    EXPECT_TRUE(region_sectors(kF207IG, 0x080C0000U, 0x40000U, first, count));
    EXPECT_EQ(first.number, 10U);
    EXPECT_EQ(first.bytes, 0x20000U);
    EXPECT_EQ(count, 2U);
    // Four 16 KiB sectors are a valid region as well.
    EXPECT_TRUE(region_sectors(kF207IG, 0x08000000U, 0x10000U, first, count));
    EXPECT_EQ(count, 4U);
    // Mixed sizes (16 KiB and 64 KiB), a region ending inside a sector, one outside the flash.
    EXPECT_TRUE(!region_sectors(kF207IG, 0x0800C000U, 0x14000U, first, count));
    EXPECT_TRUE(!region_sectors(kF207IG, 0x080C0000U, 0x30000U, first, count));
    EXPECT_TRUE(!region_sectors(kF207IG, 0x080E0000U, 0x40000U, first, count));
    EXPECT_TRUE(!region_sectors(kF207IG, 0x080C1000U, 0x20000U, first, count));
    EXPECT_TRUE(!region_sectors(kF207IG, 0x07FF0000U, 0x20000U, first, count));
}

} // namespace

int main()
{
    RUN_TEST(test_sector_map);
    RUN_TEST(test_checkpoint_region);
    return testsupport::finish("Edgeist STM32F2 flash layout");
}
