// Sector map of the STM32F7 flash driver, with the values of the STM32F767ZI (2 MiB,
// RM0410 table 3/4): single bank 4 x 32 KiB, 128 KiB, 7 x 256 KiB; dual bank per bank
// 4 x 16 KiB, 64 KiB, 7 x 128 KiB, bank 2 numbered from 12. The HAL calls need the board.
#include "test_support.hpp"

#include "edgeist/platform/stm32f7/flash_layout.hpp"

namespace {

using namespace edgeist::platform::stm32f7;

constexpr FlashLayout kSingle { 0x08000000U, 0x200000U, false };
constexpr FlashLayout kDual { 0x08000000U, 0x200000U, true };

void test_sector_map()
{
    Sector s {};
    // Single bank: 12 sectors.
    EXPECT_TRUE(sector_by_index(kSingle, 0U, s));
    EXPECT_EQ(s.number, 0U);
    EXPECT_EQ(s.address, 0x08000000U);
    EXPECT_EQ(s.bytes, 0x8000U);
    EXPECT_TRUE(sector_by_index(kSingle, 4U, s));
    EXPECT_EQ(s.address, 0x08020000U);
    EXPECT_EQ(s.bytes, 0x20000U);
    EXPECT_TRUE(sector_by_index(kSingle, 5U, s));
    EXPECT_EQ(s.address, 0x08040000U);
    EXPECT_EQ(s.bytes, 0x40000U);
    EXPECT_TRUE(sector_by_index(kSingle, 11U, s));
    EXPECT_EQ(s.number, 11U);
    EXPECT_EQ(s.address, 0x081C0000U);
    EXPECT_TRUE(!sector_by_index(kSingle, 12U, s));
    // Dual bank: 24 sectors, bank 2 at 0x08100000 numbered from 12.
    EXPECT_TRUE(sector_by_index(kDual, 3U, s));
    EXPECT_EQ(s.address, 0x0800C000U);
    EXPECT_EQ(s.bytes, 0x4000U);
    EXPECT_TRUE(sector_by_index(kDual, 11U, s));
    EXPECT_EQ(s.address, 0x080E0000U);
    EXPECT_EQ(s.bytes, 0x20000U);
    EXPECT_TRUE(sector_by_index(kDual, 12U, s));
    EXPECT_EQ(s.number, 12U);
    EXPECT_EQ(s.address, 0x08100000U);
    EXPECT_EQ(s.bytes, 0x4000U);
    EXPECT_TRUE(sector_by_index(kDual, 23U, s));
    EXPECT_EQ(s.number, 23U);
    EXPECT_EQ(s.address, 0x081E0000U);
    EXPECT_TRUE(!sector_by_index(kDual, 24U, s));
    // The 1 MiB devices have 8 sectors per bank.
    EXPECT_TRUE(sector_by_index(FlashLayout { 0x08000000U, 0x100000U, false }, 7U, s));
    EXPECT_EQ(s.address, 0x080C0000U);
    EXPECT_TRUE(!sector_by_index(FlashLayout { 0x08000000U, 0x100000U, false }, 8U, s));
    EXPECT_TRUE(!sector_by_index(FlashLayout { 0x08000000U, 0x80000U, false }, 0U, s)); // unsupported size
}

void test_checkpoint_region()
{
    Sector first {};
    std::uint32_t count = 0;
    // The checkpoint region of the NUCLEO-F767ZI firmware: the last 512 KiB.
    EXPECT_TRUE(region_sectors(kSingle, 0x08180000U, 0x80000U, first, count));
    EXPECT_EQ(first.number, 10U);
    EXPECT_EQ(first.bytes, 0x40000U);
    EXPECT_EQ(count, 2U);
    // The same addresses with nDBANK cleared: four 128 KiB sectors of bank 2.
    EXPECT_TRUE(region_sectors(kDual, 0x08180000U, 0x80000U, first, count));
    EXPECT_EQ(first.number, 20U);
    EXPECT_EQ(first.bytes, 0x20000U);
    EXPECT_EQ(count, 4U);
    // Invalid regions.
    EXPECT_TRUE(!region_sectors(kSingle, 0x08180000U, 0U, first, count));
    EXPECT_TRUE(!region_sectors(kSingle, 0x08190000U, 0x40000U, first, count)); // not on a sector boundary
    EXPECT_TRUE(!region_sectors(kSingle, 0x08180000U, 0x50000U, first, count)); // ends inside a sector
    EXPECT_TRUE(!region_sectors(kSingle, 0x08000000U, 0x28000U, first, count)); // 32 KiB and 128 KiB sectors mixed
    EXPECT_TRUE(!region_sectors(kSingle, 0x081C0000U, 0x80000U, first, count)); // past the end of the flash
    EXPECT_TRUE(!region_sectors(kDual, 0x080E0000U, 0x40000U, first, count)); // across the bank boundary
    EXPECT_TRUE(!region_sectors(kSingle, 0x07FC0000U, 0x40000U, first, count)); // below the flash

    static_assert(kWordBytes == 4U);
    static_assert(layout_valid(kSingle));
}

} // namespace

int main()
{
    RUN_TEST(test_sector_map);
    RUN_TEST(test_checkpoint_region);
    return testsupport::finish("Edgeist STM32F7 flash layout");
}
