// Geometry checks of the BL616 flash driver, with the values of the Sipeed M0S Dock (4 MiB SPI NOR
// flash, the boot header in its first 4 KiB, the firmware mapped from flash offset 0x1000 at
// 0xA0000000). The flash operations need the board.
#include "test_support.hpp"

#include "edgeist/platform/bl616/flash_layout.hpp"

namespace {

using namespace edgeist::platform::bl616;

constexpr XipMapping kM0s { 0x1000U, 0x400000U };

void test_mapping()
{
    EXPECT_TRUE(mapping_valid(kM0s));
    EXPECT_TRUE(mapping_valid(XipMapping { 0x0U, 0x400000U })); // a firmware without boot header in front
    EXPECT_TRUE(!mapping_valid(XipMapping { 0x1000U, 0U }));
    EXPECT_TRUE(!mapping_valid(XipMapping { 0x800U, 0x400000U })); // image offset not on a sector
    EXPECT_TRUE(!mapping_valid(XipMapping { 0x400000U, 0x400000U })); // image offset past the flash
    EXPECT_TRUE(!mapping_valid(XipMapping { 0x1000U, 0x8000000U })); // larger than the XIP window
}

void test_offsets()
{
    // The window starts at the image offset: its first byte is flash offset 0x1000.
    EXPECT_EQ(flash_offset_of(kM0s, 0xA0000000U), 0x1000U);
    // The checkpoint region of the M0S Dock firmware: the last MiB of the flash, from offset 0x300000
    // (CHECKPOINT of startup/sipeed_m0s_dock.ld).
    EXPECT_EQ(flash_offset_of(kM0s, 0xA02FF000U), 0x300000U);
    EXPECT_EQ(flash_offset_of(XipMapping { 0x0U, 0x400000U }, 0xA0300000U), 0x300000U);
}

void test_region()
{
    EXPECT_TRUE(region_valid(kM0s, 0xA02FF000U, 0x100000U)); // the checkpoint region, up to the end of the flash
    EXPECT_TRUE(region_valid(kM0s, 0xA0000000U, 0x1000U)); // the first sector of the window
    EXPECT_TRUE(!region_valid(kM0s, 0xA0300000U, 0x100000U)); // one sector past the end of the flash
    EXPECT_TRUE(!region_valid(kM0s, 0xA02FF800U, 0x1000U)); // not on a sector boundary
    EXPECT_TRUE(!region_valid(kM0s, 0xA02FF000U, 0x800U)); // not whole sectors
    EXPECT_TRUE(!region_valid(kM0s, 0xA02FF000U, 0U));
    EXPECT_TRUE(!region_valid(kM0s, 0x9FFFF000U, 0x1000U)); // in front of the window
    EXPECT_TRUE(!region_valid(kM0s, 0xFFFFF000U, 0x2000U)); // must not wrap
    EXPECT_TRUE(!region_valid(XipMapping { 0x1000U, 0U }, 0xA02FF000U, 0x1000U));

    static_assert(region_valid(kM0s, 0xA02FF000U, 0x100000U));
    static_assert(kSectorBytes == 4096U && kProgramBytes == 4U);
}

} // namespace

int main()
{
    RUN_TEST(test_mapping);
    RUN_TEST(test_offsets);
    RUN_TEST(test_region);
    return testsupport::finish("Edgeist BL616 flash layout");
}
