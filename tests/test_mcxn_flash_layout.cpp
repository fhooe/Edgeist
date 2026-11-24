// Geometry checks of the MCX N flash driver, with the values of the MCXN947 (2 MiB at
// 0x00000000, two 1 MiB blocks, 8 KiB sectors, 16-byte phrases). The ROM calls need the board.
#include "test_support.hpp"

#include "edgeist/platform/mcxn/flash_layout.hpp"

namespace {

using namespace edgeist::platform::mcxn;

constexpr FlashLayout kN947 { 0x00000000U, 0x200000U, 0x100000U, 0x2000U };

void test_layout()
{
    EXPECT_TRUE(layout_valid(kN947));
    EXPECT_TRUE(!layout_valid(FlashLayout { 0U, 0x200000U, 0x100000U, 0U }));
    EXPECT_TRUE(!layout_valid(FlashLayout { 0U, 0x200000U, 0x100000U, 0x8U })); // sector smaller than a phrase
    EXPECT_TRUE(!layout_valid(FlashLayout { 0U, 0x180001U, 0x100000U, 0x2000U }));
}

void test_region()
{
    // The checkpoint region of the FRDM-MCXN947 firmware: the last 128 KiB, in block 1.
    EXPECT_TRUE(region_valid(kN947, 0x001E0000U, 0x20000U));
    EXPECT_EQ(block_of(kN947, 0x001E0000U), 1U);
    EXPECT_TRUE(region_valid(kN947, 0x00000000U, 0x100000U)); // all of block 0
    EXPECT_TRUE(!region_valid(kN947, 0x000F0000U, 0x20000U)); // crosses into block 1
    EXPECT_TRUE(!region_valid(kN947, 0x001E1000U, 0x2000U)); // not on a sector boundary
    EXPECT_TRUE(!region_valid(kN947, 0x001E0000U, 0x1000U)); // not whole sectors
    EXPECT_TRUE(!region_valid(kN947, 0x001F0000U, 0x20000U)); // past the end of the flash
    EXPECT_TRUE(!region_valid(kN947, 0x001E0000U, 0U));
    EXPECT_TRUE(!region_valid(kN947, 0xFFFFE000U, 0x4000U)); // must not wrap

    static_assert(region_valid(kN947, 0x001E0000U, 0x20000U));
    static_assert(kPhraseBytes == 16U);
}

} // namespace

int main()
{
    RUN_TEST(test_layout);
    RUN_TEST(test_region);
    return testsupport::finish("Edgeist MCX N flash layout");
}
