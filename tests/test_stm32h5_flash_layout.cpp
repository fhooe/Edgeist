// F2: sector arithmetic of the STM32H5 flash driver, with the values of the STM32H563
// (stm32h563xx.h: FLASH_BASE 0x08000000, 2 x 1 MiB banks, FLASH_SECTOR_SIZE 0x2000,
// FLASH_SECTOR_NB 128). The HAL calls themselves need the board.
#include "test_support.hpp"

#include "edgeist/platform/stm32h5/flash_layout.hpp"

namespace {

using namespace edgeist::platform::stm32h5;

constexpr FlashLayout kH563 { 0x08000000U, 0x00100000U, 0x2000U, 128U };

void test_region_validation()
{
    EXPECT_TRUE(layout_valid(kH563));
    EXPECT_TRUE(!layout_valid(FlashLayout { 0x08000000U, 0x00100000U, 0x2000U, 64U })); // sectors do not fill the bank
    EXPECT_TRUE(!layout_valid(FlashLayout { 0x08000000U, 0x00100000U, 0U, 128U }));
    EXPECT_TRUE(!layout_valid(FlashLayout { 0x08000000U, 0x1008U, 0x8U, 0x201U })); // sector smaller than a quad-word

    // The checkpoint region of the NUCLEO-H563ZI firmware: 16 sectors below the last 64 KiB.
    EXPECT_TRUE(region_valid(kH563, 0x081D0000U, 0x20000U));
    EXPECT_TRUE(region_valid(kH563, 0x08000000U, 0x00200000U)); // the whole flash
    EXPECT_TRUE(!region_valid(kH563, 0x081D0000U, 0U));
    EXPECT_TRUE(!region_valid(kH563, 0x081D1000U, 0x20000U)); // not on a sector boundary
    EXPECT_TRUE(!region_valid(kH563, 0x081D0000U, 0x1F000U)); // length not a multiple of a sector
    EXPECT_TRUE(!region_valid(kH563, 0x081F0000U, 0x20000U)); // runs past the end of bank 2
    EXPECT_TRUE(!region_valid(kH563, 0x07FFE000U, 0x2000U));  // below the flash
    EXPECT_TRUE(!region_valid(kH563, 0xFFFFE000U, 0x4000U));  // address arithmetic must not wrap
}

void test_erase_planning()
{
    std::array<EraseRun, 2> runs {};
    // Inside the first bank.
    EXPECT_EQ(plan_erase(kH563, 0x08004000U, 3U, runs), 1U);
    EXPECT_TRUE(!runs[0].second_bank);
    EXPECT_EQ(runs[0].first_sector, 2U);
    EXPECT_EQ(runs[0].count, 3U);
    // Inside the second bank: sector numbers start again at 0.
    EXPECT_EQ(plan_erase(kH563, 0x081D0000U, 16U, runs), 1U);
    EXPECT_TRUE(runs[0].second_bank);
    EXPECT_EQ(runs[0].first_sector, 104U);
    EXPECT_EQ(runs[0].count, 16U);
    EXPECT_EQ(plan_erase(kH563, 0x081FE000U, 1U, runs), 1U);
    EXPECT_EQ(runs[0].first_sector, 127U);
    // Across the bank boundary: one request per bank.
    EXPECT_EQ(plan_erase(kH563, 0x080FC000U, 5U, runs), 2U);
    EXPECT_TRUE(!runs[0].second_bank);
    EXPECT_EQ(runs[0].first_sector, 126U);
    EXPECT_EQ(runs[0].count, 2U);
    EXPECT_TRUE(runs[1].second_bank);
    EXPECT_EQ(runs[1].first_sector, 0U);
    EXPECT_EQ(runs[1].count, 3U);
    // Exactly up to the boundary stays one request.
    EXPECT_EQ(plan_erase(kH563, 0x080FC000U, 2U, runs), 1U);
    EXPECT_EQ(runs[0].count, 2U);
    // Invalid requests.
    EXPECT_EQ(plan_erase(kH563, 0x081D0000U, 0U, runs), 0U);
    EXPECT_EQ(plan_erase(kH563, 0x081D0010U, 1U, runs), 0U);
    EXPECT_EQ(plan_erase(kH563, 0x081FE000U, 2U, runs), 0U);
    EXPECT_EQ(plan_erase(kH563, 0x08000000U, 257U, runs), 0U);
    EXPECT_EQ(plan_erase(kH563, 0x08000000U, 256U, runs), 2U);

    // Usable in constant expressions, e.g. for static checks of a board's linker constants.
    static_assert(region_valid(kH563, 0x081D0000U, 0x20000U));
    static_assert(kQuadWordBytes == 16U);
}

} // namespace

int main()
{
    RUN_TEST(test_region_validation);
    RUN_TEST(test_erase_planning);
    return testsupport::finish("Edgeist STM32H5 flash layout");
}
