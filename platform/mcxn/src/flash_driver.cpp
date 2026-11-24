#include "edgeist/platform/mcxn/flash_driver.hpp"

#include <array>
#include <cstring>

#include "edgeist/platform/mcxn/flash_layout.hpp"
#include "fsl_device_registers.h"
#include "fsl_flash.h"

namespace edgeist::platform::mcxn {

namespace {

    flash_config_t g_rom_config {};


    [[nodiscard]] auto device_layout() noexcept -> FlashLayout
    {
        return FlashLayout { 0x00000000U, FSL_FEATURE_FLASH_PFLASH_BLOCK_SIZE * FSL_FEATURE_FLASH_PFLASH_BLOCK_COUNT,
            FSL_FEATURE_FLASH_PFLASH_BLOCK_SIZE, FSL_FEATURE_FLASH_PFLASH_SECTOR_SIZE };
    }

    // Reads after an erase or a program must see the flash, not the caches in front of it.
    auto clear_caches() noexcept -> void
    {
        SYSCON->LPCAC_CTRL |= SYSCON_LPCAC_CTRL_CLR_LPCAC_MASK;
        SYSCON->NVM_CTRL |= SYSCON_NVM_CTRL_CLR_FLASH_CACHE_MASK;
        SYSCON->NVM_CTRL &= ~SYSCON_NVM_CTRL_CLR_FLASH_CACHE_MASK;
        __DSB();
        __ISB();
    }

    // The ROM driver runs from ROM; interrupts stay off while it drives the flash controller, so
    // no handler is fetched from a flash block that is busy.
    class IrqGuard {
    public:
        IrqGuard() noexcept : primask_(__get_PRIMASK()) { __disable_irq(); }
        ~IrqGuard() { __set_PRIMASK(primask_); }
        IrqGuard(const IrqGuard&) = delete;
        auto operator=(const IrqGuard&) -> IrqGuard& = delete;

    private:
        std::uint32_t primask_;
    };

    constexpr std::uint32_t kFmuProgramPhrase = 0x24U; // FMU command PGMPHR
    constexpr std::uint32_t kFmuErrors = FMU_FSTAT_ACCERR_MASK | FMU_FSTAT_PVIOL_MASK | FMU_FSTAT_CMDABT_MASK | FMU_FSTAT_FAIL_MASK;

    // Programs one 16-byte phrase with the FMU "program phrase" command; returns FSTAT. The boot
    // ROM's FLASH_Program() only takes whole 128-byte pages (it answers smaller writes with
    // kStatus_FLASH_AlignmentError), while CheckpointManager writes header, payload and commit
    // marker as separate phrases. Same sequence as the SDK's flash_k4 driver. Runs from RAM with
    // interrupts off, so no instruction is fetched from flash while the FMU is busy.
    __attribute__((section(".ramfunc"), noinline)) auto fmu_program_phrase(std::uint32_t address, const std::uint32_t* words) noexcept
        -> std::uint32_t
    {
        while ((FMU0->FSTAT & FMU_FSTAT_CCIF_MASK) == 0U) { }
        if ((FMU0->FSTAT & FMU_FSTAT_DFDIF_MASK) != 0U) {
            FMU0->FSTAT = FMU_FSTAT_DFDIF_MASK; // acknowledge an old ECC event
        }
        FMU0->FSTAT = FMU_FSTAT_CMDABT_MASK | FMU_FSTAT_ACCERR_MASK | FMU_FSTAT_PVIOL_MASK;
        FMU0->FCCOB[0] = kFmuProgramPhrase;
        FMU0->FSTAT = FMU_FSTAT_CCIF_MASK; // launch
        while ((FMU0->FSTAT & FMU_FSTAT_PEWEN_MASK) == 0U) { }
        auto* target = reinterpret_cast<volatile std::uint32_t*>(address);
        for (std::uint32_t i = 0; i < 4U; ++i) {
            target[i] = words[i];
        }
        while ((FMU0->FSTAT & FMU_FSTAT_PERDY_MASK) == 0U) { }
        FMU0->FSTAT = FMU_FSTAT_PERDY_MASK;
        while ((FMU0->FSTAT & FMU_FSTAT_CCIF_MASK) == 0U) { }
        return FMU0->FSTAT;
    }

} // namespace

auto McxnFlashDriver::init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status
{
    initialized_ = false;
    const auto layout = device_layout();
    if (region_start > 0xFFFFFFFFU || region_bytes > 0xFFFFFFFFU
        || !region_valid(layout, static_cast<std::uint32_t>(region_start), static_cast<std::uint32_t>(region_bytes))) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region must be whole flash sectors inside one flash block");
    }
    if (FLASH_Init(&g_rom_config) != kStatus_Success) {
        return make_status(ErrorCode::StorageError, "flash ROM driver init failed");
    }
    geometry_ = FlashGeometry {};
    geometry_.base_address = region_start;
    geometry_.size_bytes = region_bytes;
    geometry_.sector_bytes = layout.sector_bytes;
    geometry_.program_bytes = kPhraseBytes;
    geometry_.erased_value = std::byte { 0xFF };
    ecc_errors_ = 0;
    initialized_ = true;
    return Status::success();
}

auto McxnFlashDriver::erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    const std::size_t sectors = geometry_.size_bytes / geometry_.sector_bytes;
    if (sector_count == 0U || first_sector >= sectors || sector_count > sectors - first_sector) {
        return make_status(ErrorCode::OutOfBounds, "erase range outside the checkpoint region");
    }
    const auto address = static_cast<std::uint32_t>(geometry_.base_address + first_sector * geometry_.sector_bytes);
    const auto bytes = static_cast<std::uint32_t>(sector_count * geometry_.sector_bytes);
    status_t result = kStatus_Fail;
    {
        const IrqGuard guard;
        result = FLASH_Erase(&g_rom_config, address, bytes, kFLASH_ApiEraseKey);
        clear_caches();
    }
    return result == kStatus_Success ? Status::success() : make_status(ErrorCode::StorageError, "flash sector erase failed");
}

auto McxnFlashDriver::program(std::size_t offset, ConstByteSpan data) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset > geometry_.size_bytes || data.size() > geometry_.size_bytes - offset) {
        return make_status(ErrorCode::OutOfBounds, "program range outside the checkpoint region");
    }
    if (offset % kPhraseBytes != 0U || data.size() % kPhraseBytes != 0U) {
        return make_status(ErrorCode::InvalidArgument, "flash is programmed in whole phrases (16 bytes)");
    }
    std::uint32_t fstat = 0;
    for (std::size_t done = 0; done < data.size() && (fstat & kFmuErrors) == 0U; done += kPhraseBytes) {
        std::array<std::uint32_t, 4> words {};
        std::memcpy(words.data(), data.data() + done, kPhraseBytes);
        const auto address = static_cast<std::uint32_t>(geometry_.base_address + offset + done);
        const IrqGuard guard;
        fstat = fmu_program_phrase(address, words.data());
        clear_caches();
    }
    return (fstat & kFmuErrors) == 0U ? Status::success() : make_status(ErrorCode::StorageError, "flash phrase programming failed");
}

auto McxnFlashDriver::read(std::size_t offset, ByteSpan destination) const noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset > geometry_.size_bytes || destination.size() > geometry_.size_bytes - offset) {
        return make_status(ErrorCode::OutOfBounds, "read range outside the checkpoint region");
    }
    // A slot whose programming was cut off can hold phrases with uncorrectable ECC errors. A
    // data read of such a phrase is a bus fault (SystemInit() enables that), and the boot ROM's
    // FLASH_Read() faults the same way (seen on the board). For the copy, the bus error is
    // switched off (SYSCON NVM_CTRL DIS_MBECC_ERR_DATA); the FMU still records the event in
    // FSTAT[DFDIF], so the read is reported as failed and the caller's CRC check has the last word.
    bool ecc_error = false;
    {
        const IrqGuard guard;
        const std::uint32_t nvm_ctrl = SYSCON->NVM_CTRL;
        FMU0->FSTAT = FMU_FSTAT_DFDIF_MASK;
        SYSCON->NVM_CTRL = nvm_ctrl | SYSCON_NVM_CTRL_DIS_MBECC_ERR_DATA_MASK;
        __DSB();
        std::memcpy(destination.data(), reinterpret_cast<const void*>(geometry_.base_address + offset), destination.size());
        __DSB();
        ecc_error = (FMU0->FSTAT & FMU_FSTAT_DFDIF_MASK) != 0U;
        FMU0->FSTAT = FMU_FSTAT_DFDIF_MASK;
        SYSCON->NVM_CTRL = nvm_ctrl;
        if (ecc_error) {
            SYSCON->LPCAC_CTRL |= SYSCON_LPCAC_CTRL_CLR_LPCAC_MASK; // do not keep the bad line cached
        }
    }
    if (ecc_error) {
        ++ecc_errors_;
        return make_status(ErrorCode::StorageError, "flash ECC error while reading (interrupted programming?)");
    }
    return Status::success();
}

auto McxnFlashDriver::mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
{
    (void)offset;
    (void)bytes;
    return nullptr; // a direct read could hit an ECC error, which is a bus fault on this chip
}

} // namespace edgeist::platform::mcxn
