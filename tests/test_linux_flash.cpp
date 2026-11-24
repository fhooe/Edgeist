// The flash driver of a Linux board (platform/linux): the checkpoint slots in a file that the board maps
// read-only (boards/common/drivers/linux_board). Erase and program behave like NOR flash, every write
// reaches the file, the mapping sees it at once, and a checkpoint survives "a restart" (a new mapping
// and a new driver on the same file). Runs on every Linux host.
#include "test_support.hpp"

#include "edgeist/platform/linux/flash_driver.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

using namespace testsupport;
using edgeist::platform::linux_os::LinuxFlashDriver;

constexpr std::size_t kSectors = 8U;
constexpr std::size_t kBytes = kSectors * LinuxFlashDriver::kSectorBytes;

// A storage file of erased sectors, mapped as the board maps it.
class StorageFile {
public:
    StorageFile()
        : path_(unique_temp_path("linux_flash", ".bin"))
    {
        const int fd = ::open(path_.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        std::vector<std::uint8_t> erased(kBytes, 0xFFU);
        EXPECT_TRUE(fd >= 0 && ::write(fd, erased.data(), erased.size()) == static_cast<ssize_t>(erased.size()));
        ::close(fd);
        map();
    }
    StorageFile(const StorageFile&) = delete;
    auto operator=(const StorageFile&) -> StorageFile& = delete;
    ~StorageFile()
    {
        unmap();
        std::remove(path_.c_str());
    }

    auto map() -> void
    {
        const int fd = ::open(path_.c_str(), O_RDONLY);
        void* region = ::mmap(nullptr, kBytes, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        EXPECT_TRUE(region != MAP_FAILED);
        region_ = static_cast<const std::uint8_t*>(region);
    }
    auto unmap() -> void
    {
        if (region_ != nullptr) {
            ::munmap(const_cast<std::uint8_t*>(region_), kBytes);
            region_ = nullptr;
        }
    }
    [[nodiscard]] auto start() const -> std::uintptr_t { return reinterpret_cast<std::uintptr_t>(region_); }
    [[nodiscard]] auto region() const -> const std::uint8_t* { return region_; }
    // The bytes of the file itself, read past the mapping.
    [[nodiscard]] auto on_disk(std::size_t offset, std::size_t bytes) const -> std::vector<std::uint8_t>
    {
        std::vector<std::uint8_t> data(bytes);
        const int fd = ::open(path_.c_str(), O_RDONLY);
        EXPECT_TRUE(::pread(fd, data.data(), bytes, static_cast<off_t>(offset)) == static_cast<ssize_t>(bytes));
        ::close(fd);
        return data;
    }

private:
    std::string path_;
    const std::uint8_t* region_ { nullptr };
};

auto bytes(std::initializer_list<int> values) -> std::vector<std::byte>
{
    std::vector<std::byte> out;
    for (const int v : values) {
        out.push_back(static_cast<std::byte>(v));
    }
    return out;
}

void test_geometry_and_nor_semantics()
{
    StorageFile file;
    LinuxFlashDriver flash;
    EXPECT_OK(flash.init(file.start(), kBytes));
    EXPECT_EQ(flash.geometry().size_bytes, kBytes);
    EXPECT_EQ(flash.geometry().sector_bytes, 4096U);
    EXPECT_EQ(flash.geometry().program_bytes, 4U);
    EXPECT_TRUE(std::string(flash.path()).find("linux_flash") != std::string::npos);

    const auto first = bytes({ 0x0F, 0x3C, 0xFF, 0x00 });
    EXPECT_OK(flash.program(4096U, edgeist::ConstByteSpan(first.data(), first.size())));
    EXPECT_EQ(file.region()[4096], 0x0FU); // the mapping sees the write at once
    EXPECT_EQ(file.on_disk(4096U, 4U)[1], 0x3CU); // and the file holds it
    // Programming clears bits only.
    const auto second = bytes({ 0xF0, 0xFF, 0x0F, 0xFF });
    EXPECT_OK(flash.program(4096U, edgeist::ConstByteSpan(second.data(), second.size())));
    EXPECT_EQ(file.region()[4096], 0x00U);
    EXPECT_EQ(file.region()[4097], 0x3CU);
    EXPECT_EQ(file.region()[4098], 0x0FU);
    std::vector<std::byte> read(4U);
    EXPECT_OK(flash.read(4096U, edgeist::ByteSpan(read.data(), read.size())));
    EXPECT_EQ(static_cast<int>(read[2]), 0x0F);
    EXPECT_TRUE(flash.mapped(4096U, 4U) == reinterpret_cast<const std::byte*>(file.region() + 4096));
    // Erase sets the sector back to 0xFF, the others stay.
    EXPECT_OK(flash.erase(1U, 1U));
    EXPECT_EQ(file.region()[4096], 0xFFU);
    EXPECT_EQ(file.on_disk(4096U, 4U)[0], 0xFFU);
}

void test_errors()
{
    StorageFile file;
    LinuxFlashDriver flash;
    std::vector<std::byte> data(4U);
    EXPECT_CODE(flash.program(0U, edgeist::ConstByteSpan(data.data(), data.size())), edgeist::ErrorCode::NotInitialized);
    EXPECT_CODE(flash.init(0U, kBytes), edgeist::ErrorCode::InvalidArgument);
    EXPECT_CODE(flash.init(file.start(), kBytes - 1U), edgeist::ErrorCode::InvalidArgument);
    // Memory that is no mapping of a file.
    std::vector<std::uint8_t> heap(kBytes + 4096U);
    const auto aligned = (reinterpret_cast<std::uintptr_t>(heap.data()) + 4095U) & ~static_cast<std::uintptr_t>(4095U);
    EXPECT_CODE(flash.init(aligned, kBytes), edgeist::ErrorCode::InvalidArgument);
    EXPECT_OK(flash.init(file.start(), kBytes));
    EXPECT_CODE(flash.program(2U, edgeist::ConstByteSpan(data.data(), data.size())), edgeist::ErrorCode::InvalidArgument);
    EXPECT_CODE(flash.program(kBytes, edgeist::ConstByteSpan(data.data(), data.size())), edgeist::ErrorCode::OutOfBounds);
    EXPECT_CODE(flash.erase(kSectors, 1U), edgeist::ErrorCode::OutOfBounds);
    EXPECT_CODE(flash.read(kBytes - 2U, edgeist::ByteSpan(data.data(), data.size())), edgeist::ErrorCode::OutOfBounds);
    EXPECT_TRUE(flash.mapped(kBytes - 2U, 4U) == nullptr);
}

void test_checkpoint_survives_a_restart()
{
    StorageFile file;
    std::vector<std::byte> factory(1000U);
    for (std::size_t i = 0; i < factory.size(); ++i) {
        factory[i] = static_cast<std::byte>(i * 7U);
    }
    std::vector<std::byte> trained(factory);
    for (std::size_t i = 0; i < trained.size(); i += 3U) {
        trained[i] = static_cast<std::byte>(0xA5);
    }
    {
        LinuxFlashDriver flash;
        EXPECT_OK(flash.init(file.start(), kBytes));
        edgeist::CheckpointManager checkpoints(flash, edgeist::ConstByteSpan(factory.data(), factory.size()), 0x1234U);
        EXPECT_OK(checkpoints.init());
        edgeist::CheckpointInfo committed;
        EXPECT_OK(checkpoints.commit(edgeist::ConstByteSpan(trained.data(), trained.size()), &committed));
        EXPECT_EQ(committed.sequence, 1U);
    }
    file.unmap(); // the program ends ...
    file.map(); // ... and starts again
    LinuxFlashDriver flash;
    EXPECT_OK(flash.init(file.start(), kBytes));
    edgeist::CheckpointManager checkpoints(flash, edgeist::ConstByteSpan(factory.data(), factory.size()), 0x1234U);
    EXPECT_OK(checkpoints.init());
    std::vector<std::byte> loaded(factory.size());
    edgeist::CheckpointInfo info;
    EXPECT_OK(checkpoints.load_latest(edgeist::ByteSpan(loaded.data(), loaded.size()), &info));
    EXPECT_EQ(info.sequence, 1U);
    EXPECT_TRUE(info.source != edgeist::CheckpointSource::Factory);
    EXPECT_TRUE(loaded == trained);
}

} // namespace

int main()
{
    RUN_TEST(test_geometry_and_nor_semantics);
    RUN_TEST(test_errors);
    RUN_TEST(test_checkpoint_survives_a_restart);
    return testsupport::finish("Edgeist Linux flash driver");
}
