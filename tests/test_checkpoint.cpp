// F2: A/B checkpointing of the trainable image on a simulated flash device.
#include "test_support.hpp"

#include <set>

namespace {

using namespace testsupport;
using edgeist::ByteSpan;
using edgeist::CheckpointInfo;
using edgeist::CheckpointManager;
using edgeist::CheckpointSource;
using edgeist::ConstByteSpan;
using edgeist::ErrorCode;
using edgeist::SimulatedFlashDriver;

constexpr std::uint32_t kFingerprint = 0x1234ABCDU;

auto make_image(std::size_t bytes, std::uint8_t salt) -> std::vector<std::byte>
{
    std::vector<std::byte> image(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        image[i] = static_cast<std::byte>((i * 31U + salt * 17U + 3U) & 0xFFU);
    }
    return image;
}

auto span_of(const std::vector<std::byte>& v) -> ConstByteSpan { return ConstByteSpan(v.data(), v.size()); }
auto span_of(std::vector<std::byte>& v) -> ByteSpan { return ByteSpan(v.data(), v.size()); }
auto const_span(ByteSpan s) -> ConstByteSpan { return ConstByteSpan(s.data(), s.size()); }

// Forwards to a simulated device but hides the memory mapping, like SPI NOR flash would.
class UnmappedFlash final : public edgeist::FlashDriver {
public:
    explicit UnmappedFlash(SimulatedFlashDriver& inner)
        : inner_(inner)
    {
    }
    [[nodiscard]] auto geometry() const noexcept -> edgeist::FlashGeometry override { return inner_.geometry(); }
    [[nodiscard]] auto erase(std::size_t first, std::size_t count) noexcept -> edgeist::Status override { return inner_.erase(first, count); }
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> edgeist::Status override { return inner_.program(offset, data); }
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> edgeist::Status override { return inner_.read(offset, destination); }

private:
    SimulatedFlashDriver& inner_;
};

void test_crc32_known_vectors()
{
    const char* text = "123456789";
    const ConstByteSpan bytes(reinterpret_cast<const std::byte*>(text), 9);
    EXPECT_EQ(edgeist::crc32(bytes), 0xCBF43926U);
    EXPECT_EQ(edgeist::crc32(ConstByteSpan()), 0U);
    const auto first = edgeist::crc32(bytes.subspan(0, 4));
    EXPECT_EQ(edgeist::crc32(bytes.subspan(4, 5), first), 0xCBF43926U);
    EXPECT_EQ(edgeist::model_fingerprint(bytes), 0xCBF43926U);
}

void test_simulated_flash_enforces_nor_rules()
{
    SimulatedFlashDriver flash(1024, 256, 16);
    const auto geometry = flash.geometry();
    EXPECT_EQ(geometry.size_bytes, 1024U);
    EXPECT_EQ(geometry.sector_bytes, 256U);
    EXPECT_EQ(geometry.program_bytes, 16U);
    EXPECT_TRUE(geometry.erased_value == std::byte { 0xFF });

    const auto data = make_image(32, 1);
    EXPECT_CODE(flash.program(8, span_of(data)), ErrorCode::InvalidArgument); // misaligned offset
    EXPECT_CODE(flash.program(16, ConstByteSpan(data.data(), 20)), ErrorCode::InvalidArgument); // misaligned length
    EXPECT_CODE(flash.program(1008, span_of(data)), ErrorCode::OutOfBounds);
    EXPECT_OK(flash.program(16, span_of(data)));
    EXPECT_CODE(flash.program(16, span_of(data)), ErrorCode::StorageError); // program once per erase
    EXPECT_CODE(flash.program(32, ConstByteSpan(data.data(), 16)), ErrorCode::StorageError);

    std::vector<std::byte> read_back(32);
    EXPECT_OK(flash.read(16, span_of(read_back)));
    EXPECT_TRUE(read_back == data);
    EXPECT_CODE(flash.read(1000, span_of(read_back)), ErrorCode::OutOfBounds);
    EXPECT_CODE(flash.erase(3, 2), ErrorCode::OutOfBounds);

    EXPECT_OK(flash.erase(0, 1));
    EXPECT_EQ(flash.erase_count(0), 1U);
    EXPECT_EQ(flash.erase_count(1), 0U);
    EXPECT_OK(flash.read(16, span_of(read_back)));
    EXPECT_TRUE(std::all_of(read_back.begin(), read_back.end(), [](std::byte b) { return b == std::byte { 0xFF }; }));
    EXPECT_OK(flash.program(16, span_of(data)));

    // Power loss in the middle of a program unit: the call fails and the device stays off until the reboot.
    flash.arm_power_loss(5);
    EXPECT_CODE(flash.program(64, span_of(data)), ErrorCode::StorageError);
    EXPECT_TRUE(!flash.powered());
    EXPECT_CODE(flash.read(0, span_of(read_back)), ErrorCode::StorageError);
    EXPECT_CODE(flash.erase(0, 1), ErrorCode::StorageError);
    flash.power_cycle();
    EXPECT_TRUE(flash.powered());
    EXPECT_OK(flash.read(64, span_of(read_back)));
    EXPECT_TRUE(std::equal(data.begin(), data.begin() + 5, read_back.begin())); // the first five bytes made it
    EXPECT_CODE(flash.program(64, ConstByteSpan(data.data(), 16)), ErrorCode::StorageError); // torn unit needs an erase

    SimulatedFlashDriver bad(1000, 256, 16);
    EXPECT_CODE(bad.erase(0, 1), ErrorCode::InvalidArgument);
}

void test_geometry_is_validated()
{
    const auto factory = make_image(100, 0);
    {
        SimulatedFlashDriver flash(96, 96, 48); // program granularity is not a power of two
        CheckpointManager manager(flash, span_of(factory), kFingerprint);
        EXPECT_CODE(manager.init(), ErrorCode::InvalidArgument);
    }
    {
        SimulatedFlashDriver flash(256, 256, 16); // only one sector: no room for two slots
        CheckpointManager manager(flash, span_of(factory), kFingerprint);
        EXPECT_CODE(manager.init(), ErrorCode::InvalidArgument);
    }
    {
        SimulatedFlashDriver flash(256, 128, 16); // slot of 128 bytes cannot hold header + marker + 100 bytes
        CheckpointManager manager(flash, span_of(factory), kFingerprint);
        EXPECT_CODE(manager.init(), ErrorCode::BufferTooSmall);
    }
    {
        SimulatedFlashDriver flash(1024, 256, 16);
        // A null pointer with a size is no image; an empty image is (test_empty_trainable_image_keeps_generations).
        CheckpointManager manager(flash, ConstByteSpan(nullptr, 4U), kFingerprint);
        EXPECT_CODE(manager.init(), ErrorCode::InvalidArgument);
        CheckpointManager uninitialized(flash, span_of(factory), kFingerprint);
        std::vector<std::byte> destination(factory.size());
        EXPECT_CODE(uninitialized.load_latest(span_of(destination)), ErrorCode::NotInitialized);
        EXPECT_CODE(uninitialized.commit(span_of(factory)), ErrorCode::NotInitialized);
    }
}

// A node of a cluster whose partition image trains nothing has an empty trainable image
// (doc/file_format.md, section 3.3). It still keeps checkpoint generations, with payloads of 0
// bytes, so that it takes part in the two-phase commit of its cluster.
void test_empty_trainable_image_keeps_generations()
{
    SimulatedFlashDriver flash(1024, 256, 16);
    {
        CheckpointManager manager(flash, ConstByteSpan(), kFingerprint);
        EXPECT_OK(manager.init());
        EXPECT_EQ(manager.latest().sequence, 0U);
        EXPECT_OK(manager.load_latest(ByteSpan()));
        EXPECT_OK(manager.restore_factory(ByteSpan()));
        EXPECT_OK(manager.prepare(ConstByteSpan(), 1U));
        EXPECT_EQ(manager.prepared_sequence(), 1U);
        EXPECT_OK(manager.finalize());
        EXPECT_EQ(manager.latest().sequence, 1U);
        EXPECT_EQ(manager.latest().payload_bytes, 0U);
        EXPECT_OK(manager.commit(ConstByteSpan()));
        EXPECT_EQ(manager.latest().sequence, 2U);
        EXPECT_OK(manager.prepare(ConstByteSpan(), 3U)); // prepared, not finalized: a reboot finds it
        std::vector<std::byte> one(1);
        EXPECT_CODE(manager.load_latest(span_of(one)), ErrorCode::InvalidArgument);
    }
    // After a reboot: the committed generation and the prepared one.
    CheckpointManager rebooted(flash, ConstByteSpan(), kFingerprint);
    EXPECT_OK(rebooted.init());
    EXPECT_EQ(rebooted.latest().sequence, 2U);
    EXPECT_EQ(rebooted.prepared_sequence(), 3U);
    EXPECT_OK(rebooted.finalize());
    EXPECT_EQ(rebooted.latest().sequence, 3U);
    ConstByteSpan mapped(reinterpret_cast<const std::byte*>(&rebooted), 1U);
    EXPECT_OK(rebooted.map_latest(mapped));
    EXPECT_EQ(mapped.size(), 0U);
    // Another model (fingerprint) does not see these generations.
    CheckpointManager other(flash, ConstByteSpan(), kFingerprint + 1U);
    EXPECT_OK(other.init());
    EXPECT_EQ(other.latest().sequence, 0U);
}

void test_commit_and_reload_round_trip()
{
    const auto factory = make_image(250, 0);
    const auto image1 = make_image(250, 1);
    const auto image2 = make_image(250, 2);
    const auto image3 = make_image(250, 3);
    SimulatedFlashDriver flash(2048, 256, 16);
    std::vector<std::byte> loaded(factory.size());
    CheckpointInfo info;
    {
        CheckpointManager manager(flash, span_of(factory), kFingerprint);
        EXPECT_OK(manager.init());
        EXPECT_EQ(manager.slot_bytes(), 1024U);
        EXPECT_EQ(manager.payload_capacity(), 1024U - 80U);

        EXPECT_OK(manager.load_latest(span_of(loaded), &info));
        EXPECT_TRUE(loaded == factory);
        EXPECT_TRUE(info.source == CheckpointSource::Factory);
        EXPECT_EQ(info.sequence, 0U);

        EXPECT_OK(manager.commit(span_of(image1), &info));
        EXPECT_TRUE(info.source == CheckpointSource::SlotA);
        EXPECT_EQ(info.sequence, 1U);
        EXPECT_OK(manager.load_latest(span_of(loaded), &info));
        EXPECT_TRUE(loaded == image1);

        EXPECT_OK(manager.commit(span_of(image2), &info));
        EXPECT_TRUE(info.source == CheckpointSource::SlotB);
        EXPECT_EQ(info.sequence, 2U);
        EXPECT_OK(manager.commit(span_of(image3), &info));
        EXPECT_TRUE(info.source == CheckpointSource::SlotA);
        EXPECT_EQ(info.sequence, 3U);

        std::vector<std::byte> wrong_size(factory.size() + 1U);
        EXPECT_CODE(manager.load_latest(span_of(wrong_size)), ErrorCode::InvalidArgument);
        EXPECT_CODE(manager.commit(ConstByteSpan(image1.data(), 10)), ErrorCode::InvalidArgument);
    }
    // Wear: the slots alternate, and only the sectors holding the image are erased.
    EXPECT_EQ(flash.erase_count(0), 2U);
    EXPECT_EQ(flash.erase_count(1), 2U);
    EXPECT_EQ(flash.erase_count(2), 0U);
    EXPECT_EQ(flash.erase_count(4), 1U);
    EXPECT_EQ(flash.erase_count(5), 1U);

    // "Reboot": a fresh manager finds the newest checkpoint again.
    CheckpointManager rebooted(flash, span_of(factory), kFingerprint);
    EXPECT_OK(rebooted.init());
    EXPECT_OK(rebooted.load_latest(span_of(loaded), &info));
    EXPECT_TRUE(loaded == image3);
    EXPECT_EQ(info.sequence, 3U);
    EXPECT_EQ(rebooted.next_sequence(), 4U);

    // The factory image is still available and can become the newest checkpoint again.
    EXPECT_OK(rebooted.restore_factory(span_of(loaded)));
    EXPECT_TRUE(loaded == factory);
    EXPECT_OK(rebooted.load_latest(span_of(loaded), &info));
    EXPECT_TRUE(loaded == image3);
    EXPECT_OK(rebooted.erase_checkpoints());
    EXPECT_OK(rebooted.load_latest(span_of(loaded), &info));
    EXPECT_TRUE(loaded == factory);
    EXPECT_TRUE(info.source == CheckpointSource::Factory);
    EXPECT_OK(rebooted.commit(span_of(image1), &info));
    EXPECT_EQ(info.sequence, 1U);
}

void test_corrupted_checkpoint_falls_back()
{
    const auto factory = make_image(250, 0);
    const auto image1 = make_image(250, 1);
    const auto image2 = make_image(250, 2);
    std::vector<std::byte> loaded(factory.size());
    CheckpointInfo info;

    SimulatedFlashDriver flash(2048, 256, 16);
    CheckpointManager writer(flash, span_of(factory), kFingerprint);
    EXPECT_OK(writer.init());
    EXPECT_OK(writer.commit(span_of(image1)));
    EXPECT_OK(writer.commit(span_of(image2)));
    const std::size_t slot_b = 1024;
    const std::size_t payload_offset = 80;

    {
        // Bit rot in the newest payload, found at boot: previous checkpoint is used.
        SimulatedFlashDriver copy(2048, 256, 16);
        EXPECT_OK(copy.load_image(const_span(flash.image())));
        copy.image()[slot_b + payload_offset + 17U] ^= std::byte { 0x04 };
        CheckpointManager manager(copy, span_of(factory), kFingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.load_latest(span_of(loaded), &info));
        EXPECT_TRUE(loaded == image1);
        EXPECT_EQ(info.sequence, 1U);
        EXPECT_TRUE(info.source == CheckpointSource::SlotA);
    }
    {
        // Same corruption after init(): load_latest re-checks the CRC and falls back too.
        SimulatedFlashDriver copy(2048, 256, 16);
        EXPECT_OK(copy.load_image(const_span(flash.image())));
        CheckpointManager manager(copy, span_of(factory), kFingerprint);
        EXPECT_OK(manager.init());
        EXPECT_EQ(manager.latest().sequence, 2U);
        copy.image()[slot_b + payload_offset] ^= std::byte { 0x80 };
        EXPECT_OK(manager.load_latest(span_of(loaded), &info));
        EXPECT_TRUE(loaded == image1);
        EXPECT_EQ(manager.latest().sequence, 1U);
        edgeist::ConstByteSpan mapped;
        EXPECT_OK(manager.map_latest(mapped, &info));
        EXPECT_TRUE(std::equal(mapped.begin(), mapped.end(), image1.begin()));
    }
    {
        // Corrupted header CRC and corrupted stored payload CRC both invalidate a slot.
        SimulatedFlashDriver copy(2048, 256, 16);
        EXPECT_OK(copy.load_image(const_span(flash.image())));
        copy.image()[slot_b + 9U] ^= std::byte { 0x01 }; // sequence field
        copy.image()[16U] ^= std::byte { 0x01 }; // slot A: stored payload CRC
        CheckpointManager manager(copy, span_of(factory), kFingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.load_latest(span_of(loaded), &info));
        EXPECT_TRUE(loaded == factory);
        EXPECT_TRUE(info.source == CheckpointSource::Factory);
        // The device is still usable afterwards.
        EXPECT_OK(manager.commit(span_of(image2), &info));
        EXPECT_OK(manager.load_latest(span_of(loaded)));
        EXPECT_TRUE(loaded == image2);
    }
    {
        // A damaged commit marker counts as "never committed".
        SimulatedFlashDriver copy(2048, 256, 16);
        EXPECT_OK(copy.load_image(const_span(flash.image())));
        copy.image()[slot_b + 64U + 2U] ^= std::byte { 0x10 };
        CheckpointManager manager(copy, span_of(factory), kFingerprint);
        EXPECT_OK(manager.init());
        EXPECT_EQ(manager.latest().sequence, 1U);
        EXPECT_EQ(manager.prepared_sequence(), 0U);
    }
}

void test_fingerprint_mismatch_is_rejected()
{
    const auto factory_a = make_image(250, 0);
    const auto factory_b = make_image(250, 9);
    const auto trained_a = make_image(250, 1);
    std::vector<std::byte> loaded(factory_a.size());
    CheckpointInfo info;
    SimulatedFlashDriver flash(2048, 256, 16);
    {
        CheckpointManager manager(flash, span_of(factory_a), kFingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.commit(span_of(trained_a)));
    }
    {
        // Firmware update with a different model: the old weights must not be applied to it.
        CheckpointManager manager(flash, span_of(factory_b), kFingerprint + 1U);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.load_latest(span_of(loaded), &info));
        EXPECT_TRUE(loaded == factory_b);
        EXPECT_TRUE(info.source == CheckpointSource::Factory);
        EXPECT_EQ(manager.next_sequence(), 1U);
    }
    {
        // Same fingerprint but a trainable image of another size is rejected as well.
        const auto shorter = make_image(200, 0);
        std::vector<std::byte> short_loaded(shorter.size());
        CheckpointManager manager(flash, span_of(shorter), kFingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.load_latest(span_of(short_loaded), &info));
        EXPECT_TRUE(short_loaded == shorter);
        EXPECT_TRUE(info.source == CheckpointSource::Factory);
    }
    {
        // The original model still finds its checkpoint.
        CheckpointManager manager(flash, span_of(factory_a), kFingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.load_latest(span_of(loaded), &info));
        EXPECT_TRUE(loaded == trained_a);
    }
}

struct SweepResult {
    std::size_t kept_previous { 0 };
    std::size_t got_new { 0 };
    std::size_t prepared_seen { 0 };
    std::size_t points { 0 };
};

// Cuts power after every possible number of erased/programmed bytes of one commit.
auto power_loss_sweep(std::size_t device_bytes, std::size_t sector_bytes, std::size_t program_bytes, std::size_t image_bytes,
    std::size_t committed_before) -> SweepResult
{
    SweepResult result;
    const auto factory = make_image(image_bytes, 0);
    const auto incoming = make_image(image_bytes, 200);
    SimulatedFlashDriver baseline(device_bytes, sector_bytes, program_bytes);
    std::vector<std::byte> previous = factory;
    std::uint32_t previous_sequence = 0;
    {
        CheckpointManager manager(baseline, span_of(factory), kFingerprint);
        EXPECT_OK(manager.init());
        for (std::size_t i = 0; i < committed_before; ++i) {
            previous = make_image(image_bytes, static_cast<std::uint8_t>(10U + i));
            EXPECT_OK(manager.commit(const_span(span_of(previous))));
            previous_sequence = manager.latest().sequence;
        }
    }

    // Size of an undisturbed commit in erased + programmed bytes.
    std::size_t commit_bytes = 0;
    {
        SimulatedFlashDriver flash(device_bytes, sector_bytes, program_bytes);
        EXPECT_OK(flash.load_image(const_span(baseline.image())));
        CheckpointManager manager(flash, span_of(factory), kFingerprint);
        EXPECT_OK(manager.init());
        flash.reset_counters();
        EXPECT_OK(manager.commit(span_of(incoming)));
        commit_bytes = flash.bytes_touched();
    }
    EXPECT_TRUE(commit_bytes > image_bytes);

    std::vector<std::byte> loaded(image_bytes);
    for (std::size_t cut = 0; cut <= commit_bytes; ++cut) {
        SimulatedFlashDriver flash(device_bytes, sector_bytes, program_bytes);
        EXPECT_OK(flash.load_image(const_span(baseline.image())));
        {
            CheckpointManager manager(flash, span_of(factory), kFingerprint);
            EXPECT_OK(manager.init());
            flash.arm_power_loss(cut);
            const auto status = manager.commit(span_of(incoming));
            if (cut < commit_bytes) {
                if (status.ok()) {
                    fail("commit reports failure after power loss", __FILE__, __LINE__, "cut=" + std::to_string(cut));
                }
            } else {
                EXPECT_OK(status);
            }
        }
        flash.power_cycle();

        CheckpointManager rebooted(flash, span_of(factory), kFingerprint);
        EXPECT_OK(rebooted.init());
        CheckpointInfo info;
        EXPECT_OK(rebooted.load_latest(span_of(loaded), &info));
        ++result.points;
        if (loaded == incoming && info.sequence == previous_sequence + 1U) {
            ++result.got_new;
        } else if (loaded == previous && info.sequence == previous_sequence) {
            ++result.kept_previous;
        } else {
            fail("load_latest returns the previous or the new checkpoint", __FILE__, __LINE__,
                "cut=" + std::to_string(cut) + " sequence=" + std::to_string(info.sequence));
        }
        if (rebooted.prepared_sequence() != 0U) {
            ++result.prepared_seen;
            EXPECT_EQ(rebooted.prepared_sequence(), previous_sequence + 1U);
        }

        // Whatever happened, the device must accept the next commit.
        const auto next = make_image(image_bytes, 77);
        EXPECT_OK(rebooted.commit(span_of(next), &info));
        EXPECT_OK(rebooted.load_latest(span_of(loaded)));
        if (loaded != next) {
            fail("commit after recovery is readable", __FILE__, __LINE__, "cut=" + std::to_string(cut));
        }
    }
    return result;
}

void test_power_loss_at_every_byte_of_a_commit()
{
    struct Geometry {
        std::size_t device, sector, program, image, before;
    };
    const Geometry cases[] = {
        { 2048, 256, 16, 250, 2 }, // STM32H5-like quad-word programming, image not a multiple of 16
        { 2048, 256, 16, 250, 0 }, // nothing committed yet: fallback is the factory image
        { 2048, 256, 16, 250, 1 }, // one slot used
        { 1024, 128, 1, 300, 3 }, // byte-programmable device, several sectors per image
        { 4096, 512, 32, 96, 2 }, // STM32H7-like 256-bit flash words
    };
    for (const auto& c : cases) {
        const auto result = power_loss_sweep(c.device, c.sector, c.program, c.image, c.before);
        EXPECT_TRUE(result.points > c.image);
        EXPECT_EQ(result.kept_previous + result.got_new, result.points);
        EXPECT_TRUE(result.kept_previous > 0U);
        EXPECT_TRUE(result.got_new >= 1U);
        // A verified payload without a marker shows up as "prepared" for at least one cut point.
        EXPECT_TRUE(result.prepared_seen >= 1U);
        std::cout << "    sweep sector=" << c.sector << " program=" << c.program << " image=" << c.image << " committed_before=" << c.before
                  << ": " << result.points << " cut points, " << result.kept_previous << " kept previous, " << result.got_new << " new\n";
    }
}

// Flash with ECC per program word (STM32H5): a word whose programming was cut off cannot
// be read at all until its sector is erased. Reads that touch such a word fail.
class EccFlash final : public edgeist::FlashDriver {
public:
    explicit EccFlash(edgeist::SimulatedFlashDriver& inner)
        : inner_(inner)
    {
    }
    void damage(std::size_t offset, std::size_t bytes)
    {
        bad_first_ = offset;
        bad_last_ = offset + bytes;
    }
    [[nodiscard]] auto damaged() const -> bool { return bad_last_ > bad_first_; }

    [[nodiscard]] auto geometry() const noexcept -> edgeist::FlashGeometry override { return inner_.geometry(); }
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> edgeist::Status override
    {
        const auto sector = inner_.geometry().sector_bytes;
        if (first_sector * sector <= bad_first_ && bad_last_ <= (first_sector + sector_count) * sector) {
            bad_first_ = bad_last_ = 0; // erasing repairs the word
        }
        return inner_.erase(first_sector, sector_count);
    }
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> edgeist::Status override { return inner_.program(offset, data); }
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> edgeist::Status override
    {
        if (offset < bad_last_ && bad_first_ < offset + destination.size()) {
            return edgeist::make_status(ErrorCode::StorageError, "ECC error");
        }
        return inner_.read(offset, destination);
    }

private:
    edgeist::SimulatedFlashDriver& inner_;
    std::size_t bad_first_ { 0 };
    std::size_t bad_last_ { 0 };
};

void test_unreadable_flash_words_do_not_block_recovery()
{
    const auto factory = make_image(600, 1);
    const auto first = make_image(600, 2);
    const auto second = make_image(600, 3);
    const auto fingerprint = 0x1234ABCDU;
    edgeist::SimulatedFlashDriver raw(8U * 256U, 256U, 16U);
    EccFlash flash(raw);
    std::vector<std::byte> loaded(factory.size());
    edgeist::CheckpointInfo info;
    {
        edgeist::CheckpointManager manager(flash, ConstByteSpan(factory.data(), factory.size()), fingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.commit(ConstByteSpan(first.data(), first.size()))); // slot A, generation 1
        EXPECT_OK(manager.commit(ConstByteSpan(second.data(), second.size()))); // slot B, generation 2
    }
    const auto slot_bytes = raw.geometry().size_bytes / 2U;

    // The header of the newest slot (B) is unreadable: boot must still work and use slot A.
    flash.damage(slot_bytes + 16U, 16U);
    {
        edgeist::CheckpointManager manager(flash, ConstByteSpan(factory.data(), factory.size()), fingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.load_latest(ByteSpan(loaded.data(), loaded.size()), &info));
        EXPECT_EQ(info.sequence, 1U);
        EXPECT_TRUE(loaded == first);
        // The next commit goes to the damaged slot; erasing it makes it usable again.
        EXPECT_OK(manager.commit(ConstByteSpan(second.data(), second.size()), &info));
        EXPECT_EQ(info.sequence, 2U);
        EXPECT_TRUE(!flash.damaged());
    }

    // The commit marker of the newest slot is unreadable: same outcome.
    {
        edgeist::CheckpointManager manager(flash, ConstByteSpan(factory.data(), factory.size()), fingerprint);
        EXPECT_OK(manager.init());
        EXPECT_EQ(manager.latest().sequence, 2U);
    }
    flash.damage(slot_bytes + edgeist::kCheckpointHeaderBytes, 16U);
    {
        edgeist::CheckpointManager manager(flash, ConstByteSpan(factory.data(), factory.size()), fingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.load_latest(ByteSpan(loaded.data(), loaded.size()), &info));
        EXPECT_EQ(info.sequence, 1U);
        EXPECT_TRUE(loaded == first);
    }

    // Both slots unreadable: the factory image is used, and committing still works.
    flash.damage(0U, slot_bytes + edgeist::kCheckpointHeaderBytes + 16U);
    {
        edgeist::CheckpointManager manager(flash, ConstByteSpan(factory.data(), factory.size()), fingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.load_latest(ByteSpan(loaded.data(), loaded.size()), &info));
        EXPECT_TRUE(info.source == edgeist::CheckpointSource::Factory);
        EXPECT_TRUE(loaded == factory);
    }

    // An unreadable word in the payload of the newest slot.
    {
        edgeist::SimulatedFlashDriver raw2(8U * 256U, 256U, 16U);
        EccFlash flash2(raw2);
        edgeist::CheckpointManager writer(flash2, ConstByteSpan(factory.data(), factory.size()), fingerprint);
        EXPECT_OK(writer.init());
        EXPECT_OK(writer.commit(ConstByteSpan(first.data(), first.size())));
        EXPECT_OK(writer.commit(ConstByteSpan(second.data(), second.size())));
        flash2.damage(slot_bytes + 2U * 256U, 16U);
        edgeist::CheckpointManager manager(flash2, ConstByteSpan(factory.data(), factory.size()), fingerprint);
        EXPECT_OK(manager.init());
        EXPECT_OK(manager.load_latest(ByteSpan(loaded.data(), loaded.size()), &info));
        EXPECT_EQ(info.sequence, 1U);
        EXPECT_TRUE(loaded == first);
    }
}

void test_two_phase_prepare_finalize()
{
    const auto factory = make_image(250, 0);
    const auto image1 = make_image(250, 1);
    const auto image2 = make_image(250, 2);
    std::vector<std::byte> loaded(factory.size());
    SimulatedFlashDriver flash(2048, 256, 16);
    CheckpointManager manager(flash, span_of(factory), kFingerprint);
    EXPECT_OK(manager.init());
    EXPECT_OK(manager.commit(span_of(image1)));

    EXPECT_CODE(manager.finalize(), ErrorCode::InvalidArgument);
    EXPECT_CODE(manager.prepare(span_of(image2), 1U), ErrorCode::InvalidArgument); // not newer than the latest
    EXPECT_CODE(manager.prepare(span_of(image2), 0U), ErrorCode::InvalidArgument);
    EXPECT_OK(manager.prepare(span_of(image2), 7U));
    EXPECT_EQ(manager.prepared_sequence(), 7U);
    EXPECT_EQ(manager.latest().sequence, 1U);
    EXPECT_OK(manager.load_latest(span_of(loaded)));
    EXPECT_TRUE(loaded == image1); // prepared data is invisible until finalize()

    // Reboot between the two phases: the prepared slot is found again and can be rolled forward.
    CheckpointManager rebooted(flash, span_of(factory), kFingerprint);
    EXPECT_OK(rebooted.init());
    EXPECT_EQ(rebooted.prepared_sequence(), 7U);
    EXPECT_EQ(rebooted.latest().sequence, 1U);
    EXPECT_OK(rebooted.finalize());
    EXPECT_EQ(rebooted.latest().sequence, 7U);
    EXPECT_EQ(rebooted.prepared_sequence(), 0U);
    EXPECT_OK(rebooted.load_latest(span_of(loaded)));
    EXPECT_TRUE(loaded == image2);

    // Abort path: a discarded prepare leaves the committed checkpoint alone.
    EXPECT_OK(rebooted.prepare(span_of(image1), 8U));
    rebooted.discard_prepared();
    EXPECT_EQ(rebooted.prepared_sequence(), 0U);
    EXPECT_CODE(rebooted.finalize(), ErrorCode::InvalidArgument);
    EXPECT_OK(rebooted.load_latest(span_of(loaded)));
    EXPECT_TRUE(loaded == image2);
    EXPECT_OK(rebooted.commit(span_of(image1)));
    EXPECT_EQ(rebooted.latest().sequence, 9U); // sequence numbers never go backwards
}

void test_map_latest_for_execute_in_place()
{
    const auto factory = make_image(250, 0);
    const auto image1 = make_image(250, 1);
    SimulatedFlashDriver flash(2048, 256, 16);
    CheckpointManager manager(flash, span_of(factory), kFingerprint);
    EXPECT_OK(manager.init());
    ConstByteSpan view;
    CheckpointInfo info;
    EXPECT_OK(manager.map_latest(view, &info));
    EXPECT_TRUE(view.data() == factory.data());
    EXPECT_OK(manager.commit(span_of(image1)));
    EXPECT_OK(manager.map_latest(view, &info));
    EXPECT_EQ(view.size(), image1.size());
    EXPECT_TRUE(std::equal(view.begin(), view.end(), image1.begin()));
    EXPECT_TRUE(view.data() >= flash.image().data() && view.data() < flash.image().data() + flash.image().size());
    EXPECT_EQ(info.sequence, 1U);

    UnmappedFlash unmapped(flash);
    CheckpointManager copy_only(unmapped, span_of(factory), kFingerprint);
    EXPECT_OK(copy_only.init());
    EXPECT_CODE(copy_only.map_latest(view), ErrorCode::DisabledFeature);
    std::vector<std::byte> loaded(factory.size());
    EXPECT_OK(copy_only.load_latest(span_of(loaded)));
    EXPECT_TRUE(loaded == image1);
}

void test_trainable_storage_kind_is_enforced()
{
    auto built = build_model({ linear(3, 4), relu(4), linear(4, 2), softmax(2) });
    const edgeist::ConstByteSpan model(built.model.data(), built.model.size());
    const edgeist::ConstByteSpan trainable(built.trainable.data(), built.trainable.size());
    std::vector<std::byte> scratch(1U << 16U);

    auto try_init = [&](edgeist::StorageBackend& storage, edgeist::StorageKind kind, edgeist::RuntimeMode mode) {
        edgeist::ScratchArena arena { span_of(scratch) };
        edgeist::TrainingConfig config;
        config.mode = mode;
        config.trainable_storage = kind;
        edgeist::ModelRuntime runtime;
        return runtime.init(edgeist::ModelView { model, trainable }, storage, arena, config);
    };

    edgeist::FlashStorage read_only { trainable };
    edgeist::SramStorage writable { span_of(built.trainable) };
    EXPECT_OK(try_init(read_only, edgeist::StorageKind::Flash, edgeist::RuntimeMode::InferenceOnly));
    EXPECT_OK(try_init(read_only, edgeist::StorageKind::Sram, edgeist::RuntimeMode::InferenceOnly)); // unchanged default behaviour
    EXPECT_OK(try_init(writable, edgeist::StorageKind::Sram, edgeist::RuntimeMode::InferenceOnly));
    EXPECT_CODE(try_init(read_only, static_cast<edgeist::StorageKind>(9), edgeist::RuntimeMode::InferenceOnly), ErrorCode::InvalidArgument);
#if EDGEIST_ENABLE_TRAINING
    EXPECT_CODE(try_init(writable, edgeist::StorageKind::Flash, edgeist::RuntimeMode::FullTraining), ErrorCode::InvalidArgument);
    EXPECT_CODE(try_init(read_only, edgeist::StorageKind::Sram, edgeist::RuntimeMode::FullTraining), ErrorCode::StorageError);
    EXPECT_CODE(try_init(read_only, edgeist::StorageKind::External, edgeist::RuntimeMode::LastLayerTraining), ErrorCode::StorageError);
    EXPECT_OK(try_init(writable, edgeist::StorageKind::Sram, edgeist::RuntimeMode::FullTraining));
    EXPECT_OK(try_init(writable, edgeist::StorageKind::External, edgeist::RuntimeMode::FullTraining));
#endif

    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(model, trainable, &info));
    edgeist::TrainingConfig config;
    edgeist::MemoryReport sram_report;
    edgeist::MemoryReport flash_report;
    edgeist::MemoryReport external_report;
    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, sram_report));
    config.trainable_storage = edgeist::StorageKind::Flash;
    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, flash_report));
    config.trainable_storage = edgeist::StorageKind::External;
    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, external_report));
    EXPECT_EQ(sram_report.trainable_sram_bytes, built.trainable.size());
    EXPECT_EQ(flash_report.trainable_sram_bytes, 0U);
    EXPECT_EQ(external_report.trainable_sram_bytes, 0U);
    EXPECT_EQ(sram_report.total_peak_sram_bytes, flash_report.total_peak_sram_bytes); // existing field keeps its meaning
    EXPECT_TRUE(sram_report.to_json().find("\"trainable_sram_bytes\"") != std::string::npos);
}

#if EDGEIST_ENABLE_TRAINING
auto infer(ConstByteSpan model, edgeist::StorageBackend& storage, ConstByteSpan trainable, edgeist::StorageKind kind,
    const std::vector<float>& input) -> std::vector<float>
{
    std::vector<std::byte> scratch(1U << 16U);
    edgeist::ScratchArena arena { span_of(scratch) };
    edgeist::TrainingConfig config;
    config.trainable_storage = kind;
    edgeist::ModelRuntime runtime;
    EXPECT_OK(runtime.init(edgeist::ModelView { model, trainable }, storage, arena, config));
    std::vector<float> output(2, 0.0F);
    EXPECT_OK(runtime.inference(edgeist::ConstSpan<float>(input.data(), input.size()), edgeist::Span<float>(output.data(), output.size())));
    return output;
}

// Train in SRAM, commit, "reboot", run from the checkpoint (copied and in place), then restore the factory weights.
void test_retrained_weights_survive_reboot_and_factory_restore()
{
    const auto built = build_model({ linear(3, 4), relu(4), linear(4, 2), softmax(2) });
    const auto factory = built.trainable; // lives in read-only flash on a device
    const ConstByteSpan model(built.model.data(), built.model.size());
    const auto fingerprint = edgeist::model_fingerprint(model);
    SimulatedFlashDriver flash(8 * 256, 256, 16);
    const auto probe = exact_inputs(3, 5);

    edgeist::FlashStorage factory_storage { span_of(factory) };
    const auto factory_output = infer(model, factory_storage, span_of(factory), edgeist::StorageKind::Flash, probe);

    std::vector<float> trained_output;
    {
        CheckpointManager checkpoints(flash, span_of(factory), fingerprint);
        EXPECT_OK(checkpoints.init());
        std::vector<std::byte> sram(factory.size());
        EXPECT_OK(checkpoints.load_latest(span_of(sram)));
        EXPECT_TRUE(sram == factory);

        std::vector<std::byte> scratch(1U << 16U);
        edgeist::ScratchArena arena { span_of(scratch) };
        edgeist::SramStorage storage { span_of(sram) };
        edgeist::TrainingConfig config;
        config.mode = edgeist::RuntimeMode::FullTraining;
        config.learning_rate = 0.1F;
        edgeist::ModelRuntime runtime;
        EXPECT_OK(runtime.init(edgeist::ModelView { model, span_of(factory) }, storage, arena, config));
        for (std::size_t step = 0; step < 6; ++step) {
            const auto input = exact_inputs(3, step);
            const auto target = exact_targets(2, step, TargetMode::OneHot);
            EXPECT_OK(runtime.begin_micro_batch());
            EXPECT_OK(runtime.train_sample(edgeist::ConstSpan<float>(input.data(), input.size()), edgeist::ConstSpan<float>(target.data(), target.size())));
            EXPECT_OK(runtime.apply_updates(1));
        }
        trained_output.assign(2, 0.0F);
        EXPECT_OK(runtime.inference(edgeist::ConstSpan<float>(probe.data(), probe.size()), edgeist::Span<float>(trained_output.data(), 2)));
        EXPECT_TRUE(sram != factory);
        EXPECT_OK(checkpoints.commit(const_span(span_of(sram))));
    }
    EXPECT_TRUE(std::fabs(trained_output[0] - factory_output[0]) > 1.0e-4F);

    CheckpointManager checkpoints(flash, span_of(factory), fingerprint);
    EXPECT_OK(checkpoints.init());
    std::vector<std::byte> sram(factory.size());
    EXPECT_OK(checkpoints.load_latest(span_of(sram)));
    edgeist::SramStorage sram_storage { span_of(sram) };
    expect_vectors_close(infer(model, sram_storage, span_of(factory), edgeist::StorageKind::Sram, probe), trained_output, 0.0, "output from SRAM copy of the checkpoint");

    ConstByteSpan in_place;
    EXPECT_OK(checkpoints.map_latest(in_place));
    edgeist::FlashStorage xip_storage { in_place };
    expect_vectors_close(infer(model, xip_storage, span_of(factory), edgeist::StorageKind::Flash, probe), trained_output, 0.0, "output executed in place from the checkpoint slot");

    EXPECT_OK(checkpoints.restore_factory(span_of(sram)));
    expect_vectors_close(infer(model, sram_storage, span_of(factory), edgeist::StorageKind::Sram, probe), factory_output, 0.0, "output after factory restore");
}
#endif

} // namespace

int main()
{
    RUN_TEST(test_crc32_known_vectors);
    RUN_TEST(test_simulated_flash_enforces_nor_rules);
    RUN_TEST(test_geometry_is_validated);
    RUN_TEST(test_empty_trainable_image_keeps_generations);
    RUN_TEST(test_commit_and_reload_round_trip);
    RUN_TEST(test_corrupted_checkpoint_falls_back);
    RUN_TEST(test_fingerprint_mismatch_is_rejected);
    RUN_TEST(test_power_loss_at_every_byte_of_a_commit);
    RUN_TEST(test_unreadable_flash_words_do_not_block_recovery);
    RUN_TEST(test_two_phase_prepare_finalize);
    RUN_TEST(test_map_latest_for_execute_in_place);
    RUN_TEST(test_trainable_storage_kind_is_enforced);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_retrained_weights_survive_reboot_and_factory_restore);
#endif
    return testsupport::finish("Edgeist checkpoint");
}
