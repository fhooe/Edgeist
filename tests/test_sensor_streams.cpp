// Where the samples of the sensor application come from (boards/common/app/sensor_streams.hpp):
// the datagram a sensor node sends for every sample, the queue between such a node and the clock
// of the board that processes its samples, and the build settings that name channels and sources.

#include "sensor_streams.hpp"
#include "test_support.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace {

using namespace edgeist::app;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;
using testsupport::fail;

auto as_span(const std::vector<float>& values) -> ConstSpan<float>
{
    return ConstSpan<float>(values.data(), values.size());
}

void test_a_sample_survives_the_datagram()
{
    const std::vector<float> values { 0.25F, -9.81F, 1.0e-6F, 12345.5F, -0.0F, 3.0F };
    const std::vector<float> scales { 1.0F, 9.81F, 0.5F, 1000.0F, 2.0F, 250.0F };
    std::array<std::byte, kSampleMaxBytes> datagram {};
    const auto bytes = encode_sample(ByteSpan(datagram.data(), datagram.size()), "c6", 0x01020304U, 0x0A0B0C0DU, kSampleFlagReadError, as_span(values), as_span(scales));
    EXPECT_EQ(bytes, sample_datagram_bytes(6));
    EXPECT_EQ(bytes, std::size_t { 24 + 2 * 6 * 4 });

    // The header as doc and scripts read it: little-endian, the name filled up with zero bytes.
    EXPECT_EQ(static_cast<char>(datagram[0]), 'E');
    EXPECT_EQ(static_cast<char>(datagram[1]), 'G');
    EXPECT_EQ(static_cast<char>(datagram[2]), 'S');
    EXPECT_EQ(static_cast<char>(datagram[3]), 'M');
    EXPECT_EQ(static_cast<int>(datagram[4]), 1);
    EXPECT_EQ(static_cast<int>(datagram[5]), 6);
    EXPECT_EQ(static_cast<int>(datagram[8]), 0x04);
    EXPECT_EQ(static_cast<int>(datagram[11]), 0x01);
    EXPECT_EQ(static_cast<char>(datagram[16]), 'c');
    EXPECT_EQ(static_cast<int>(datagram[18]), 0);

    SampleHeader header;
    std::array<float, kSourceMaxChannels> read_values {};
    std::array<float, kSourceMaxChannels> read_scales {};
    EXPECT_TRUE(decode_sample(ConstByteSpan(datagram.data(), bytes), header, Span<float>(read_values.data(), read_values.size()),
        Span<float>(read_scales.data(), read_scales.size())));
    EXPECT_EQ(static_cast<int>(header.channels), 6);
    EXPECT_EQ(header.flags, kSampleFlagReadError);
    EXPECT_EQ(header.sequence, 0x01020304U);
    EXPECT_EQ(header.time_ms, 0x0A0B0C0DU);
    EXPECT_TRUE(std::string_view(header.name.data()) == "c6");
    for (std::size_t c = 0; c < values.size(); ++c) {
        EXPECT_EQ(read_values[c], values[c]); // bit for bit
        EXPECT_EQ(read_scales[c], scales[c]);
    }
}

void test_what_is_not_a_sample_is_refused()
{
    const std::vector<float> values { 1.0F, 2.0F };
    const std::vector<float> scales { 1.0F, 1.0F };
    std::array<std::byte, kSampleMaxBytes> datagram {};
    SampleHeader header;
    std::array<float, kSourceMaxChannels> read_values {};
    std::array<float, kSourceMaxChannels> read_scales {};
    const Span<float> out_values(read_values.data(), read_values.size());
    const Span<float> out_scales(read_scales.data(), read_scales.size());

    // A name of more than 8 bytes is cut, not refused.
    const auto bytes = encode_sample(ByteSpan(datagram.data(), datagram.size()), "a-long-name", 1, 2, 0, as_span(values), as_span(scales));
    EXPECT_EQ(bytes, sample_datagram_bytes(2));
    EXPECT_TRUE(decode_sample(ConstByteSpan(datagram.data(), bytes), header, out_values, out_scales));
    EXPECT_TRUE(std::string_view(header.name.data()) == "a-long-n");

    // Too short, too long, another magic, another version, a channel count that does not fit the length.
    EXPECT_TRUE(!decode_sample(ConstByteSpan(datagram.data(), bytes - 1U), header, out_values, out_scales));
    EXPECT_TRUE(!decode_sample(ConstByteSpan(datagram.data(), bytes + 4U), header, out_values, out_scales));
    EXPECT_TRUE(!decode_sample(ConstByteSpan(datagram.data(), 8), header, out_values, out_scales));
    auto changed = datagram;
    changed[0] = std::byte { 'X' };
    EXPECT_TRUE(!decode_sample(ConstByteSpan(changed.data(), bytes), header, out_values, out_scales));
    changed = datagram;
    changed[4] = std::byte { 2 };
    EXPECT_TRUE(!decode_sample(ConstByteSpan(changed.data(), bytes), header, out_values, out_scales));
    changed = datagram;
    changed[5] = std::byte { 3 };
    EXPECT_TRUE(!decode_sample(ConstByteSpan(changed.data(), bytes), header, out_values, out_scales));
    changed[5] = std::byte { 0 };
    EXPECT_TRUE(!decode_sample(ConstByteSpan(changed.data(), bytes), header, out_values, out_scales));
    // A command line that strays onto the port.
    const std::string_view text = "info";
    EXPECT_TRUE(!decode_sample(ConstByteSpan(reinterpret_cast<const std::byte*>(text.data()), text.size()), header, out_values, out_scales));

    // What cannot be sent: no channel, more than 16, scales of another length, a buffer too small.
    const std::vector<float> many(17, 1.0F);
    EXPECT_EQ(encode_sample(ByteSpan(datagram.data(), datagram.size()), "x", 0, 0, 0, ConstSpan<float>(), ConstSpan<float>()), std::size_t { 0 });
    EXPECT_EQ(encode_sample(ByteSpan(datagram.data(), datagram.size()), "x", 0, 0, 0, as_span(many), as_span(many)), std::size_t { 0 });
    EXPECT_EQ(encode_sample(ByteSpan(datagram.data(), datagram.size()), "x", 0, 0, 0, as_span(values), as_span(many)), std::size_t { 0 });
    EXPECT_EQ(encode_sample(ByteSpan(datagram.data(), 16), "x", 0, 0, 0, as_span(values), as_span(scales)), std::size_t { 0 });
}

// One channel whose value is the number of the sample.
auto push(SampleFifo& fifo, std::uint32_t sequence, std::uint32_t now_ms = 0) -> void
{
    const float value = static_cast<float>(sequence);
    fifo.push(sequence, ConstSpan<float>(&value, 1), now_ms);
}

auto pop(SampleFifo& fifo, bool* fresh = nullptr) -> float
{
    float value = -1.0F;
    const bool waited = fifo.pop(Span<float>(&value, 1));
    if (fresh != nullptr) {
        *fresh = waited;
    }
    return value;
}

void test_the_queue_gives_the_samples_in_their_order()
{
    SampleFifo fifo;
    fifo.reset(1);
    bool fresh = true;
    EXPECT_EQ(pop(fifo, &fresh), 0.0F); // before the first sample: zeros, and nothing counted
    EXPECT_TRUE(!fresh);
    EXPECT_EQ(fifo.repeated(), 0U);

    push(fifo, 10);
    push(fifo, 11);
    EXPECT_EQ(fifo.waiting(), std::size_t { 2 });
    EXPECT_EQ(pop(fifo, &fresh), 10.0F);
    EXPECT_TRUE(fresh);
    EXPECT_EQ(pop(fifo, &fresh), 11.0F);
    EXPECT_TRUE(fresh);
    // A tick without a new sample: the newest one again.
    EXPECT_EQ(pop(fifo, &fresh), 11.0F);
    EXPECT_TRUE(!fresh);
    EXPECT_EQ(fifo.repeated(), 1U);
    push(fifo, 12);
    EXPECT_EQ(pop(fifo, &fresh), 12.0F);
    EXPECT_TRUE(fresh);
    EXPECT_EQ(fifo.received(), 3U);
    EXPECT_EQ(fifo.lost(), 0U);
    EXPECT_EQ(fifo.skipped(), 0U);
}

void test_the_queue_counts_what_the_network_did()
{
    SampleFifo fifo;
    fifo.reset(1);
    push(fifo, 100);
    push(fifo, 101);
    push(fifo, 104); // 102 and 103 did not arrive
    EXPECT_EQ(fifo.lost(), 2U);
    push(fifo, 103); // overtaken by 104 on the way: left out
    push(fifo, 104); // twice
    EXPECT_EQ(fifo.late(), 2U);
    EXPECT_EQ(fifo.received(), 3U);
    EXPECT_EQ(pop(fifo), 100.0F);
    EXPECT_EQ(pop(fifo), 101.0F);
    EXPECT_EQ(pop(fifo), 104.0F);

    // The source was reset: its sequence starts again and is taken as it comes.
    push(fifo, 0);
    push(fifo, 1);
    EXPECT_EQ(fifo.lost(), 2U);
    EXPECT_EQ(fifo.late(), 2U);
    EXPECT_EQ(pop(fifo), 0.0F);
    EXPECT_EQ(pop(fifo), 1.0F);

    // A sequence that wraps is one more, not a loss.
    SampleFifo wrap;
    wrap.reset(1);
    push(wrap, 0xFFFFFFFFU);
    push(wrap, 0U);
    EXPECT_EQ(wrap.lost(), 0U);
    EXPECT_EQ(wrap.received(), 2U);

    // A source with another number of channels than this queue was set up for.
    const std::array<float, 2> two { 1.0F, 2.0F };
    fifo.push(2, ConstSpan<float>(two.data(), two.size()), 0);
    EXPECT_EQ(fifo.mismatched(), 1U);
    EXPECT_EQ(fifo.received(), 5U);
}

void test_the_queue_does_not_lag_behind()
{
    SampleFifo fifo;
    fifo.reset(1);
    // A burst after a pause: more arrive than the queue holds.
    for (std::uint32_t sequence = 0; sequence < 12; ++sequence) {
        push(fifo, sequence);
    }
    EXPECT_EQ(fifo.waiting(), SampleFifo::kDepth);
    EXPECT_EQ(fifo.skipped(), 4U); // 0 to 3 went when 8 to 11 came
    // The node takes the sample that leaves kKeep waiting: it is at most kKeep samples behind.
    EXPECT_EQ(pop(fifo), 8.0F);
    EXPECT_EQ(fifo.waiting(), SampleFifo::kKeep);
    EXPECT_EQ(fifo.skipped(), 8U);
    EXPECT_EQ(pop(fifo), 9.0F);
    EXPECT_EQ(pop(fifo), 10.0F);
    EXPECT_EQ(pop(fifo), 11.0F);
    EXPECT_EQ(fifo.waiting(), std::size_t { 0 });

    // A source whose clock runs 5 % ahead of the node's: nothing is repeated, a sample is left out
    // now and then, and the node stays within kKeep + 1 samples of the newest one.
    SampleFifo fast;
    fast.reset(1);
    std::uint32_t sent = 0;
    for (std::uint32_t tick = 0; tick < 2000; ++tick) {
        while (sent * 100U < (tick + 1U) * 105U) {
            push(fast, sent++);
        }
        const float value = pop(fast);
        EXPECT_TRUE(static_cast<float>(sent - 1U) - value <= static_cast<float>(SampleFifo::kKeep + 1U));
    }
    EXPECT_TRUE(fast.skipped() >= 90U && fast.skipped() <= 110U); // the 100 samples the node has no tick for
    EXPECT_TRUE(fast.repeated() <= 1U);

    // A source that runs 5 % behind: every sample is used, about every 20th tick repeats one.
    SampleFifo slow;
    slow.reset(1);
    sent = 0;
    for (std::uint32_t tick = 0; tick < 2000; ++tick) {
        while (sent * 100U < (tick + 1U) * 95U) {
            push(slow, sent++);
        }
        (void)pop(slow);
    }
    EXPECT_EQ(slow.skipped(), 0U);
    EXPECT_TRUE(slow.repeated() >= 90U && slow.repeated() <= 110U);
}

void test_a_source_is_alive_while_its_samples_come()
{
    SampleFifo fifo;
    fifo.reset(1);
    EXPECT_TRUE(!fifo.alive(0, 1000));
    push(fifo, 0, 5000);
    EXPECT_TRUE(fifo.alive(5000, 1000));
    EXPECT_TRUE(fifo.alive(6000, 1000));
    EXPECT_TRUE(!fifo.alive(6001, 1000));
    push(fifo, 1, 0xFFFFFFF0U); // the clock wraps after 49 days
    EXPECT_TRUE(fifo.alive(0x00000010U, 1000));
    fifo.reset(2);
    EXPECT_TRUE(!fifo.alive(0x00000010U, 1000));
    EXPECT_EQ(fifo.received(), 0U);
    EXPECT_EQ(fifo.channels(), std::size_t { 2 });
}

const std::array<std::string_view, 8> kChannels { "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z", "light", "proximity" };

auto pick(std::string_view list, std::string_view& unknown) -> std::vector<int>
{
    std::array<std::uint8_t, kSourceMaxChannels> picked {};
    const auto count = pick_channels(list, kChannels.size(), [](std::size_t i) { return kChannels[i]; }, Span<std::uint8_t>(picked.data(), picked.size()), unknown);
    return std::vector<int>(picked.begin(), picked.begin() + static_cast<std::ptrdiff_t>(count));
}

void test_the_channels_a_build_names()
{
    std::string_view unknown;
    EXPECT_TRUE(pick("", unknown) == (std::vector<int> { 0, 1, 2, 3, 4, 5, 6, 7 }));
    EXPECT_TRUE(unknown.empty());
    // In the order of the board, whatever the order of the list; blanks do not count.
    EXPECT_TRUE(pick("gyro_z, accel_x ,light", unknown) == (std::vector<int> { 0, 5, 6 }));
    EXPECT_TRUE(pick("accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z", unknown) == (std::vector<int> { 0, 1, 2, 3, 4, 5 }));
    EXPECT_TRUE(unknown.empty());
    // A name the board does not have, and a name twice.
    EXPECT_TRUE(pick("accel_x,pressure", unknown).empty());
    EXPECT_TRUE(unknown == "pressure");
    EXPECT_TRUE(pick("light,light", unknown).empty());
    EXPECT_TRUE(unknown == "light");
    EXPECT_TRUE(pick(" , ,", unknown) == (std::vector<int> { 0, 1, 2, 3, 4, 5, 6, 7 })); // nothing named
}

void test_the_sources_a_build_names()
{
    std::array<SourceSpec, kMaxSources> specs {};
    const Span<SourceSpec> out(specs.data(), specs.size());
    std::size_t count = 99;

    EXPECT_TRUE(parse_sources("", out, count)); // the sensors of the board itself
    EXPECT_EQ(count, std::size_t { 1 });
    EXPECT_TRUE(specs[0].local);

    EXPECT_TRUE(parse_sources("local, psoc:6", out, count));
    EXPECT_EQ(count, std::size_t { 2 });
    EXPECT_TRUE(specs[0].local);
    EXPECT_TRUE(!specs[1].local);
    EXPECT_TRUE(std::string_view(specs[1].name.data()) == "psoc");
    EXPECT_EQ(specs[1].channels, std::size_t { 6 });

    EXPECT_TRUE(parse_sources("c6:8,psoc:16", out, count));
    EXPECT_EQ(count, std::size_t { 2 });
    EXPECT_TRUE(std::string_view(specs[0].name.data()) == "c6");
    EXPECT_EQ(specs[0].channels, std::size_t { 8 });
    EXPECT_EQ(specs[1].channels, std::size_t { 16 });

    EXPECT_TRUE(parse_sources("a:1,b:1,c:1,d:1", out, count));
    EXPECT_EQ(count, kMaxSources);

    for (const std::string_view bad : { "psoc", "psoc:", ":6", "psoc:0", "psoc:17", "psoc:six", "psoc:123", "a-name-too-long:4", "local,local",
             "c6:8,c6:8", "a:1,b:1,c:1,d:1,e:1" }) {
        if (parse_sources(bad, out, count)) {
            fail("parse_sources refuses", __FILE__, __LINE__, std::string(bad));
        }
    }
}

} // namespace

auto main() -> int
{
    RUN_TEST(test_a_sample_survives_the_datagram);
    RUN_TEST(test_what_is_not_a_sample_is_refused);
    RUN_TEST(test_the_queue_gives_the_samples_in_their_order);
    RUN_TEST(test_the_queue_counts_what_the_network_did);
    RUN_TEST(test_the_queue_does_not_lag_behind);
    RUN_TEST(test_a_source_is_alive_while_its_samples_come);
    RUN_TEST(test_the_channels_a_build_names);
    RUN_TEST(test_the_sources_a_build_names);
    return testsupport::finish("sensor streams");
}
