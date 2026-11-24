// Tests of the device module of examples/train_compare without the Python side: number
// formatting and the log checksum, the readers of dataset.bin and recipe.bin (files are
// packed here by hand, from the documented byte layout), complete runs of a small MLP, an
// LSTM and a GRU classifier, and the error paths of run_case(). The complete workflow, with
// files written by export_case.py, is tested by tests/run_flow.py.

#include "test_support.hpp"

#include "train_compare/case_files.hpp"
#include "train_compare/runner.hpp"
#include "train_compare/text.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace {

using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ErrorCode;
using edgeist::Span;
namespace tc = edgeist::train_compare;

// --- helpers ---------------------------------------------------------------------------------

class CollectingSink final : public tc::LineSink {
public:
    auto write_line(const char* text, std::size_t length) noexcept -> void override { lines.emplace_back(text, length); }

    [[nodiscard]] auto find(const std::string& start) const -> std::string
    {
        for (const auto& line : lines) {
            if (line.rfind(start, 0) == 0) {
                return line;
            }
        }
        return {};
    }

    std::vector<std::string> lines;
};

template <typename T>
void put(std::vector<std::byte>& out, T value)
{
    const auto* bytes = reinterpret_cast<const std::byte*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T)); // the tests run on little-endian hosts, like every Edgeist test
}

void put_crc(std::vector<std::byte>& file, std::size_t header_bytes)
{
    const auto crc = edgeist::crc32(ConstByteSpan(file.data() + header_bytes, file.size() - header_bytes), edgeist::crc32(ConstByteSpan(file.data(), header_bytes - 4U)));
    std::memcpy(file.data() + header_bytes - 4U, &crc, sizeof(crc));
}

auto span_of(const std::vector<std::byte>& bytes) -> ConstByteSpan
{
    return ConstByteSpan(bytes.data(), bytes.size());
}

struct DatasetSpec {
    std::uint8_t encoding { 1 }; // float32
    std::uint16_t classes { 3 };
    std::uint32_t dims[3] { 4, 1, 1 };
    std::uint32_t train { 6 };
    std::uint32_t eval { 3 };
    float scale { 1.0F };
};

// dataset.bin as train_compare/dataset.py documents it. Sample s holds the values s + 0.25 * i
// (float32) or s * 16 + i (u8); its label is s % classes.
auto make_dataset(const DatasetSpec& spec) -> std::vector<std::byte>
{
    const std::uint32_t elements = spec.dims[0] * spec.dims[1] * spec.dims[2];
    const std::uint32_t record = elements * (spec.encoding == 0U ? 1U : 4U) + 1U;
    std::vector<std::byte> file;
    file.insert(file.end(), { std::byte { 'T' }, std::byte { 'C' }, std::byte { 'D' }, std::byte { 'S' } });
    put<std::uint16_t>(file, 1);
    put<std::uint16_t>(file, 48);
    put<std::uint8_t>(file, spec.encoding);
    put<std::uint8_t>(file, 0);
    put<std::uint16_t>(file, spec.classes);
    put<std::uint32_t>(file, spec.dims[0]);
    put<std::uint32_t>(file, spec.dims[1]);
    put<std::uint32_t>(file, spec.dims[2]);
    put<std::uint32_t>(file, elements);
    put<std::uint32_t>(file, spec.train);
    put<std::uint32_t>(file, spec.eval);
    put<float>(file, spec.scale);
    put<std::uint32_t>(file, record);
    put<std::uint32_t>(file, 0); // checksum, filled in below
    for (std::uint32_t sample = 0; sample < spec.train + spec.eval; ++sample) {
        for (std::uint32_t i = 0; i < elements; ++i) {
            if (spec.encoding == 0U) {
                put<std::uint8_t>(file, static_cast<std::uint8_t>(sample * 16U + i));
            } else {
                put<float>(file, static_cast<float>(sample) + 0.25F * static_cast<float>(i));
            }
        }
        put<std::uint8_t>(file, static_cast<std::uint8_t>(sample % spec.classes));
    }
    put_crc(file, 48);
    return file;
}

struct RecipeSpec {
    std::uint8_t mode { 1 }; // full
    std::uint8_t loss { 1 }; // softmax_cross_entropy
    std::uint8_t optimizer { 0 }; // sgd
    std::uint8_t inference_type { 2 }; // fp32
    std::uint8_t training_type { 2 };
    std::uint8_t state_mode { 0 };
    std::uint32_t micro_batch_size { 2 };
    std::uint32_t steps { 3 };
    std::uint32_t bptt_window { 0 };
    float learning_rate { 0.125F };
    float gradient_clip_norm { 0.0F };
    std::uint32_t train_count { 6 };
};

// recipe.bin as train_compare/recipe.py documents it; the order is 0, 1, 2, ... modulo train_count.
auto make_recipe(const RecipeSpec& spec) -> std::vector<std::byte>
{
    std::vector<std::byte> file;
    file.insert(file.end(), { std::byte { 'T' }, std::byte { 'C' }, std::byte { 'R' }, std::byte { 'C' } });
    put<std::uint16_t>(file, 1);
    put<std::uint16_t>(file, 64);
    put<std::uint8_t>(file, spec.mode);
    put<std::uint8_t>(file, spec.loss);
    put<std::uint8_t>(file, spec.optimizer);
    put<std::uint8_t>(file, spec.inference_type);
    put<std::uint8_t>(file, spec.training_type);
    put<std::uint8_t>(file, spec.state_mode);
    put<std::uint16_t>(file, 0);
    put<std::uint32_t>(file, spec.micro_batch_size);
    put<std::uint32_t>(file, spec.steps);
    put<std::uint32_t>(file, spec.bptt_window);
    put<float>(file, spec.learning_rate);
    put<float>(file, 0.9F); // momentum
    put<float>(file, 0.9F); // beta1
    put<float>(file, 0.999F); // beta2
    put<float>(file, 1.0e-8F); // epsilon
    put<float>(file, spec.gradient_clip_norm);
    put<std::uint32_t>(file, spec.micro_batch_size * spec.steps);
    put<std::uint32_t>(file, spec.train_count);
    put<std::uint32_t>(file, 0); // checksum
    for (std::uint32_t i = 0; i < spec.micro_batch_size * spec.steps; ++i) {
        put<std::uint32_t>(file, i % spec.train_count);
    }
    put_crc(file, 64);
    return file;
}

// A case around a small MLP: Linear(4, 5), ReLU, Linear(5, 3); logits, as the workflow's models.
struct SmallCase {
    testsupport::BuiltModel model { testsupport::build_model({ testsupport::linear(4, 5), testsupport::relu(5), testsupport::linear(5, 3) }) };
    std::vector<std::byte> dataset { make_dataset({}) };
    std::vector<std::byte> recipe { make_recipe({}) };

    [[nodiscard]] auto files() const -> tc::CaseFiles
    {
        return { testsupport::model_span(model), testsupport::trainable_span(model), span_of(dataset), span_of(recipe) };
    }
};

struct Buffers {
    std::vector<std::byte> arena;
    std::vector<std::byte> weights;
    std::vector<char> line;

    Buffers(std::size_t arena_bytes, std::size_t weight_bytes, std::size_t line_chars = tc::kMinLineChars)
        : arena(arena_bytes)
        , weights(weight_bytes)
        , line(line_chars)
    {
    }

    [[nodiscard]] auto workspace() -> tc::Workspace
    {
        return { ByteSpan(arena.data(), arena.size()), ByteSpan(weights.data(), weights.size()), Span<char>(line.data(), line.size()) };
    }
};

// --- text ----------------------------------------------------------------------------------------

auto formatted(float value) -> std::string
{
    char buffer[16];
    const auto length = tc::format_float(value, Span<char>(buffer, sizeof(buffer)));
    return std::string(buffer, length);
}

void test_format_float()
{
    EXPECT_TRUE(formatted(0.0F) == "0.000000e+00");
    EXPECT_TRUE(formatted(-0.0F) == "-0.000000e+00");
    EXPECT_TRUE(formatted(1.0F) == "1.000000e+00");
    EXPECT_TRUE(formatted(-1.5F) == "-1.500000e+00");
    EXPECT_TRUE(formatted(0.5F) == "5.000000e-01");
    EXPECT_TRUE(formatted(1024.0F) == "1.024000e+03");
    EXPECT_TRUE(formatted(9.9999999F) == "1.000000e+01"); // rounds up into the next decade
    EXPECT_TRUE(formatted(std::numeric_limits<float>::infinity()) == "inf");
    EXPECT_TRUE(formatted(-std::numeric_limits<float>::infinity()) == "-inf");
    EXPECT_TRUE(formatted(std::numeric_limits<float>::quiet_NaN()) == "nan");
    char small[13];
    EXPECT_EQ(tc::format_float(1.0F, Span<char>(small, sizeof(small))), 0U);

    // The text of printf("%.6e") for bit patterns from the whole range, among them the
    // largest and smallest magnitudes and values that lie exactly between two results.
    std::uint32_t state = 12345U;
    const std::size_t count = 200000;
    const float special[] { 3.4028235e38F, 1.17549435e-38F, 1.4e-45F, -1.1754942e-38F, 1234567.5F, 1234566.5F, 0.15625F, 9999999.5F, 16777216.0F, 8388608.0F };
    for (std::size_t i = 0; i < count + std::size(special); ++i) {
        float value = 0.0F;
        if (i < count) {
            state = state * 1664525U + 1013904223U;
            std::memcpy(&value, &state, sizeof(value));
        } else {
            value = special[i - count];
        }
        if (!std::isfinite(value)) {
            continue;
        }
        char expected[32];
        std::snprintf(expected, sizeof(expected), "%.6e", static_cast<double>(value));
        const auto text = formatted(value);
        if (text != expected) {
            testsupport::fail("format_float equals printf", __FILE__, __LINE__, text + " vs " + expected);
        }
    }
}

void test_line_writer()
{
    CollectingSink sink;
    char buffer[tc::kMinLineChars];
    tc::LineWriter writer(Span<char>(buffer, sizeof(buffer)), sink);
    const float values[] { 1.0F, -2.0F };
    const std::byte bytes[] { std::byte { 0x00 }, std::byte { 0xAB }, std::byte { 0xFF } };
    writer.begin("demo").text("name", "x").number("count", 18446744073709551615ULL).hex32("crc", 0x0012ABCDU).real("loss", 0.5F).end();
    writer.begin("list").float_list("bits", edgeist::ConstSpan<float>(values, 2U)).hex_bytes("hex", ConstByteSpan(bytes, 3U)).dimensions("dims", 3, 32, 32).end();
    EXPECT_EQ(sink.lines.size(), 2U);
    EXPECT_TRUE(sink.lines[0] == "@tc demo name=x count=18446744073709551615 crc=0012abcd loss=5.000000e-01 loss_bits=3f000000");
    EXPECT_TRUE(sink.lines[1] == "@tc list bits=3f800000,c0000000 hex=00abff dims=3x32x32");
    // The checksum covers every line followed by one '\n'.
    const std::string text = sink.lines[0] + "\n" + sink.lines[1] + "\n";
    EXPECT_EQ(writer.crc(), edgeist::crc32(ConstByteSpan(reinterpret_cast<const std::byte*>(text.data()), text.size())));
    EXPECT_EQ(writer.lines(), 2U);
    EXPECT_TRUE(!writer.overflowed());

    // Values that can be negative, down to the smallest one.
    writer.begin("signed").integer("zero_point", -128).integer("none", 0).integer("max", 9223372036854775807LL).integer("min", std::numeric_limits<std::int64_t>::min()).end();
    EXPECT_TRUE(sink.lines.back() == "@tc signed zero_point=-128 none=0 max=9223372036854775807 min=-9223372036854775808");

    char tiny[8];
    tc::LineWriter cut(Span<char>(tiny, sizeof(tiny)), sink);
    cut.begin("toolong").number("value", 1).end();
    EXPECT_TRUE(cut.overflowed());
    EXPECT_TRUE(sink.lines.back() == "@tc tool");
}

// --- files ---------------------------------------------------------------------------------------

void test_dataset_view()
{
    const auto file = make_dataset({});
    tc::DatasetView view;
    EXPECT_OK(view.parse(span_of(file)));
    EXPECT_EQ(view.classes(), 3U);
    EXPECT_EQ(view.elements(), 4U);
    EXPECT_EQ(view.count(tc::Split::Train), 6U);
    EXPECT_EQ(view.count(tc::Split::Eval), 3U);
    EXPECT_TRUE(view.encoding() == tc::SampleEncoding::Float32);
    float input[4] {};
    std::uint32_t label = 99;
    EXPECT_OK(view.load(tc::Split::Train, 5, Span<float>(input, 4U), label));
    EXPECT_EQ(label, 2U);
    EXPECT_TRUE(input[0] == 5.0F && input[3] == 5.75F);
    EXPECT_OK(view.load(tc::Split::Eval, 1, Span<float>(input, 4U), label)); // record 7
    EXPECT_EQ(label, 1U);
    EXPECT_TRUE(input[0] == 7.0F && input[1] == 7.25F);
    EXPECT_CODE(view.load(tc::Split::Eval, 3, Span<float>(input, 4U), label), ErrorCode::OutOfBounds);
    EXPECT_CODE(view.load(tc::Split::Train, 0, Span<float>(input, 3U), label), ErrorCode::BufferTooSmall);

    // u8 samples: float32(byte) * scale, one multiplication.
    DatasetSpec pixels;
    pixels.encoding = 0;
    pixels.dims[0] = 2;
    pixels.dims[1] = 2;
    pixels.dims[2] = 3;
    pixels.scale = 1.0F / 255.0F;
    const auto image_file = make_dataset(pixels);
    tc::DatasetView images;
    EXPECT_OK(images.parse(span_of(image_file)));
    EXPECT_EQ(images.elements(), 12U);
    float image[12] {};
    EXPECT_OK(images.load(tc::Split::Train, 2, Span<float>(image, 12U), label));
    for (std::uint32_t i = 0; i < 12U; ++i) {
        EXPECT_TRUE(image[i] == static_cast<float>(2U * 16U + i) * pixels.scale);
    }

    // The stored bytes of an 8-bit sample, where they are in the file: what inference_u8 takes.
    edgeist::ConstSpan<std::uint8_t> stored;
    EXPECT_OK(images.pixels(tc::Split::Eval, 1, stored, label)); // record train + 1
    EXPECT_EQ(stored.size(), 12U);
    const auto record = static_cast<std::uint32_t>(pixels.train + 1U);
    EXPECT_EQ(label, record % pixels.classes);
    EXPECT_TRUE(reinterpret_cast<const std::byte*>(stored.data()) == image_file.data() + 48U + record * 13U);
    for (std::uint32_t i = 0; i < 12U; ++i) {
        EXPECT_EQ(stored[i], static_cast<std::uint8_t>(record * 16U + i));
    }
    EXPECT_CODE(images.pixels(tc::Split::Eval, pixels.eval, stored, label), ErrorCode::OutOfBounds);
    EXPECT_CODE(view.pixels(tc::Split::Train, 0, stored, label), ErrorCode::InvalidArgument); // float32 samples

    // What the reader refuses.
    const auto broken = [&](auto&& change, ErrorCode code) {
        auto copy = file;
        change(copy);
        tc::DatasetView rejected;
        EXPECT_CODE(rejected.parse(span_of(copy)), code);
    };
    broken([](auto& f) { f[0] = std::byte { 'X' }; }, ErrorCode::InvalidArgument); // magic
    broken([](auto& f) { f[60] ^= std::byte { 1 }; }, ErrorCode::ChecksumMismatch); // a sample value
    broken([](auto& f) { f.pop_back(); }, ErrorCode::InvalidArgument); // truncated
    broken([](auto& f) { f.resize(40); }, ErrorCode::InvalidArgument); // shorter than the header
    broken(
        [](auto& f) {
            f[48 + 16] = std::byte { 3 }; // label of record 0 = classes
            put_crc(f, 48);
        },
        ErrorCode::InvalidArgument);
    broken(
        [](auto& f) {
            f[12] = std::byte { 5 }; // dims no longer multiply to the element count
            put_crc(f, 48);
        },
        ErrorCode::InvalidArgument);
    broken(
        [](auto& f) {
            const float zero = 0.0F;
            std::memcpy(f.data() + 36, &zero, sizeof(zero)); // scale
            put_crc(f, 48);
        },
        ErrorCode::InvalidArgument);
}

void test_recipe_view()
{
    RecipeSpec spec;
    spec.mode = 2;
    spec.loss = 3;
    spec.optimizer = 2;
    spec.bptt_window = 7;
    spec.gradient_clip_norm = 1.5F;
    const auto file = make_recipe(spec);
    tc::RecipeView view;
    EXPECT_OK(view.parse(span_of(file)));
    EXPECT_TRUE(view.mode == edgeist::RuntimeMode::LastLayerTraining);
    EXPECT_TRUE(view.loss == edgeist::LossKind::SigmoidBinaryCrossEntropy);
    EXPECT_TRUE(view.optimizer == edgeist::OptimizerKind::Adam);
    EXPECT_TRUE(view.inference_data_type == edgeist::NumericDataType::Float32);
    EXPECT_EQ(view.micro_batch_size, 2U);
    EXPECT_EQ(view.steps, 3U);
    EXPECT_EQ(view.bptt_window, 7U);
    EXPECT_TRUE(view.learning_rate == 0.125F && view.momentum == 0.9F && view.beta2 == 0.999F && view.epsilon == 1.0e-8F);
    EXPECT_TRUE(view.gradient_clip_norm == 1.5F);
    EXPECT_EQ(view.order_count(), 6U);
    EXPECT_EQ(view.order(4), 4U);
    EXPECT_TRUE(!view.keep_state_across_calls);
    EXPECT_TRUE(tc::mode_name(view.mode) == "last_layer" && tc::loss_name(view.loss) == "sigmoid_bce" && tc::optimizer_name(view.optimizer) == "adam");

    const auto broken = [&](auto&& change, ErrorCode code) {
        auto copy = file;
        change(copy);
        tc::RecipeView rejected;
        EXPECT_CODE(rejected.parse(span_of(copy)), code);
    };
    broken([](auto& f) { f[3] = std::byte { 'X' }; }, ErrorCode::InvalidArgument);
    broken([](auto& f) { f[64] ^= std::byte { 1 }; }, ErrorCode::ChecksumMismatch); // an order entry
    broken([](auto& f) { f.resize(f.size() - 4U); }, ErrorCode::InvalidArgument);
    const auto with = [&](std::size_t offset, std::uint8_t value) {
        return [offset, value](auto& f) {
            f[offset] = std::byte { value };
            put_crc(f, 64);
        };
    };
    broken(with(8, 0), ErrorCode::InvalidArgument); // mode
    broken(with(9, 0), ErrorCode::InvalidArgument); // loss: cross_entropy on probabilities is not offered
    broken(with(10, 3), ErrorCode::InvalidArgument); // optimizer
    broken(with(11, 3), ErrorCode::InvalidArgument); // data type
    broken(with(13, 2), ErrorCode::InvalidArgument); // state mode
    broken(with(64, 6), ErrorCode::InvalidArgument); // order names sample 6 of 6
    broken(with(20, 4), ErrorCode::InvalidArgument); // steps no longer match the order
}

// --- run_case ------------------------------------------------------------------------------------

void test_run_case()
{
    const SmallCase small;
    tc::Requirements needs;
    EXPECT_OK(tc::case_requirements(small.files(), needs));
    EXPECT_EQ(needs.weights_bytes, small.model.trainable.size());
    EXPECT_EQ(needs.flash_bytes, small.model.model.size() + small.model.trainable.size() + small.dataset.size() + small.recipe.size());
    EXPECT_TRUE(needs.arena_bytes > needs.memory.total_peak_sram_bytes);

    // Plan only: configuration and memory plan, nothing executed, no arena needed.
    {
        CollectingSink sink;
        Buffers buffers(0U, 0U);
        tc::RunOptions options;
        options.plan_only = true;
        EXPECT_OK(tc::run_case(small.files(), buffers.workspace(), sink, options));
        EXPECT_TRUE(!sink.find("@tc memory ").empty());
        EXPECT_TRUE(!sink.find("@tc needs arena=" + std::to_string(needs.arena_bytes) + " ").empty());
        EXPECT_TRUE(sink.find("@tc eval").empty());
        EXPECT_TRUE(sink.lines.back().rfind("@tc end status=ok", 0) == 0);
    }

    // A complete run in exactly the memory the case asks for.
    {
        CollectingSink sink;
        Buffers buffers(needs.arena_bytes, needs.weights_bytes);
        tc::RunSummary summary;
        EXPECT_OK(tc::run_case(small.files(), buffers.workspace(), sink, {}, &summary));
        EXPECT_EQ(summary.eval_count, 3U);
        EXPECT_TRUE(summary.arena_peak_bytes <= needs.arena_bytes);
        EXPECT_TRUE(sink.lines.front() == std::string("@tc begin format=1 training=") + (EDGEIST_ENABLE_TRAINING != 0 ? "enabled" : "compiled_out"));
        EXPECT_TRUE(!sink.find("@tc eval phase=before correct=").empty());
        EXPECT_TRUE(!sink.find("@tc out phase=before index=2 label=2 ").empty());
#if EDGEIST_ENABLE_TRAINING
        EXPECT_TRUE(summary.trained);
        EXPECT_EQ(summary.steps, 3U);
        EXPECT_TRUE(!sink.find("@tc step index=2 loss=").empty());
        EXPECT_TRUE(!sink.find("@tc eval phase=after ").empty());
        // Both Linear layers are trained in mode full; the dump of each one has its checksum.
        EXPECT_TRUE(!sink.find("@tc trained layer=0 kind=Linear weights=20 bias=5").empty());
        EXPECT_TRUE(!sink.find("@tc trained layer=2 kind=Linear weights=15 bias=3").empty());
        EXPECT_TRUE(!sink.find("@tc params layer=2 kind=Linear weights=15 bias=3 bytes=72").empty());
        EXPECT_TRUE(!sink.find("@tc p layer=2 offset=32 hex=").empty()); // rest of the weights block
        EXPECT_TRUE(!sink.find("@tc p layer=2 offset=60 hex=").empty()); // bias block
        const std::string trailer = "@tc params_end layer=2 crc=";
        const auto line = sink.find(trailer);
        edgeist::ModelInfo info;
        EXPECT_OK(edgeist::validate_model(testsupport::model_span(small.model), testsupport::trainable_span(small.model), &info));
        const auto& layer = info.layers[2];
        const auto crc = edgeist::crc32(ConstByteSpan(buffers.weights.data() + layer.offsets.biasTrainableOffset, 12U),
            edgeist::crc32(ConstByteSpan(buffers.weights.data() + layer.offsets.weightsTrainableOffset, 60U)));
        char expected[9];
        std::snprintf(expected, sizeof(expected), "%08x", static_cast<unsigned>(crc));
        EXPECT_TRUE(line == trailer + expected);
        // Training changed the working copy, not the image it started from.
        EXPECT_TRUE(std::memcmp(buffers.weights.data(), small.model.trainable.data(), needs.weights_bytes) != 0);
#else
        EXPECT_TRUE(!summary.trained);
        EXPECT_TRUE(!sink.find("@tc training status=compiled_out").empty());
        EXPECT_TRUE(sink.find("@tc step").empty());
#endif
        // The last line carries the number and the checksum of the lines before it.
        std::uint32_t crc_of_log = 0;
        for (std::size_t i = 0; i + 1U < sink.lines.size(); ++i) {
            const std::string text = sink.lines[i] + "\n";
            crc_of_log = edgeist::crc32(ConstByteSpan(reinterpret_cast<const std::byte*>(text.data()), text.size()), crc_of_log);
        }
        char end_line[80];
        std::snprintf(end_line, sizeof(end_line), "@tc end status=ok lines=%u crc=%08x", static_cast<unsigned>(sink.lines.size() - 1U), static_cast<unsigned>(crc_of_log));
        EXPECT_TRUE(sink.lines.back() == end_line);

        // Without the lists the log keeps the summary lines and the checksums.
        CollectingSink quiet;
        tc::RunOptions options;
        options.log_outputs = false;
        options.log_parameters = false;
        EXPECT_OK(tc::run_case(small.files(), buffers.workspace(), quiet, options));
        EXPECT_TRUE(quiet.find("@tc out").empty() && quiet.find("@tc p ").empty());
        EXPECT_TRUE(quiet.lines.size() < sink.lines.size());
#if EDGEIST_ENABLE_TRAINING
        EXPECT_TRUE(quiet.find(trailer) == line); // the same case gives the same parameters
#endif
    }

    // With a clock the log reports the time spent in the runtime calls of each phase.
    {
        CollectingSink sink;
        Buffers buffers(needs.arena_bytes, needs.weights_bytes);
        std::uint64_t ticks = 0;
        tc::RunOptions options;
        options.clock = [](void* context) noexcept -> std::uint64_t { return (*static_cast<std::uint64_t*>(context) += 250U); };
        options.clock_context = &ticks;
        EXPECT_OK(tc::run_case(small.files(), buffers.workspace(), sink, options));
        // Every measured call is one tick of 250 microseconds long: 3 evaluation samples, and
        // 6 training samples plus 3 updates.
        EXPECT_TRUE(sink.find("@tc time phase=eval_before") == "@tc time phase=eval_before samples=3 micros=750");
#if EDGEIST_ENABLE_TRAINING
        EXPECT_TRUE(sink.find("@tc time phase=train") == "@tc time phase=train samples=6 micros=2250");
        EXPECT_TRUE(sink.find("@tc time phase=eval_after") == "@tc time phase=eval_after samples=3 micros=750");
#endif
    }

    // Errors end the log with an error line and "end status=failed".
    const auto expect_failure = [&](const tc::CaseFiles& files, Buffers buffers, ErrorCode code, const std::string& text) {
        CollectingSink sink;
        EXPECT_CODE(tc::run_case(files, buffers.workspace(), sink), code);
        const auto error = sink.find("@tc error code=" + std::string(edgeist::to_string(code)) + " message=");
        if (error.find(text) == std::string::npos) {
            testsupport::fail("error line names the reason", __FILE__, __LINE__, text + " not in: " + error);
        }
        EXPECT_TRUE(sink.lines.back().rfind("@tc end status=failed", 0) == 0);
    };
    expect_failure(small.files(), Buffers(needs.sample_buffer_bytes / 2U, needs.weights_bytes), ErrorCode::OutOfMemory, "sample buffers");
    // Room for the sample buffers, but not for the runtime (also too little for inference alone).
    expect_failure(small.files(), Buffers(needs.sample_buffer_bytes + 16U, needs.weights_bytes), ErrorCode::OutOfMemory, "arena");
    expect_failure(small.files(), Buffers(needs.arena_bytes, needs.weights_bytes - 1U), ErrorCode::BufferTooSmall, "working copy");
    {
        auto files = small.files();
        DatasetSpec other;
        other.dims[0] = 5; // samples of 5 values for a model with 4 inputs
        const auto dataset = make_dataset(other);
        files.dataset = span_of(dataset);
        expect_failure(files, Buffers(needs.arena_bytes, needs.weights_bytes), ErrorCode::ShapeMismatch, "model input");
        other = {};
        other.classes = 4;
        const auto classes = make_dataset(other);
        files.dataset = span_of(classes);
        expect_failure(files, Buffers(needs.arena_bytes, needs.weights_bytes), ErrorCode::ShapeMismatch, "one output per class");
        other = {};
        other.train = 7;
        const auto longer = make_dataset(other);
        files.dataset = span_of(longer);
        expect_failure(files, Buffers(needs.arena_bytes, needs.weights_bytes), ErrorCode::InvalidArgument, "train split of another size");
    }
    {
        auto files = small.files();
        RecipeSpec spec;
        spec.training_type = 1; // fp16
        const auto half = make_recipe(spec);
        files.recipe = span_of(half);
        expect_failure(files, Buffers(needs.arena_bytes, needs.weights_bytes), ErrorCode::InvalidArgument, "fp32 or in int8");
        spec.inference_type = 1; // fp16 for both is not a type of this workflow either
        const auto both = make_recipe(spec);
        files.recipe = span_of(both);
        expect_failure(files, Buffers(needs.arena_bytes, needs.weights_bytes), ErrorCode::InvalidArgument, "fp32 or in int8");
        // int8 needs 8-bit samples and a model that says what a pixel step is.
        spec.inference_type = 0;
        spec.training_type = 0;
        const auto quantised = make_recipe(spec);
        files.recipe = span_of(quantised);
        expect_failure(files, Buffers(needs.arena_bytes, needs.weights_bytes), ErrorCode::InvalidArgument, "8-bit samples");
        DatasetSpec bytes;
        bytes.encoding = 0;
        bytes.scale = 1.0F / 255.0F;
        const auto pixels = make_dataset(bytes);
        files.dataset = span_of(pixels);
        expect_failure(files, Buffers(needs.arena_bytes, needs.weights_bytes), ErrorCode::InvalidArgument, "input scale");
        spec = {};
        spec.state_mode = 1;
        const auto keep = make_recipe(spec);
        files.recipe = span_of(keep);
        expect_failure(files, Buffers(needs.arena_bytes, needs.weights_bytes), ErrorCode::InvalidArgument, "reset_per_call");
    }
    {
        // A line buffer below the minimum is refused before anything is written.
        CollectingSink sink;
        Buffers buffers(needs.arena_bytes, needs.weights_bytes, tc::kMinLineChars - 1U);
        EXPECT_CODE(tc::run_case(small.files(), buffers.workspace(), sink), ErrorCode::BufferTooSmall);
        EXPECT_TRUE(sink.lines.empty());
    }
}

// LSTM or GRU over 4 steps of 3 features with 5 hidden units, Linear(5, 3) on the last step:
// the shape of the workflow's recurrent models. The data set of SmallCase fits: 12 values
// per sample, 3 classes.
// An int8 case: a quantised model with a frozen first layer, 8-bit samples, the head trained.
void test_int8_case()
{
    using edgeist::DataEncodingId;
    const float pixel = 1.0F / 255.0F;
    testsupport::BuildOptions options;
    options.encoding = DataEncodingId::Int8;
    options.input_scale = pixel;
    options.input_zero_point = -128;
    const auto model = testsupport::build_model(
        {
            testsupport::linear(4, 5).fused(edgeist::ActivationKind::ReLU).scales({ 1.0F / 100.0F }).bias_as(DataEncodingId::Float32).quant(0.01F, -128).as_frozen(),
            testsupport::linear(5, 3).scales({ 1.0F / 127.0F }).bias_as(DataEncodingId::Float32).quant(0.02F, 3),
        },
        options);
    DatasetSpec data;
    data.encoding = 0;
    data.scale = pixel;
    const auto dataset = make_dataset(data);
    RecipeSpec spec;
    spec.mode = 2; // last_layer
    spec.inference_type = 0;
    spec.training_type = 0;
    const auto recipe = make_recipe(spec);
    const tc::CaseFiles files { testsupport::model_span(model), testsupport::trainable_span(model), span_of(dataset), span_of(recipe) };

    tc::Requirements needs;
    EXPECT_OK(tc::case_requirements(files, needs));
    // The trainable image is the head: 15 int8 weights and 3 float32 bias values. The first
    // layer is read from the model image. No float32 copy of a sample is needed.
    EXPECT_EQ(model.trainable.size(), 15U + 3U * sizeof(float));
    EXPECT_EQ(needs.weights_bytes, model.trainable.size());
    EXPECT_EQ(needs.sample_buffer_bytes, 2U * 16U);

    CollectingSink sink;
    Buffers buffers(needs.arena_bytes, needs.weights_bytes);
    tc::RunSummary summary;
    EXPECT_OK(tc::run_case(files, buffers.workspace(), sink, {}, &summary));
    EXPECT_TRUE(!sink.find("@tc recipe mode=last_layer loss=softmax_cross_entropy optimizer=sgd micro_batch_size=2 steps=3 bptt_window=0 "
                           "state_mode=reset_per_call inference_data_type=int8 training_data_type=int8 ")
                     .empty());
    EXPECT_TRUE(sink.find("@tc quantization")
        == "@tc quantization input_scale=3.921569e-03 input_scale_bits=3b808081 input_zero_point=-128 gradient_scale=1.562500e-02 gradient_scale_bits=3c800000");
    EXPECT_TRUE(!sink.find("@tc dataset classes=3 dims=4x1x1 encoding=u8 ").empty());
    EXPECT_TRUE(!sink.find("@tc needs arena=" + std::to_string(needs.arena_bytes) + " sample_buffers=32 weights=27 ").empty());

    // The outputs in the log are those of inference_u8 on the stored bytes.
    {
        std::vector<std::byte> arena(needs.arena_bytes);
        std::vector<std::byte> weights(model.trainable);
        edgeist::ScratchArena scratch { edgeist::ByteSpan(arena.data(), arena.size()) };
        edgeist::SramStorage storage { edgeist::ByteSpan(weights.data(), weights.size()) };
        edgeist::TrainingConfig config;
        config.inference_data_type = edgeist::NumericDataType::Int8;
        edgeist::ModelRuntime runtime;
        EXPECT_OK(runtime.init(edgeist::ModelView { testsupport::model_span(model), ConstByteSpan(weights.data(), weights.size()) }, storage, scratch, config));
        tc::DatasetView view;
        EXPECT_OK(view.parse(span_of(dataset)));
        edgeist::ConstSpan<std::uint8_t> sample;
        std::uint32_t label = 0;
        EXPECT_OK(view.pixels(tc::Split::Eval, 2, sample, label));
        float output[3] {};
        EXPECT_OK(runtime.inference_u8(sample, Span<float>(output, 3U)));
        char bits[64];
        std::snprintf(bits, sizeof(bits), " offset=0 bits=%08x,%08x,%08x", static_cast<unsigned>(tc::float_bits(output[0])),
            static_cast<unsigned>(tc::float_bits(output[1])), static_cast<unsigned>(tc::float_bits(output[2])));
        const auto line = sink.find("@tc out phase=before index=2 label=" + std::to_string(label) + " ");
        if (line.find(bits) == std::string::npos) {
            testsupport::fail("the logged outputs are those of inference_u8", __FILE__, __LINE__, std::string(bits) + " not in: " + line);
        }
    }
#if EDGEIST_ENABLE_TRAINING
    EXPECT_TRUE(summary.trained);
    // Only the head is trained, and its blocks are logged as they are stored: one byte per
    // weight, then the float32 bias.
    EXPECT_TRUE(sink.find("@tc trained") == "@tc trained layer=1 kind=Linear weights=15 bias=3");
    EXPECT_TRUE(sink.find("@tc params ") == "@tc params layer=1 kind=Linear weights=15 bias=3 bytes=27 encoding=int8 bias_encoding=float32");
    // The weights block and the bias block start a line each.
    EXPECT_EQ(sink.find("@tc p layer=1 offset=0 hex=").size(), std::string("@tc p layer=1 offset=0 hex=").size() + 2U * 15U);
    EXPECT_EQ(sink.find("@tc p layer=1 offset=15 hex=").size(), std::string("@tc p layer=1 offset=15 hex=").size() + 2U * 12U);
    char expected[9];
    std::snprintf(expected, sizeof(expected), "%08x", static_cast<unsigned>(edgeist::crc32(ConstByteSpan(buffers.weights.data(), 27U))));
    EXPECT_TRUE(sink.find("@tc params_end layer=1 crc=") == std::string("@tc params_end layer=1 crc=") + expected);
    EXPECT_TRUE(std::memcmp(buffers.weights.data(), model.trainable.data(), 27U) != 0); // the head moved
#else
    EXPECT_TRUE(!summary.trained);
    EXPECT_TRUE(sink.find("@tc params").empty());
#endif
    EXPECT_TRUE(sink.lines.back().rfind("@tc end status=ok", 0) == 0);
}

void test_recurrent_cases()
{
    struct Kind {
        const char* name;
        testsupport::LayerSpec layer;
        std::size_t parameters; // weights + bias of the recurrent layer
        std::size_t state_bytes; // S * H * 4
        std::size_t cache_bytes_per_step; // (S + 4) * H * 4
    };
    const Kind kinds[] {
        { "LSTM", testsupport::lstm(3, 5, 4), 4U * 5U * (3U + 5U + 2U), 2U * 5U * 4U, 6U * 5U * 4U },
        { "GRU", testsupport::gru(3, 5, 4), 3U * 5U * (3U + 5U + 2U), 1U * 5U * 4U, 5U * 5U * 4U },
    };
    DatasetSpec sequences;
    sequences.dims[0] = 4;
    sequences.dims[1] = 1;
    sequences.dims[2] = 3;
    const auto dataset = make_dataset(sequences);
    for (const auto& kind : kinds) {
        const auto model = testsupport::build_model({ kind.layer, testsupport::linear(5, 3) });
        const auto run = [&](const RecipeSpec& spec, CollectingSink& sink) {
            const auto recipe = make_recipe(spec);
            const tc::CaseFiles files { testsupport::model_span(model), testsupport::trainable_span(model), span_of(dataset), span_of(recipe) };
            tc::Requirements needs;
            const auto planned = tc::case_requirements(files, needs);
            Buffers buffers(planned.ok() ? needs.arena_bytes : 4096U, model.trainable.size());
            return tc::run_case(files, buffers.workspace(), sink);
        };
        const std::string recurrent_layer = std::string("@tc trained layer=0 kind=") + kind.name;
        const auto memory_line = [&](std::size_t cached_steps) {
            return "@tc memory_recurrent state=" + std::to_string(kind.state_bytes) + " bptt_cache=" + std::to_string(cached_steps * kind.cache_bytes_per_step);
        };

        // Full training through the whole sequence, with gradient clipping.
        RecipeSpec full;
        full.bptt_window = 4;
        full.gradient_clip_norm = 0.5F;
        CollectingSink trained;
        EXPECT_OK(run(full, trained));
        EXPECT_TRUE(!trained.find("@tc recipe mode=full loss=softmax_cross_entropy optimizer=sgd micro_batch_size=2 steps=3 bptt_window=4 ").empty());
        EXPECT_TRUE(!trained.find("@tc eval phase=before").empty());
#if EDGEIST_ENABLE_TRAINING
        EXPECT_TRUE(trained.find("@tc memory_recurrent") == memory_line(4));
        EXPECT_TRUE(!trained.find(recurrent_layer + " weights=" + std::to_string(kind.parameters * 8U / 10U) + " bias=" + std::to_string(kind.parameters * 2U / 10U)).empty());
        EXPECT_TRUE(!trained.find("@tc trained layer=1 kind=Linear weights=15 bias=3").empty());
        EXPECT_TRUE(!trained.find("@tc step index=2 loss=").empty());
        EXPECT_TRUE(!trained.find(std::string("@tc params layer=0 kind=") + kind.name).empty());
        EXPECT_TRUE(!trained.find("@tc params_end layer=1 crc=").empty());

        // A window of two steps keeps two steps; a window beyond the sequence keeps all four.
        RecipeSpec window = full;
        window.bptt_window = 2;
        CollectingSink truncated;
        EXPECT_OK(run(window, truncated));
        EXPECT_TRUE(truncated.find("@tc memory_recurrent") == memory_line(2));
        EXPECT_TRUE(truncated.find("@tc params_end layer=0") != trained.find("@tc params_end layer=0")); // another gradient
        window.bptt_window = 100;
        CollectingSink longer;
        EXPECT_OK(run(window, longer));
        EXPECT_TRUE(longer.find("@tc memory_recurrent") == memory_line(4));
        EXPECT_TRUE(longer.find("@tc params_end layer=0") == trained.find("@tc params_end layer=0")); // the same training
        EXPECT_TRUE(longer.find("@tc trainable crc=") == trained.find("@tc trainable crc="));

        // Head training: the recurrent layer is frozen, keeps no cache and is not in the log.
        RecipeSpec head;
        head.mode = 2;
        CollectingSink classifier;
        EXPECT_OK(run(head, classifier));
        EXPECT_TRUE(classifier.find("@tc memory_recurrent") == memory_line(0));
        EXPECT_TRUE(classifier.find(recurrent_layer).empty());
        EXPECT_TRUE(!classifier.find("@tc trained layer=1 kind=Linear weights=15 bias=3").empty());
        EXPECT_TRUE(classifier.find("@tc params layer=0").empty());
        EXPECT_TRUE(!classifier.find("@tc params layer=1 kind=Linear").empty());

        // Training the recurrent layer without a window is refused by the runtime, in its words.
        RecipeSpec no_window;
        CollectingSink refused;
        EXPECT_CODE(run(no_window, refused), ErrorCode::InvalidArgument);
        EXPECT_TRUE(refused.find("@tc error code=InvalidArgument message=").find("bptt_window is 0") != std::string::npos);
        EXPECT_TRUE(refused.lines.back().rfind("@tc end status=failed", 0) == 0);
#else
        // Without training support the program evaluates; the plan is that of the inference.
        EXPECT_TRUE(trained.find("@tc memory_recurrent") == memory_line(0));
        EXPECT_TRUE(!trained.find("@tc training status=compiled_out").empty());
#endif
    }
}

} // namespace

int main()
{
    RUN_TEST(test_format_float);
    RUN_TEST(test_line_writer);
    RUN_TEST(test_dataset_view);
    RUN_TEST(test_recipe_view);
    RUN_TEST(test_run_case);
    RUN_TEST(test_int8_case);
    RUN_TEST(test_recurrent_cases);
    return testsupport::finish("train_compare device module");
}
