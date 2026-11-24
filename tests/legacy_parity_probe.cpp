// Legacy parity probe: executes layout-2 models with the runtime it is linked against and
// prints one line per result.
//
//   legacy_parity_probe --models <dir> [--mnist <dir>]                       print the results
//   legacy_parity_probe --models <dir> [--mnist <dir>] --expect <recording>  compare with a recording
//                       [--changes <file>]
//   legacy_parity_probe --models <dir> --detail <model>.<mutation>           one line per mutated file
//
// The same source is compiled against the runtime of commit c31c625 (the state that was
// published before the 2.1.0 work), against 40e09c3 and against the current tree; it uses
// only what the public API of all of them has. tests/legacy_parity_digests.txt is the output
// of the c31c625 build. The CTest test edgeist_legacy_parity runs the current build with
// --expect on it: whatever the old runtime computed for a model of the old layout, the
// current one must compute bit for bit. doc/testing.md describes the test and how the
// recording was made (tools/record_legacy_parity.sh).
//
// <dir> of --models is written by tools/make_legacy_models.py; <dir> of --mnist is
// examples/mnist_training with its committed model.hex, model_trainable.hex and
// mnist_train_all_random.bin.
//
// Lines are "key value". Keys that start with "s." are structural: the bytes of the files,
// validation (also of damaged files), parsed layer fields, memory reports, status codes and
// arena use. Keys that start with "n." hold digests of floating-point results: inference
// outputs, activation traces, losses, trained images. The runtime of the recording took
// exp, log and pow from the C library; the key "platform.math" is a digest of these functions
// on fixed arguments, so it tells whether a platform's C library is the recording's (glibc
// 2.39, x86-64). The current runtime computes them itself (edgeist/runtime/math.hpp, since
// 2026-11-23) with the same bits on every platform, so the numeric keys are compared
// everywhere, and "platform.math" is only reported.
//
// Two structural results depend on the data model of the platform, which the key
// "platform.layout" names: the width of size_t (where it has 32 bits, the element count of a
// tensor of a damaged file overflows sooner, and validation turns such a file down earlier,
// with OutOfBounds) and alignof(std::max_align_t) (the arena pads its byte buffers to it).
// When the layout differs from the recording's (x86-64: size_t=8,max_align=16), the results
// of damaged files are not compared and the others without their "arena=" (exit status 77).
//
// --changes names a file in the same format with the keys whose value deliberately differs
// from the recording, each with the value of the current runtime ("absent" for a key that
// is no longer computed). Such a key must have the listed value and must differ from the
// recording; every other key must equal the recording. A key that is listed although it
// equals the recording is reported as stale. The comments in that file give the reasons.
//
// Without training support (EDGEIST_ENABLE_TRAINING=0) the training keys are not computed
// and not expected.
#include "edgeist/edgeist.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;

// --- Digests ------------------------------------------------------------------------------

// FNV-1a, 64 bit. Floats enter with their bit pattern, integers as 8 little-endian bytes.
class Digest {
public:
    void bytes(const void* data, std::size_t size)
    {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            state_ ^= p[i];
            state_ *= 0x100000001B3ULL;
        }
    }
    void number(std::uint64_t value)
    {
        unsigned char raw[8];
        for (std::size_t i = 0; i < 8U; ++i) {
            raw[i] = static_cast<unsigned char>((value >> (8U * i)) & 0xFFU);
        }
        bytes(raw, sizeof(raw));
    }
    void real(float value)
    {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        number(bits);
    }
    void reals(const std::vector<float>& values)
    {
        number(values.size());
        for (const float value : values) {
            real(value);
        }
    }
    [[nodiscard]] auto text() const -> std::string
    {
        char buffer[17];
        std::snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(state_));
        return buffer;
    }

private:
    std::uint64_t state_ { 0xCBF29CE484222325ULL };
};

// --- Results ------------------------------------------------------------------------------

std::vector<std::pair<std::string, std::string>> g_results;

void put(const std::string& key, const std::string& value)
{
    g_results.emplace_back(key, value);
}

auto status_text(edgeist::Status status) -> std::string
{
    return status.ok() ? std::string("ok") : "error:" + std::string(edgeist::to_string(status.code));
}

auto read_file(const std::string& path, std::vector<std::byte>& out) -> bool
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return false;
    }
    out.resize(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(file);
}

// --- Platform -----------------------------------------------------------------------------

// The functions of the C library that the runtime's results depend on, and whether the
// compiler contracts a * b + c (the runtime is built with -ffp-contract=off).
auto platform_math() -> std::string
{
    Digest digest;
    volatile float a = 1.0F + 0x1.0p-12F;
    volatile float b = 1.0F - 0x1.0p-12F;
    volatile float c = -1.0F;
    const float product = a * b;
    digest.real(product + c);
    for (int i = -40; i <= 40; ++i) {
        const volatile float x = static_cast<float>(i) * 0.37F + 0.011F;
        digest.real(std::exp(x));
        digest.real(std::log(std::fabs(x) + 1.0e-3F));
        digest.real(std::sqrt(std::fabs(x)));
        digest.real(std::pow(0.9F, static_cast<float>(i + 41)));
        digest.real(std::pow(0.999F, static_cast<float>(i + 41)));
    }
    return digest.text();
}

auto platform_layout() -> std::string
{
    return "size_t=" + std::to_string(sizeof(std::size_t)) + ",max_align=" + std::to_string(alignof(std::max_align_t));
}

// --- Deterministic data (exact_inputs and exact_targets of the test suite) -----------------

auto exact_inputs(std::size_t count, std::size_t sample) -> std::vector<float>
{
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = static_cast<float>(static_cast<int>((i * 29U + sample * 13U + 5U) % 33U) - 16) / 16.0F;
    }
    return out;
}

auto one_hot(std::size_t count, std::size_t hot) -> std::vector<float>
{
    std::vector<float> out(count, 0.0F);
    out[hot % count] = 1.0F;
    return out;
}

// --- One model ----------------------------------------------------------------------------

struct Model {
    std::string name;
    std::vector<std::byte> image;
    std::vector<std::byte> trainable;
    edgeist::NumericDataType type { edgeist::NumericDataType::Float32 };
    std::size_t input_elements { 0 };
    std::size_t output_elements { 0 };
    std::uint32_t frozen_prefix { 0 };
};

// A sample source: the generated samples of the test suite, or records of a data set.
struct Samples {
    std::size_t count { 0 };
    std::vector<std::vector<float>> inputs; // empty: exact_inputs()
    std::vector<std::size_t> labels;

    [[nodiscard]] auto input(const Model& model, std::size_t index) const -> std::vector<float>
    {
        return inputs.empty() ? exact_inputs(model.input_elements, index) : inputs[index % inputs.size()];
    }
    [[nodiscard]] auto target(const Model& model, std::size_t index) const -> std::vector<float>
    {
        return one_hot(model.output_elements, labels.empty() ? index : labels[index % labels.size()]);
    }
};

struct ModeCase {
    const char* name;
    edgeist::RuntimeMode mode;
};
struct OptimizerCase {
    const char* name;
    edgeist::OptimizerKind kind;
    float learning_rate;
};

const ModeCase kModes[] = { { "full", edgeist::RuntimeMode::FullTraining }, { "last", edgeist::RuntimeMode::LastLayerTraining },
    { "frozen", edgeist::RuntimeMode::FrozenLayerTraining } };
const OptimizerCase kOptimizers[] = { { "sgd", edgeist::OptimizerKind::Sgd, 0.05F }, { "momentum", edgeist::OptimizerKind::Momentum, 0.05F },
    { "adam", edgeist::OptimizerKind::Adam, 0.01F } };

auto base_config(const Model& model) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    config.inference_data_type = model.type;
    config.training_data_type = model.type;
    config.quantization.activation_scale = 1.0F / 64.0F;
    config.quantization.weight_scale = 1.0F / 64.0F;
    config.quantization.bias_scale = 1.0F / 64.0F;
    config.quantization.gradient_scale = 1.0F / 64.0F;
    config.micro_batch_size = 2;
    config.frozen_prefix_layers = model.frozen_prefix;
    return config;
}

// The fields that the report of every version has.
void put_memory(const std::string& key, const edgeist::MemoryReport& report)
{
    std::ostringstream text;
    text << report.model_flash_bytes << ',' << report.trainable_storage_bytes << ',' << report.persistent_sram_bytes << ','
         << report.activation_scratch_bytes << ',' << report.gradient_bytes << ',' << report.optimizer_state_bytes << ',' << report.temporary_bytes
         << ',' << report.total_peak_sram_bytes << ',' << report.inference_element_bytes << ',' << report.training_element_bytes;
    put(key, text.str());
}

void structure(const Model& model)
{
    const std::string key = "s." + model.name;
    Digest files;
    files.number(model.image.size());
    files.bytes(model.image.data(), model.image.size());
    files.number(model.trainable.size());
    files.bytes(model.trainable.data(), model.trainable.size());
    put(key + ".files", files.text());

    edgeist::ModelInfo info;
    const auto status = edgeist::validate_model(ConstByteSpan(model.image.data(), model.image.size()),
        ConstByteSpan(model.trainable.data(), model.trainable.size()), &info);
    put(key + ".validate", status_text(status));
    if (!status.ok()) {
        return;
    }
    Digest layers;
    layers.number(info.layers.size());
    layers.number(info.model_bytes);
    layers.number(info.trainable_bytes);
    for (const auto shape : { info.input, info.output }) {
        layers.number(shape.channels);
        layers.number(shape.height);
        layers.number(shape.width);
    }
    for (const auto& layer : info.layers) {
        layers.number(static_cast<std::uint64_t>(layer.id));
        layers.number(layer.layer_nr);
        layers.number(layer.predecessor_count);
        layers.number(layer.file_offset);
        layers.number(layer.header_bytes);
        for (const auto shape : { layer.input, layer.output }) {
            layers.number(shape.channels);
            layers.number(shape.height);
            layers.number(shape.width);
        }
        layers.number(static_cast<std::uint64_t>(layer.data_encoding));
        layers.number(layer.weights_frozen);
        layers.number(layer.weights_trainable);
        layers.number(layer.bias_frozen);
        layers.number(layer.bias_trainable);
        layers.number(layer.offsets.weightsTrainableOffset);
        layers.number(layer.offsets.biasTrainableOffset);
        for (const auto value : layer.kernel) {
            layers.number(value);
        }
        layers.number(layer.dilation[0]);
        layers.number(layer.dilation[1]);
        layers.number(layer.groups);
        layers.real(layer.dropout_rate);
    }
    put(key + ".layers", layers.text());

    auto config = base_config(model);
    edgeist::MemoryReport report;
    auto planned = edgeist::MemoryPlanner::estimate(info, config, report);
    if (planned.ok()) {
        put_memory(key + ".memory.inference", report);
    } else {
        put(key + ".memory.inference", status_text(planned));
    }
    for (const auto& mode : kModes) {
        for (const auto& optimizer : kOptimizers) {
            config.mode = mode.mode;
            config.optimizer = optimizer.kind;
            report = {};
            planned = edgeist::MemoryPlanner::estimate(info, config, report);
            const std::string name = key + ".memory." + mode.name + "." + optimizer.name;
            if (planned.ok()) {
                put_memory(name, report);
            } else {
                put(name, status_text(planned));
            }
        }
    }
}

// A runtime on a working copy of the trainable image.
struct Session {
    std::vector<std::byte> working;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;
    edgeist::Status status;

    Session(const Model& model, const edgeist::TrainingConfig& config)
        : working(model.trainable)
        , scratch(4U << 20U)
        , arena(ByteSpan(scratch.data(), scratch.size()))
        , storage(ByteSpan(working.data(), working.size()))
    {
        status = runtime.init(edgeist::ModelView { ConstByteSpan(model.image.data(), model.image.size()), ConstByteSpan(working.data(), working.size()) },
            storage, arena, config);
    }
};

void inference(const Model& model, const Samples& samples, std::size_t count)
{
    Session session(model, base_config(model));
    std::string summary = "init=" + status_text(session.status);
    edgeist::ModelInfo info;
    if (!session.status.ok()
        || !edgeist::validate_model(ConstByteSpan(model.image.data(), model.image.size()), ConstByteSpan(model.trainable.data(), model.trainable.size()),
            &info)
                .ok()) {
        put("s." + model.name + ".inference", summary);
        return;
    }
    summary += " arena=" + std::to_string(session.arena.peak()) + " status=";
    std::size_t trace_elements = 0;
    for (const auto& layer : info.layers) {
        std::size_t elements = 0;
        (void)layer.output_elements(elements);
        trace_elements += elements;
    }
    Digest outputs;
    Digest traces;
    for (std::size_t sample = 0; sample < count; ++sample) {
        const auto input = samples.input(model, sample);
        std::vector<float> output(model.output_elements, 0.0F);
        std::vector<float> plain(model.output_elements, 0.0F);
        std::vector<float> values(trace_elements, 0.0F);
        std::vector<std::uint32_t> offsets(info.layers.size() + 1U, 0U);
        edgeist::ActivationTraceBuffer trace { Span<float>(values.data(), values.size()), Span<std::uint32_t>(offsets.data(), offsets.size()) };
        const auto traced
            = session.runtime.inference_with_trace(ConstSpan<float>(input.data(), input.size()), Span<float>(output.data(), output.size()), trace);
        const auto direct = session.runtime.inference(ConstSpan<float>(input.data(), input.size()), Span<float>(plain.data(), plain.size()));
        summary += (sample == 0U ? "" : ",") + status_text(traced) + "/" + status_text(direct);
        outputs.reals(output);
        outputs.reals(plain);
        traces.reals(values);
        for (const auto offset : offsets) {
            traces.number(offset);
        }
        traces.number(trace.layer_count);
        traces.number(trace.used_values);
    }
    put("s." + model.name + ".inference", summary);
    put("n." + model.name + ".inference", "outputs=" + outputs.text() + " trace=" + traces.text());
}

#if EDGEIST_ENABLE_TRAINING
// `sizes`: the micro batches, one optimizer step each; the samples are taken in order.
void training(const Model& model, const Samples& samples, const ModeCase& mode, const OptimizerCase& optimizer, const std::string& batching,
    const std::vector<std::uint32_t>& sizes)
{
    const std::string name = model.name + ".train." + mode.name + "." + optimizer.name + "." + batching;
    auto config = base_config(model);
    config.mode = mode.mode;
    config.optimizer = optimizer.kind;
    config.learning_rate = optimizer.learning_rate;
    config.micro_batch_size = sizes.front();
    Session session(model, config);
    if (!session.status.ok()) {
        put("s." + name, "init=" + status_text(session.status));
        return;
    }
    std::vector<float> losses;
    auto status = edgeist::Status::success();
    std::size_t position = 0;
    for (const auto size : sizes) {
        status = session.runtime.begin_micro_batch();
        for (std::uint32_t i = 0; i < size && status.ok(); ++i) {
            const auto input = samples.input(model, position);
            const auto target = samples.target(model, position);
            ++position;
            float loss = 0.0F;
            status = session.runtime.train_sample(ConstSpan<float>(input.data(), input.size()), ConstSpan<float>(target.data(), target.size()), &loss);
            losses.push_back(loss);
        }
        if (status.ok()) {
            status = session.runtime.apply_updates(size);
        }
        if (!status.ok()) {
            break;
        }
    }
    put("s." + name, "init=ok arena=" + std::to_string(session.arena.peak()) + " status=" + status_text(status) + " trained=" + std::to_string(session.runtime.stats().trained_samples));
    Digest loss_digest;
    loss_digest.reals(losses);
    loss_digest.real(session.runtime.stats().last_loss);
    Digest image;
    image.bytes(session.working.data(), session.working.size());
    Digest after;
    for (std::size_t sample = 0; sample < 2U; ++sample) {
        const auto input = samples.input(model, sample);
        std::vector<float> output(model.output_elements, 0.0F);
        const auto inferred = session.runtime.inference(ConstSpan<float>(input.data(), input.size()), Span<float>(output.data(), output.size()));
        after.number(inferred.ok() ? 1U : 0U);
        after.reals(output);
    }
    put("n." + name, "losses=" + loss_digest.text() + " image=" + image.text() + " output=" + after.text());
}
#endif

// --- Damaged files ------------------------------------------------------------------------

struct Mutation {
    const char* name;
    // Returns false when `index` is past the last mutation of this kind.
    bool (*apply)(const Model& model, std::size_t index, std::vector<std::byte>& image, std::vector<std::byte>& trainable);
};

const Mutation kMutations[] = {
    // The model image cut off after `index` bytes.
    { "truncated",
        [](const Model& model, std::size_t index, std::vector<std::byte>& image, std::vector<std::byte>&) {
            if (index >= model.image.size()) {
                return false;
            }
            image.resize(index);
            return true;
        } },
    // One byte of the model image set to 0x00, to 0xFF, or increased by one.
    { "byte_00",
        [](const Model& model, std::size_t index, std::vector<std::byte>& image, std::vector<std::byte>&) {
            if (index >= model.image.size()) {
                return false;
            }
            image[index] = std::byte { 0x00 };
            return true;
        } },
    { "byte_ff",
        [](const Model& model, std::size_t index, std::vector<std::byte>& image, std::vector<std::byte>&) {
            if (index >= model.image.size()) {
                return false;
            }
            image[index] = std::byte { 0xFF };
            return true;
        } },
    { "byte_plus_1",
        [](const Model& model, std::size_t index, std::vector<std::byte>& image, std::vector<std::byte>&) {
            if (index >= model.image.size()) {
                return false;
            }
            image[index] = static_cast<std::byte>(static_cast<unsigned>(image[index]) + 1U);
            return true;
        } },
    // The trainable image shorter by 1 to 64 bytes, and empty.
    { "trainable_short",
        [](const Model& model, std::size_t index, std::vector<std::byte>&, std::vector<std::byte>& trainable) {
            if (index > 64U || index >= model.trainable.size()) {
                return false;
            }
            trainable.resize(index == 64U ? 0U : model.trainable.size() - 1U - index);
            return true;
        } },
};

// validate_model() on every damaged file of one kind: how often each status was returned,
// and a digest of the sequence. `detail` prints one line per file instead.
void mutations(const Model& model, const Mutation& mutation, bool detail)
{
    std::map<std::string, std::size_t> counts;
    Digest sequence;
    for (std::size_t index = 0;; ++index) {
        auto image = model.image;
        auto trainable = model.trainable;
        if (!mutation.apply(model, index, image, trainable)) {
            break;
        }
        const auto status = edgeist::validate_model(ConstByteSpan(image.data(), image.size()), ConstByteSpan(trainable.data(), trainable.size()));
        const std::string text = status.ok() ? std::string("Ok") : std::string(edgeist::to_string(status.code));
        ++counts[text];
        sequence.bytes(text.data(), text.size());
        sequence.number(index);
        if (detail) {
            std::cout << index << ' ' << text << (status.ok() ? std::string() : " (" + std::string(status.message) + ")") << '\n';
        }
    }
    std::string summary;
    for (const auto& [text, count] : counts) {
        summary += text + "=" + std::to_string(count) + " ";
    }
    put("s." + model.name + ".damaged." + mutation.name, summary + "sequence=" + sequence.text());
}

void run_model(const Model& model, const Samples& samples, const std::vector<std::pair<std::string, std::vector<std::uint32_t>>>& batchings)
{
    structure(model);
    for (const auto& mutation : kMutations) {
        mutations(model, mutation, false);
    }
    inference(model, samples, std::max<std::size_t>(3U, std::min<std::size_t>(samples.count, 5U)));
#if EDGEIST_ENABLE_TRAINING
    for (const auto& mode : kModes) {
        for (const auto& optimizer : kOptimizers) {
            for (const auto& batching : batchings) {
                training(model, samples, mode, optimizer, batching.first, batching.second);
            }
        }
    }
#else
    (void)batchings;
#endif
}

auto type_of(const std::string& encoding, edgeist::NumericDataType& type) -> bool
{
    if (encoding == "fp32") {
        type = edgeist::NumericDataType::Float32;
    } else if (encoding == "fp16") {
        type = edgeist::NumericDataType::Float16;
    } else if (encoding == "int8") {
        type = edgeist::NumericDataType::Int8;
    } else {
        return false;
    }
    return true;
}

// `detail`: "<model>.<mutation>" prints the status of every damaged file of that kind and nothing else.
auto run_generated_models(const std::string& directory, const std::string& detail) -> bool
{
    std::ifstream manifest(directory + "/manifest.txt");
    if (!manifest) {
        std::cerr << "legacy_parity_probe: cannot read " << directory << "/manifest.txt\n";
        return false;
    }
    // Micro batches of one size, and a shorter last batch (the step number of Adam was
    // derived from the sample count up to 2.0.0, which only fits batches of one size).
    const std::vector<std::pair<std::string, std::vector<std::uint32_t>>> batchings { { "equal", { 2, 2, 2, 2 } }, { "unequal", { 3, 3, 2 } } };
    std::string line;
    while (std::getline(manifest, line)) {
        std::istringstream fields(line);
        Model model;
        std::string encoding;
        std::string flags;
        if (!(fields >> model.name >> encoding >> model.input_elements >> model.output_elements >> model.frozen_prefix >> flags)) {
            continue;
        }
        if (!type_of(encoding, model.type) || !read_file(directory + "/" + model.name + ".model", model.image)
            || !read_file(directory + "/" + model.name + ".trainable", model.trainable)) {
            std::cerr << "legacy_parity_probe: cannot read the files of " << model.name << '\n';
            return false;
        }
        if (!detail.empty()) {
            for (const auto& mutation : kMutations) {
                if (detail == model.name + "." + mutation.name) {
                    mutations(model, mutation, true);
                }
            }
            continue;
        }
        Samples samples;
        samples.count = 8;
        run_model(model, samples, batchings);
    }
    return true;
}

// The committed MNIST example: Linear(784, 10) and Softmax in fp32, five records of
// 784 float32 values and a label byte.
auto run_mnist(const std::string& directory) -> bool
{
    Model model;
    model.name = "mnist";
    model.input_elements = 784;
    model.output_elements = 10;
    model.frozen_prefix = 0;
    std::vector<std::byte> records;
    if (!read_file(directory + "/model.hex", model.image) || !read_file(directory + "/model_trainable.hex", model.trainable)
        || !read_file(directory + "/mnist_train_all_random.bin", records)) {
        std::cerr << "legacy_parity_probe: cannot read the MNIST example in " << directory << '\n';
        return false;
    }
    constexpr std::size_t kRecordBytes = 784U * sizeof(float) + 1U;
    Samples samples;
    samples.count = records.size() / kRecordBytes;
    if (samples.count == 0U || records.size() % kRecordBytes != 0U) {
        std::cerr << "legacy_parity_probe: mnist_train_all_random.bin is not a list of records\n";
        return false;
    }
    for (std::size_t i = 0; i < samples.count; ++i) {
        std::vector<float> image(784);
        std::memcpy(image.data(), records.data() + i * kRecordBytes, 784U * sizeof(float));
        samples.inputs.push_back(std::move(image));
        samples.labels.push_back(static_cast<std::size_t>(records[i * kRecordBytes + 784U * sizeof(float)]));
    }
    Digest data;
    data.bytes(records.data(), records.size());
    put("s.mnist.records", data.text());
    // Two epochs over the five records: one sample per step, the whole epoch per step, and
    // a batch size of two with a shorter last batch.
    run_model(model, samples, { { "single", { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 } }, { "epoch", { 5, 5 } }, { "unequal", { 2, 2, 1, 2, 2, 1 } } });
    return true;
}

// --- Comparison -----------------------------------------------------------------------------

// Lines "key value"; empty lines and lines that start with '#' are skipped.
auto read_results(const std::string& path, std::map<std::string, std::string>& out) -> bool
{
    std::ifstream file(path);
    if (!file) {
        std::cerr << "legacy_parity_probe: cannot read " << path << '\n';
        return false;
    }
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto space = line.find(' ');
        if (space == std::string::npos) {
            std::cerr << "legacy_parity_probe: malformed line in " << path << ": " << line << '\n';
            return false;
        }
        out[line.substr(0, space)] = line.substr(space + 1U);
    }
    return true;
}

auto is_training_key(const std::string& key) -> bool
{
    return key.find(".train.") != std::string::npos;
}

auto compare(const std::string& expect_path, const std::string& changes_path) -> int
{
    std::map<std::string, std::string> expected;
    std::map<std::string, std::string> changes;
    if (!read_results(expect_path, expected) || (!changes_path.empty() && !read_results(changes_path, changes))) {
        return 2;
    }
    const std::map<std::string, std::string> computed(g_results.begin(), g_results.end());
    const bool training = EDGEIST_ENABLE_TRAINING != 0;
    const auto recorded_math = expected.find("platform.math");
    const bool same_math = recorded_math != expected.end() && recorded_math->second == computed.at("platform.math");
    const auto recorded_layout = expected.find("platform.layout");
    const bool same_layout = recorded_layout != expected.end() && recorded_layout->second == computed.at("platform.layout");
    std::size_t equal = 0;
    std::size_t confirmed = 0;
    std::size_t layout_skipped = 0;
    std::size_t failures = 0;
    const auto report = [&failures](const std::string& text) {
        ++failures;
        if (failures <= 40U) {
            std::cerr << "legacy parity: " << text << '\n';
        }
    };
    const auto damaged = [](const std::string& key) { return key.find(".damaged.") != std::string::npos; };
    // The numeric results are compared on every platform: the runtime computes exp, log, log1p,
    // tanh and Adam's power itself (edgeist/runtime/math.hpp), so they no longer depend on the
    // C library that "platform.math" describes. The recording's values do (c31c625 called it);
    // the results where that shows are listed in the changes.
    const auto comparable = [&](const std::string& key) {
        return key != "platform.math" && key != "platform.layout" && (training || !is_training_key(key)) && (same_layout || !damaged(key));
    };
    // Another data model: a value without the number of its "arena=".
    const auto layout_free = [&](const std::string& value) {
        if (same_layout) {
            return value;
        }
        const auto at = value.find("arena=");
        if (at == std::string::npos) {
            return value;
        }
        auto end = at + 6U;
        while (end < value.size() && value[end] >= '0' && value[end] <= '9') {
            ++end;
        }
        return value.substr(0, at + 6U) + "*" + value.substr(end);
    };
    for (const auto& [key, value] : computed) {
        if (!comparable(key)) {
            layout_skipped += (damaged(key) && !same_layout) ? 1U : 0U;
            continue;
        }
        const auto old = expected.find(key);
        const auto change = changes.find(key);
        const auto mine = layout_free(value);
        if (change != changes.end()) {
            if (mine != layout_free(change->second)) {
                report(key + " is \"" + value + "\", the list of changes says \"" + change->second + "\"");
            } else if (old != expected.end() && old->second == value) {
                report(key + " is listed as changed but equals the recording");
            } else {
                ++confirmed;
            }
        } else if (old == expected.end()) {
            report(key + " = \"" + value + "\" is not in the recording");
        } else if (layout_free(old->second) != mine) {
            report(key + " is \"" + value + "\", the recording has \"" + old->second + "\"");
        } else {
            ++equal;
        }
    }
    // What the recording has and this runtime did not compute must be listed as absent.
    for (const auto& [key, value] : expected) {
        (void)value;
        if (computed.count(key) != 0U || !comparable(key)) {
            continue;
        }
        const auto change = changes.find(key);
        if (change != changes.end() && change->second == "absent") {
            ++confirmed;
        } else {
            report(key + " is in the recording and was not computed");
        }
    }
    for (const auto& [key, value] : changes) {
        if (computed.count(key) == 0U && comparable(key) && (value != "absent" || expected.count(key) == 0U)) {
            report(key + " is in the list of changes and was not computed");
        }
    }
    if (failures > 40U) {
        std::cerr << "legacy parity: ... and " << failures - 40U << " more\n";
    }
    std::cout << "legacy parity: " << equal << " results equal to the recording, " << confirmed << " listed changes confirmed, " << failures
              << " failures";
    if (!same_math) {
        std::cout << "; the C library of this platform computes exp, log and pow otherwise than the recording's (platform.math), "
                     "which the runtime's results do not depend on";
    }
    if (!same_layout) {
        std::cout << "; the data model of this platform (" << computed.at("platform.layout") << ") is not the recording's ("
                  << (recorded_layout != expected.end() ? recorded_layout->second : std::string("none")) << "): " << layout_skipped
                  << " results of damaged files not compared, the others without their arena use";
    }
    if (!training) {
        std::cout << "; training is compiled out, its results are not compared";
    }
    std::cout << '\n';
    if (failures != 0U) {
        return 1;
    }
    return same_layout ? 0 : 77;
}

} // namespace

int main(int argc, char** argv)
{
    std::string models;
    std::string mnist;
    std::string expect;
    std::string changes;
    std::string detail;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        std::string* target = nullptr;
        if (argument == "--models") {
            target = &models;
        } else if (argument == "--mnist") {
            target = &mnist;
        } else if (argument == "--expect") {
            target = &expect;
        } else if (argument == "--changes") {
            target = &changes;
        } else if (argument == "--detail") {
            target = &detail;
        }
        if (target == nullptr || i + 1 >= argc) {
            std::cerr << "usage: legacy_parity_probe --models <dir> [--mnist <dir>] [--expect <recording> [--changes <file>]] [--detail <model>.<mutation>]\n";
            return 2;
        }
        *target = argv[++i];
    }
    if (models.empty()) {
        std::cerr << "legacy_parity_probe: --models is required\n";
        return 2;
    }
    if (!detail.empty()) {
        return run_generated_models(models, detail) ? 0 : 2;
    }
    put("platform.math", platform_math());
    put("platform.layout", platform_layout());
    if (!run_generated_models(models, std::string()) || (!mnist.empty() && !run_mnist(mnist))) {
        return 2;
    }
    if (!expect.empty()) {
        return compare(expect, changes);
    }
    for (const auto& [key, value] : g_results) {
        std::cout << key << ' ' << value << '\n';
    }
    return 0;
}
