// A model of your own on a device, step by step. Read it from top to bottom: it is every call
// that a firmware needs to run a model and to retrain it.
//
// It prints with printf, "%lu" and "%s" only, so that a firmware does not have to link the
// floating-point part of printf; fixed() below turns a float into text.
#include "run_model.hpp"

#include <cstdio>
#include <cstring>
#include <optional>

namespace own_model {
namespace {

using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;
using edgeist::Status;

// The file of samples that common.py writes (write_samples()): this header, the training
// records (input, target) and the test records (input, target, output on the PC), all float32.
struct SamplesHeader {
    char magic[8]; // "EDGSAMP1"
    std::uint32_t inputs;
    std::uint32_t outputs;
    std::uint32_t train_count;
    std::uint32_t test_count;
    std::uint32_t task; // 0: classification, 1: regression
    std::uint32_t loss; // edgeist::LossKind
    std::uint32_t mode; // edgeist::RuntimeMode of the retraining
    std::uint32_t optimizer; // edgeist::OptimizerKind
    std::uint32_t epochs;
    std::uint32_t micro_batch;
    std::uint32_t bptt_window;
    float learning_rate;
    float gradient_clip_norm;
    std::uint32_t reserved;
};
static_assert(sizeof(SamplesHeader) == 64, "the header of the samples is 64 bytes");

// A float as text with `decimals` digits behind the point (at most 6), for printf("%s"): digit
// by digit, so that the small printf of a microcontroller's C library is enough.
auto fixed(float value, char* text, int decimals = 4) noexcept -> const char*
{
    std::uint32_t scale = 1;
    for (int i = 0; i < decimals; ++i) {
        scale *= 10U;
    }
    const bool negative = value < 0.0F;
    const float magnitude = negative ? -value : value;
    auto whole = static_cast<std::uint32_t>(magnitude);
    auto fraction = static_cast<std::uint32_t>((magnitude - static_cast<float>(whole)) * static_cast<float>(scale) + 0.5F);
    if (fraction >= scale) { // rounded up to the next whole number
        fraction -= scale;
        ++whole;
    }
    char digits[24];
    int count = 0;
    for (int i = 0; i < decimals; ++i) {
        digits[count++] = static_cast<char>('0' + fraction % 10U);
        fraction /= 10U;
    }
    digits[count++] = '.';
    do {
        digits[count++] = static_cast<char>('0' + whole % 10U);
        whole /= 10U;
    } while (whole != 0U);
    if (negative) {
        digits[count++] = '-';
    }
    for (int i = 0; i < count; ++i) {
        text[i] = digits[count - 1 - i];
    }
    text[count] = '\0';
    return text;
}

auto failed(const char* step, Status status) noexcept -> int
{
    std::printf("%s failed: %.*s\r\n", step, static_cast<int>(status.message.size()), status.message.data());
    return 1;
}

// Record `index` of a block of records, each `record` floats long: its floats from `first` on.
auto values(ConstByteSpan block, std::size_t record, std::size_t index, std::size_t first, Span<float> destination) noexcept -> void
{
    std::memcpy(destination.data(), block.data() + (index * record + first) * sizeof(float), destination.size() * sizeof(float));
}

auto largest(ConstSpan<float> row) noexcept -> std::size_t
{
    std::size_t best = 0;
    for (std::size_t i = 1; i < row.size(); ++i) {
        if (row[i] > row[best]) {
            best = i;
        }
    }
    return best;
}

} // namespace

auto run(ConstByteSpan model, ConstByteSpan factory_weights, ConstByteSpan samples, Memory memory, Device device, Result* result) noexcept -> int
{
    char text[3][32];

    // --- 1. The model: validate it and read what it is -----------------------------------------
    // `model` (model.hex) is the structure and stays where it is, in flash. `factory_weights`
    // (model_trainable.hex) are the weights the firmware was built with.
    static std::optional<edgeist::ModelInfo> the_info; // static: not on the stack; emplace(): anew in every run
    auto& info = the_info.emplace();
    if (const auto status = edgeist::validate_model(model, factory_weights, &info); !status.ok()) {
        return failed("validating the model", status);
    }
    std::size_t inputs = 0;
    std::size_t outputs = 0;
    if (!info.input.elements(inputs).ok() || !info.output.elements(outputs).ok()) {
        return failed("reading the model", edgeist::make_status(edgeist::ErrorCode::InvalidModel, "its input or output shape is not valid"));
    }
    std::printf("Model: %lu layers, %lu bytes; weights %lu bytes; %lu inputs, %lu outputs\r\n", static_cast<unsigned long>(info.layers.size()),
        static_cast<unsigned long>(model.size()), static_cast<unsigned long>(factory_weights.size()), static_cast<unsigned long>(inputs),
        static_cast<unsigned long>(outputs));

    // --- 2. The samples and the recipe of the retraining ------------------------------------------
    SamplesHeader header {};
    if (samples.size() < sizeof(header)) {
        return failed("reading the samples", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "the file is shorter than its header"));
    }
    std::memcpy(&header, samples.data(), sizeof(header));
    const std::size_t train_record = inputs + outputs;
    const std::size_t test_record = inputs + 2U * outputs;
    const std::size_t expected_bytes = sizeof(header) + (header.train_count * train_record + header.test_count * test_record) * sizeof(float);
    if (std::memcmp(header.magic, "EDGSAMP1", 8) != 0 || header.inputs != inputs || header.outputs != outputs || samples.size() != expected_bytes) {
        return failed("reading the samples", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "they do not belong to this model"));
    }
    if (memory.input.size() < inputs || memory.output.size() < outputs || memory.target.size() < outputs || memory.weights.size() != factory_weights.size()) {
        return failed("checking the buffers", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "input, output, target or weights buffer does not fit the model"));
    }
    const ConstByteSpan train_records(samples.data() + sizeof(header), header.train_count * train_record * sizeof(float));
    const ConstByteSpan test_records(train_records.data() + train_records.size(), header.test_count * test_record * sizeof(float));
    const Span<float> input(memory.input.data(), inputs);
    const Span<float> output(memory.output.data(), outputs);
    const Span<float> target(memory.target.data(), outputs);
    const bool classification = header.task == 0U;

    // --- 3. The weights: the newest checkpoint, or the ones the firmware was built with --------
    // Training changes the weights, so they need a copy in RAM. With a checkpoint region in
    // flash, weights that were retrained earlier are found again after a reset.
    Result local {};
    static std::optional<edgeist::CheckpointManager> checkpoints; // static: not on the stack; emplace(): anew in every run
    checkpoints.reset();
    if (device.checkpoint_flash != nullptr) {
        checkpoints.emplace(*device.checkpoint_flash, factory_weights, edgeist::model_fingerprint(model));
        edgeist::CheckpointInfo loaded;
        if (const auto status = checkpoints->init(); !status.ok()) {
            return failed("scanning the checkpoints", status);
        }
        if (const auto status = checkpoints->load_latest(memory.weights, &loaded); !status.ok()) {
            return failed("loading the weights", status);
        }
        local.generation_loaded = loaded.sequence;
        std::printf("Weights: %s, checkpoint generation %lu\r\n", loaded.sequence == 0U ? "as built into the firmware" : "from a checkpoint",
            static_cast<unsigned long>(loaded.sequence));
    } else {
        std::memcpy(memory.weights.data(), factory_weights.data(), factory_weights.size());
        std::printf("Weights: as built into the firmware (no checkpoint region)\r\n");
    }

    // --- 4. The configuration: what is trained, with which loss and optimizer --------------------
    edgeist::TrainingConfig config {};
#if EDGEIST_ENABLE_TRAINING
    config.mode = static_cast<edgeist::RuntimeMode>(header.mode);
#else
    config.mode = edgeist::RuntimeMode::InferenceOnly; // a build without training code: -DEDGEIST_ENABLE_TRAINING=OFF
#endif
    config.loss = static_cast<edgeist::LossKind>(header.loss);
    config.optimizer = static_cast<edgeist::OptimizerKind>(header.optimizer);
    config.learning_rate = header.learning_rate;
    config.micro_batch_size = header.micro_batch;
    config.bptt_window = header.bptt_window; // recurrent layers: how many steps the backward pass covers
    config.gradient_clip_norm = header.gradient_clip_norm;

    // --- 5. The memory plan: does the model fit, before anything is allocated ---------------------
    edgeist::MemoryReport report;
    if (const auto status = edgeist::MemoryPlanner::estimate(info, config, report); !status.ok()) {
        return failed("planning the memory", status);
    }
    std::printf("Memory: the model needs %lu bytes of working memory (activations %lu, gradients %lu, optimizer %lu); the arena has %lu\r\n",
        static_cast<unsigned long>(report.total_peak_sram_bytes), static_cast<unsigned long>(report.activation_scratch_bytes),
        static_cast<unsigned long>(report.gradient_bytes), static_cast<unsigned long>(report.optimizer_state_bytes),
        static_cast<unsigned long>(memory.arena.size()));

    // --- 6. The runtime ----------------------------------------------------------------------------
    // The three objects are static, so that they are not on the stack of a microcontroller, and
    // made anew here, so that run() can be called again (main_host.cpp does, for a second start).
    static std::optional<edgeist::ModelRuntime> the_runtime;
    static std::optional<edgeist::ScratchArena> the_arena;
    static std::optional<edgeist::SramStorage> the_storage;
    the_runtime.reset();
    auto& arena = the_arena.emplace(memory.arena);
    auto& storage = the_storage.emplace(memory.weights);
    auto& runtime = the_runtime.emplace();
    if (const auto status = runtime.init(edgeist::ModelView { model, ConstByteSpan(memory.weights.data(), memory.weights.size()) }, storage, arena, config);
        !status.ok()) {
        return failed("initialising the runtime", status);
    }

    // --- 7. Inference: every test sample, compared with what the PC computed ----------------------
    // The samples carry what the PC computed with the weights the firmware was built with. A
    // device that starts from a checkpoint has other weights, retrained ones: nothing to compare.
    local.classification = classification;
    local.compared_with_pc = local.generation_loaded == 0U;
    const auto test = [&](float& metric, float* largest_difference) noexcept -> Status {
        float sum = 0.0F;
        for (std::size_t index = 0; index < header.test_count; ++index) {
            values(test_records, test_record, index, 0, input);
            values(test_records, test_record, index, inputs, target);
            if (const auto status = runtime.inference(ConstSpan<float>(input.data(), inputs), output); !status.ok()) {
                return status;
            }
            if (classification) {
                sum += largest(ConstSpan<float>(output.data(), outputs)) == largest(ConstSpan<float>(target.data(), outputs)) ? 1.0F : 0.0F;
            } else {
                for (std::size_t i = 0; i < outputs; ++i) {
                    sum += (output[i] > target[i] ? output[i] - target[i] : target[i] - output[i]) / static_cast<float>(outputs);
                }
            }
            if (largest_difference != nullptr) {
                values(test_records, test_record, index, inputs + outputs, target); // the output on the PC
                for (std::size_t i = 0; i < outputs; ++i) {
                    const float difference = output[i] > target[i] ? output[i] - target[i] : target[i] - output[i];
                    *largest_difference = difference > *largest_difference ? difference : *largest_difference;
                }
            }
        }
        metric = header.test_count != 0U ? sum / static_cast<float>(header.test_count) : 0.0F;
        return Status::success();
    };
    const std::uint32_t started = device.microseconds != nullptr ? device.microseconds() : 0U;
    if (const auto status = test(local.metric_before, local.compared_with_pc ? &local.largest_difference : nullptr); !status.ok()) {
        return failed("inference", status);
    }
    const char* const metric_name = classification ? "share of the test samples it gets right" : "mean absolute error on the test samples";
    if (local.compared_with_pc) {
        std::printf("Inference: %lu test samples; %s: %s; largest difference to the outputs of the PC: %s\r\n",
            static_cast<unsigned long>(header.test_count), metric_name, fixed(local.metric_before, text[0]), fixed(local.largest_difference, text[1], 6));
    } else {
        std::printf("Inference: %lu test samples; %s: %s (retrained weights: not compared with the outputs of the PC)\r\n",
            static_cast<unsigned long>(header.test_count), metric_name, fixed(local.metric_before, text[0]));
    }
    if (device.microseconds != nullptr && header.test_count != 0U) {
        const auto each = (device.microseconds() - started) / header.test_count;
        if (each != 0U) { // a clock too coarse for this model says nothing
            std::printf("Inference: %lu microseconds per sample\r\n", static_cast<unsigned long>(each));
        }
    }

    // --- 8. Retraining on the device ----------------------------------------------------------------
    // A micro batch: begin_micro_batch(), train_sample() for each of its samples (forward pass,
    // loss, backward pass; the gradients add up), apply_updates() (one step of the optimizer).
    // A build with -DEDGEIST_ENABLE_TRAINING=OFF has no training code: it stops after step 7.
#if EDGEIST_ENABLE_TRAINING
    if (config.mode != edgeist::RuntimeMode::InferenceOnly && header.train_count != 0U) {
        for (std::uint32_t epoch = 0; epoch < header.epochs; ++epoch) {
            float loss_sum = 0.0F;
            for (std::size_t first = 0; first < header.train_count; first += header.micro_batch) {
                const std::size_t count = header.train_count - first < header.micro_batch ? header.train_count - first : header.micro_batch;
                if (const auto status = runtime.begin_micro_batch(); !status.ok()) {
                    return failed("starting a micro batch", status);
                }
                for (std::size_t index = first; index < first + count; ++index) {
                    values(train_records, train_record, index, 0, input);
                    values(train_records, train_record, index, inputs, target);
                    float loss = 0.0F;
                    if (const auto status = runtime.train_sample(ConstSpan<float>(input.data(), inputs), ConstSpan<float>(target.data(), outputs), &loss);
                        !status.ok()) {
                        return failed("training on a sample", status);
                    }
                    loss_sum += loss;
                }
                if (const auto status = runtime.apply_updates(static_cast<std::uint32_t>(count)); !status.ok()) {
                    return failed("applying the updates", status);
                }
            }
            const float mean = loss_sum / static_cast<float>(header.train_count);
            if (epoch == 0U) {
                local.loss_first_epoch = mean;
            }
            local.loss_last_epoch = mean;
        }
        std::printf("Retraining: %lu epochs over %lu samples; mean loss %s in the first epoch, %s in the last\r\n", static_cast<unsigned long>(header.epochs),
            static_cast<unsigned long>(header.train_count), fixed(local.loss_first_epoch, text[0]), fixed(local.loss_last_epoch, text[1]));

        if (const auto status = test(local.metric_after, nullptr); !status.ok()) {
            return failed("inference after the retraining", status);
        }
        std::printf("Inference after the retraining: %s: %s (before: %s)\r\n", metric_name, fixed(local.metric_after, text[0]),
            fixed(local.metric_before, text[1]));

        // --- 9. The retrained weights survive a reset -----------------------------------------------
        if (checkpoints.has_value()) {
            edgeist::CheckpointInfo committed;
            if (const auto status = checkpoints->commit(ConstByteSpan(memory.weights.data(), memory.weights.size()), &committed); !status.ok()) {
                return failed("committing the checkpoint", status);
            }
            local.generation_committed = committed.sequence;
            std::printf("Checkpoint: generation %lu committed (%lu bytes)\r\n", static_cast<unsigned long>(committed.sequence),
                static_cast<unsigned long>(committed.payload_bytes));
        }
    } else {
        local.metric_after = local.metric_before;
    }
#else
    local.metric_after = local.metric_before;
    std::printf("Retraining: compiled out (EDGEIST_ENABLE_TRAINING=OFF)\r\n");
#endif

    std::printf("Arena: %lu of %lu bytes used at most\r\n", static_cast<unsigned long>(arena.peak()), static_cast<unsigned long>(arena.capacity()));
    if (result != nullptr) {
        *result = local;
    }
    // The device has to compute what the PC computed: with float32 they agree to a few units in
    // the last place.
    if (!local.compared_with_pc) {
        std::printf("Done: the device runs the weights of its checkpoint\r\n");
        return 0;
    }
    const bool same = local.largest_difference <= 1.0e-3F;
    std::printf(same ? "Done: the device computes what the PC computed\r\n" : "Done, but the outputs differ from those of the PC\r\n");
    return same ? 0 : 2;
}

} // namespace own_model
