#include "train_compare/runner.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "edgeist/distributed/transport.hpp"
#include "edgeist/runtime/checkpoint.hpp"
#include "edgeist/runtime/losses.hpp"
#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/model_runtime.hpp"
#include "edgeist/runtime/partition_image.hpp"
#include "edgeist/runtime/storage.hpp"
#include "edgeist/runtime/training_config.hpp"
#include "edgeist/runtime/training_plan.hpp"

#include "train_compare/case_files.hpp"

namespace edgeist::train_compare {

namespace {

    // The runtime's estimate does not contain the padding in front of its aligned buffers.
    constexpr std::size_t kArenaReserveBytes = 256;
    constexpr std::size_t kSampleAlignment = 16;
    // Bytes of trained parameters read at once from a node of a cluster for the log (a multiple of
    // kHexBytesPerLine; on the stack).
    constexpr std::size_t kParameterPieceBytes = 16U * kHexBytesPerLine;

    struct ParsedCase {
        ModelInfo info;
        DatasetView dataset;
        RecipeView recipe;
        // The recipe as a TrainingConfig, and what the runtime is initialised with: the same,
        // except in a build without training support, which can only evaluate.
        TrainingConfig recipe_config;
        TrainingConfig config;
        std::size_t inputs { 0 };
        std::size_t outputs { 0 };
        // An int8 case: the model carries its quantisation, and the 8-bit samples go to
        // inference_u8 and train_sample_u8 as they are stored.
        bool quantised { false };
    };

    // One float32 buffer of the sample buffers that lie in front of the runtime's arena.
    [[nodiscard]] constexpr auto sample_buffer_bytes(std::size_t elements) noexcept -> std::size_t
    {
        return (elements * sizeof(float) + kSampleAlignment - 1U) / kSampleAlignment * kSampleAlignment;
    }

    // The layer range a runtime executes with this model image: the whole model, or the
    // partition of a partition image (doc/file_format.md, section 3.3).
    [[nodiscard]] auto image_partition(const ModelInfo& info) noexcept -> PartitionConfig
    {
        return PartitionConfig { info.partition_image.first_layer, info.partition_image.last_layer };
    }

    // What the recipe asks of the runtime, as a TrainingConfig: what every node of a case,
    // coordinator or worker, initialises its runtime with.
    [[nodiscard]] auto configure(ParsedCase& parsed) -> Status
    {
        const auto& recipe = parsed.recipe;
        if (recipe.inference_data_type != recipe.training_data_type
            || (recipe.inference_data_type != NumericDataType::Float32 && recipe.inference_data_type != NumericDataType::Int8)) {
            return make_status(ErrorCode::InvalidArgument, "this program runs a case in fp32 or in int8, inference and training in the same type");
        }
        parsed.quantised = recipe.inference_data_type == NumericDataType::Int8;
        if (recipe.keep_state_across_calls) {
            return make_status(ErrorCode::InvalidArgument, "every sample is an independent sequence: the recurrent state mode must be reset_per_call");
        }

        auto& config = parsed.recipe_config;
        config = TrainingConfig {};
        config.mode = recipe.mode;
        config.optimizer = recipe.optimizer;
        config.loss = recipe.loss;
        config.trainable_storage = StorageKind::Sram;
        config.inference_data_type = recipe.inference_data_type;
        config.training_data_type = recipe.training_data_type;
        config.learning_rate = recipe.learning_rate;
        config.momentum = recipe.momentum;
        config.beta1 = recipe.beta1;
        config.beta2 = recipe.beta2;
        config.epsilon = recipe.epsilon;
        config.micro_batch_size = recipe.micro_batch_size;
        // Every sample of a case is an independent sequence.
        config.recurrent_state_mode = RecurrentStateMode::ResetPerCall;
        config.bptt_window = recipe.bptt_window;
        config.gradient_clip_norm = recipe.gradient_clip_norm;
        parsed.config = config;
        if (EDGEIST_ENABLE_TRAINING == 0) {
            parsed.config.mode = RuntimeMode::InferenceOnly;
        }
        return Status::success();
    }

    // Model and recipe: all a worker of a distributed run needs.
    [[nodiscard]] auto parse_model_and_recipe(const CaseFiles& files, ParsedCase& parsed) -> Status
    {
        EDGEIST_RETURN_IF_ERROR(parsed.recipe.parse(files.recipe));
        EDGEIST_RETURN_IF_ERROR(validate_model(files.model, files.trainable, &parsed.info));
        EDGEIST_RETURN_IF_ERROR(parsed.info.input.elements(parsed.inputs));
        EDGEIST_RETURN_IF_ERROR(parsed.info.output.elements(parsed.outputs));
        return configure(parsed);
    }

    [[nodiscard]] auto parse_case(const CaseFiles& files, ParsedCase& parsed) -> Status
    {
        EDGEIST_RETURN_IF_ERROR(parsed.recipe.parse(files.recipe));
        EDGEIST_RETURN_IF_ERROR(parsed.dataset.parse(files.dataset));
        EDGEIST_RETURN_IF_ERROR(validate_model(files.model, files.trainable, &parsed.info));
        EDGEIST_RETURN_IF_ERROR(parsed.info.input.elements(parsed.inputs));
        EDGEIST_RETURN_IF_ERROR(parsed.info.output.elements(parsed.outputs));

        const auto& recipe = parsed.recipe;
        if (parsed.dataset.elements() != parsed.inputs) {
            return make_status(ErrorCode::ShapeMismatch, "the samples of the data set do not have the size of the model input");
        }
        if (parsed.dataset.classes() != parsed.outputs) {
            return make_status(ErrorCode::ShapeMismatch, "the model does not have one output per class of the data set");
        }
        if (recipe.train_count != parsed.dataset.count(Split::Train)) {
            return make_status(ErrorCode::InvalidArgument, "the recipe was written for a train split of another size");
        }
        EDGEIST_RETURN_IF_ERROR(configure(parsed));
        if (parsed.quantised) {
            // inference_u8 and train_sample_u8: pixel p enters the model as the real value
            // p * inputScale, which must be what the data set means by its samples.
            if (parsed.dataset.encoding() != SampleEncoding::U8) {
                return make_status(ErrorCode::InvalidArgument, "an int8 case takes 8-bit samples, the data set holds float32 samples");
            }
            if (!(parsed.info.input_scale > 0.0F) || parsed.info.input_scale != parsed.dataset.scale()) {
                return make_status(ErrorCode::InvalidArgument, "the input scale of the model is not the scale of the 8-bit samples of the data set");
            }
        }
        // A model that this runtime does not execute in the type of the recipe is turned down
        // here, with the runtime's own words.
        TrainingConfig inference = parsed.recipe_config;
        inference.mode = RuntimeMode::InferenceOnly;
        MemoryReport inference_plan;
        return MemoryPlanner::estimate(parsed.info, inference, image_partition(parsed.info), inference_plan);
    }

    [[nodiscard]] auto fill_requirements(const CaseFiles& files, const ParsedCase& parsed, Requirements& out, const PartitionConfig* partition = nullptr) noexcept
        -> Status
    {
        out = Requirements {};
        // Without a partition: what the image runs, the whole model or the partition of a partition image.
        EDGEIST_RETURN_IF_ERROR(MemoryPlanner::estimate(parsed.info, parsed.config, partition != nullptr ? *partition : image_partition(parsed.info), out.memory));
        // One output and one target buffer, and a float32 input buffer unless the samples are
        // handed to the runtime as the bytes they are stored as.
        out.sample_buffer_bytes = (parsed.quantised ? 0U : sample_buffer_bytes(parsed.inputs)) + 2U * sample_buffer_bytes(parsed.outputs);
        out.arena_bytes = out.memory.total_peak_sram_bytes + out.sample_buffer_bytes + kArenaReserveBytes;
        out.weights_bytes = files.trainable.size();
        out.flash_bytes = files.model.size() + files.trainable.size() + files.dataset.size() + files.recipe.size();
        return Status::success();
    }

    // "1.234": three decimals, without printf's floating point (not linked on every board).
    auto format_fixed3(char* out, std::size_t capacity, float value) noexcept -> void
    {
        const bool negative = value < 0.0F;
        const float magnitude = negative ? -value : value;
        const auto milli = magnitude < 4.0e6F ? static_cast<std::uint32_t>(magnitude * 1000.0F + 0.5F) : 4000000000U;
        std::snprintf(out, capacity, "%s%lu.%03lu", negative ? "-" : "", static_cast<unsigned long>(milli / 1000U), static_cast<unsigned long>(milli % 1000U));
    }

    [[nodiscard]] auto argmax(ConstSpan<float> values) noexcept -> std::uint32_t
    {
        return static_cast<std::uint32_t>(std::max_element(values.begin(), values.end()) - values.begin());
    }

    // One run: the parsed case, the buffers and the log.
    class Run {
    public:
        Run(const CaseFiles& files, const Workspace& workspace, const RunOptions& options, LineWriter& log, RunSummary& summary) noexcept
            : files_(files)
            , workspace_(workspace)
            , options_(options)
            , log_(log)
            , summary_(summary)
        {
        }

        [[nodiscard]] auto execute() -> Status
        {
            log_.begin("begin").number("format", kLogFormat).text("training", EDGEIST_ENABLE_TRAINING != 0 ? "enabled" : "compiled_out").end();
            EDGEIST_RETURN_IF_ERROR(parse_case(files_, case_));
            const ClusterRun* cluster = options_.cluster;
            if (cluster != nullptr) {
                EDGEIST_RETURN_IF_ERROR(check_cluster(*cluster));
            } else if (case_.info.partition_image.partial
                && (case_.info.partition_image.first_layer != 0U || case_.info.partition_image.last_layer != case_.info.layers.size())) {
                return make_status(ErrorCode::InvalidArgument,
                    "the model image is the partition image of one node (doc/file_format.md, section 3.3): it runs as node of a cluster, not alone");
            }
            Requirements requirements;
            EDGEIST_RETURN_IF_ERROR(fill_requirements(files_, case_, requirements, cluster != nullptr ? &cluster->partitions[0] : nullptr));
            log_configuration(requirements);
            if (cluster != nullptr) {
                log_.begin("cluster").number("nodes", cluster->partitions.size()).end();
                for (std::size_t node = 0; node < cluster->partitions.size(); ++node) {
                    log_.begin("node").number("index", node).number("first", cluster->partitions[node].first_layer).number("last", cluster->partitions[node].last_layer).end();
                }
            }
            if (options_.plan_only) {
                return Status::success();
            }

            // --- Memory: sample buffers in front, the rest of the arena for the runtime -------
            if (workspace_.weights.size() < files_.trainable.size()) {
                return make_status(ErrorCode::BufferTooSmall, "the buffer for the working copy of the weights is smaller than the trainable image");
            }
            ByteSpan arena = workspace_.arena;
            if (!case_.quantised) {
                EDGEIST_RETURN_IF_ERROR(carve(arena, case_.inputs, input_));
            }
            EDGEIST_RETURN_IF_ERROR(carve(arena, case_.outputs, output_));
            EDGEIST_RETURN_IF_ERROR(carve(arena, case_.outputs, target_));
            const std::size_t sample_bytes = workspace_.arena.size() - arena.size();
            const ByteSpan weights = workspace_.weights.subspan(0U, files_.trainable.size());
            if (!weights.empty()) {
                std::memcpy(weights.data(), files_.trainable.data(), weights.size());
            }
            ScratchArena scratch { arena };
            SramStorage storage { weights };
            ModelRuntime runtime;
            const ModelView view { files_.model, ConstByteSpan(weights.data(), weights.size()) };
            if (cluster != nullptr) {
                // Node 0 of the cluster: its own partition, the rest through the coordinator.
                EDGEIST_RETURN_IF_ERROR(runtime.init(view, storage, scratch, case_.config, cluster->partitions[0]));
                node_config_.partitions = cluster->partitions;
                node_config_.io_timeout_ms = cluster->io_timeout_ms;
                node_config_.sync_full_image = false; // only collect what the workers trained
                EDGEIST_RETURN_IF_ERROR(coordinator_object_.init(*cluster->transport, runtime, weights, node_config_, scratch, nullptr));
                EDGEIST_RETURN_IF_ERROR(coordinator_object_.start_session());
                coordinator_ = &coordinator_object_;
            } else {
                EDGEIST_RETURN_IF_ERROR(runtime.init(view, storage, scratch, case_.config));
            }
            runtime_ = &runtime;
            status("%s: %lu Schritte, %lu+%lu Proben", cluster != nullptr ? "Verteilt" : "Lokal", static_cast<unsigned long>(case_.recipe.steps),
                static_cast<unsigned long>(case_.dataset.count(Split::Train)), static_cast<unsigned long>(case_.dataset.count(Split::Eval)));

            // --- Evaluate, train, evaluate ---------------------------------------------------------
            summary_.eval_count = case_.dataset.count(Split::Eval);
            EDGEIST_RETURN_IF_ERROR(evaluate("before", summary_.correct_before));
#if EDGEIST_ENABLE_TRAINING
            EDGEIST_RETURN_IF_ERROR(train());
            EDGEIST_RETURN_IF_ERROR(evaluate("after", summary_.correct_after));
            summary_.trained = true;
            if (coordinator_ != nullptr && coordinator_->holds_partition_image()) {
                // This node holds the parameters of its own layers only: the others are read from
                // the nodes that trained them, piece by piece, as the log needs them.
                EDGEIST_RETURN_IF_ERROR(log_parameters([this](std::size_t offset, ByteSpan out) noexcept { return coordinator_->read_trainable(offset, out); },
                    true));
            } else {
                if (coordinator_ != nullptr) {
                    // The trained parameters of the workers into this node's complete image, for the log.
                    EDGEIST_RETURN_IF_ERROR(coordinator_->sync_weights());
                }
                EDGEIST_RETURN_IF_ERROR(log_parameters([weights](std::size_t offset, ByteSpan out) noexcept {
                    if (offset > weights.size() || out.size() > weights.size() - offset) {
                        return make_status(ErrorCode::OutOfBounds, "a parameter block lies outside of the trainable image");
                    }
                    if (!out.empty()) {
                        std::memcpy(out.data(), weights.data() + offset, out.size());
                    }
                    return Status::success();
                },
                    false));
            }
#else
            log_.begin("training").text("status", "compiled_out").end();
#endif
            if (coordinator_ != nullptr) {
                EDGEIST_RETURN_IF_ERROR(coordinator_->end_session());
                coordinator_ = nullptr;
            }
            summary_.arena_peak_bytes = scratch.peak() + sample_bytes;
            log_.begin("arena").number("peak", summary_.arena_peak_bytes).number("capacity", workspace_.arena.size()).end();
            runtime_ = nullptr;
            return Status::success();
        }

    private:
        // Takes an aligned float buffer from the front of `arena`.
        [[nodiscard]] static auto carve(ByteSpan& arena, std::size_t elements, Span<float>& out) noexcept -> Status
        {
            const auto address = reinterpret_cast<std::uintptr_t>(arena.data());
            const std::size_t padding = (kSampleAlignment - address % kSampleAlignment) % kSampleAlignment;
            const std::size_t bytes = sample_buffer_bytes(elements);
            if (arena.data() == nullptr || arena.size() < padding + bytes) {
                return make_status(ErrorCode::OutOfMemory, "the arena is too small for the sample buffers");
            }
            out = Span<float>(reinterpret_cast<float*>(arena.data() + padding), elements);
            arena = arena.subspan(padding + bytes, arena.size());
            return Status::success();
        }

        [[nodiscard]] auto check_cluster(const ClusterRun& cluster) const noexcept -> Status
        {
            if (cluster.transport == nullptr || cluster.partitions.empty() || cluster.partitions.size() != cluster.transport->node_count()
                || cluster.transport->self() != 0U) {
                return make_status(ErrorCode::InvalidArgument, "a distributed run needs node 0 of a transport and one partition per node");
            }
            if (case_.quantised) {
                return make_status(ErrorCode::InvalidArgument, "a distributed run takes fp32 cases (the coordinator has no 8-bit calls)");
            }
            return Status::success();
        }

        // One line for the status display (RunOptions::status), printf-style.
        auto status(const char* format, ...) noexcept -> void
        {
            if (options_.status == nullptr) {
                return;
            }
            char text[96];
            va_list arguments;
            va_start(arguments, format);
            std::vsnprintf(text, sizeof(text), format, arguments);
            va_end(arguments);
            options_.status(options_.status_context, text);
        }

        // The calls that compute: the local runtime, or the cluster through its coordinator.
        [[nodiscard]] auto run_inference(Span<float> output) noexcept -> Status
        {
            if (coordinator_ != nullptr) {
                return coordinator_->inference(ConstSpan<float>(input_.data(), input_.size()), output);
            }
            if (case_.quantised) {
                return runtime_->inference_u8(pixels_, output);
            }
            return runtime_->inference(ConstSpan<float>(input_.data(), input_.size()), output);
        }

        [[nodiscard]] auto now() const noexcept -> std::uint64_t
        {
            return options_.clock != nullptr ? options_.clock(options_.clock_context) : 0U;
        }

        // `micros` is the time spent in the calls of the runtime, without loading samples and logging.
        auto log_time(std::string_view phase, std::uint64_t samples, std::uint64_t micros) noexcept -> void
        {
            if (options_.clock != nullptr) {
                log_.begin("time").text("phase", phase).number("samples", samples).number("micros", micros).end();
            }
        }

        auto log_configuration(const Requirements& requirements) noexcept -> void
        {
            const auto& recipe = case_.recipe;
            const auto& dataset = case_.dataset;
            log_.begin("recipe")
                .text("mode", mode_name(recipe.mode))
                .text("loss", loss_name(recipe.loss))
                .text("optimizer", optimizer_name(recipe.optimizer))
                .number("micro_batch_size", recipe.micro_batch_size)
                .number("steps", recipe.steps)
                .number("bptt_window", recipe.bptt_window)
                .text("state_mode", "reset_per_call")
                .text("inference_data_type", numeric_data_type_name(recipe.inference_data_type))
                .text("training_data_type", numeric_data_type_name(recipe.training_data_type))
                .number("train_count", recipe.train_count)
                .hex32("crc", recipe.crc)
                .end();
            log_.begin("rates")
                .real("learning_rate", recipe.learning_rate)
                .real("momentum", recipe.momentum)
                .real("gradient_clip_norm", recipe.gradient_clip_norm)
                .end();
            log_.begin("adam").real("beta1", recipe.beta1).real("beta2", recipe.beta2).real("epsilon", recipe.epsilon).end();
            if (case_.quantised) {
                // What an int8 training depends on beside the scales in the model image, which
                // the fingerprint of the model covers.
                log_.begin("quantization")
                    .real("input_scale", case_.info.input_scale)
                    .integer("input_zero_point", case_.info.input_zero_point)
                    .real("gradient_scale", case_.config.quantization.gradient_scale)
                    .end();
            }
            // The complete model: with a partition image, what its descriptor says about the
            // complete images it was cut from (doc/file_format.md, section 3.3), so that the log
            // names the case as a single device does.
            const auto& image = case_.info.partition_image;
            log_.begin("model")
                .number("layers", case_.info.layers.size())
                .number("model_bytes", image.complete_model_bytes)
                .number("trainable_bytes", image.complete_trainable_bytes)
                .number("inputs", case_.inputs)
                .number("outputs", case_.outputs)
                .hex32("fingerprint", complete_model_fingerprint(case_.info, files_.model))
                .hex32("trainable_crc", image.partial ? image.complete_trainable_crc : crc32(files_.trainable))
                .end();
            if (image.partial) {
                // What this node holds itself.
                log_.begin("partition_image")
                    .number("first", image.first_layer)
                    .number("last", image.last_layer)
                    .number("model_bytes", files_.model.size())
                    .number("trainable_bytes", files_.trainable.size())
                    .number("trainable_offset", image.trainable_offset)
                    .hex32("crc", crc32(files_.model))
                    .end();
            }
            for (std::size_t i = 0; i < case_.info.layers.size(); ++i) {
                if (training_mode_trains_layer(case_.info, case_.recipe_config, i)) {
                    const auto& layer = case_.info.layers[i];
                    log_.begin("trained")
                        .number("layer", i)
                        .text("kind", layer_name(layer.id))
                        .number("weights", layer.weights_trainable)
                        .number("bias", layer.bias_trainable)
                        .end();
                }
            }
            log_.begin("dataset")
                .number("classes", dataset.classes())
                .dimensions("dims", dataset.dims()[0], dataset.dims()[1], dataset.dims()[2])
                .text("encoding", dataset.encoding() == SampleEncoding::U8 ? "u8" : "float32")
                .real("scale", dataset.scale())
                .number("train", dataset.count(Split::Train))
                .number("eval", dataset.count(Split::Eval))
                .hex32("crc", dataset.crc())
                .end();
            const auto& memory = requirements.memory;
            log_.begin("memory")
                .number("model_flash", memory.model_flash_bytes)
                .number("trainable", memory.trainable_storage_bytes)
                .number("trainable_sram", memory.trainable_sram_bytes)
                .number("persistent", memory.persistent_sram_bytes)
                .number("activations", memory.activation_scratch_bytes)
                .number("gradients", memory.gradient_bytes)
                .number("optimizer", memory.optimizer_state_bytes)
                .number("temporaries", memory.temporary_bytes)
                .number("activation_hold", memory.activation_hold_bytes)
                .number("gradient_hold", memory.gradient_hold_bytes)
                .number("peak", memory.total_peak_sram_bytes)
                .end();
            // Parts of the plan that only models with LSTM or GRU layers have: the state is
            // also counted in "persistent" above, the cache in "peak".
            log_.begin("memory_recurrent").number("state", memory.recurrent_state_bytes).number("bptt_cache", memory.bptt_cache_bytes).end();
            log_.begin("needs")
                .number("arena", requirements.arena_bytes)
                .number("sample_buffers", requirements.sample_buffer_bytes)
                .number("weights", requirements.weights_bytes)
                .number("flash", requirements.flash_bytes)
                .number("arena_capacity", workspace_.arena.size())
                .end();
        }

        // The sample for the next call of the runtime: converted to float32 in the input
        // buffer, or, in an int8 case, the stored bytes where they are (flash on a board).
        [[nodiscard]] auto load_sample(Split split, std::uint32_t index, std::uint32_t& label) noexcept -> Status
        {
            if (case_.quantised) {
                return case_.dataset.pixels(split, index, pixels_, label);
            }
            return case_.dataset.load(split, index, input_, label);
        }

        auto set_target(std::uint32_t label) noexcept -> void
        {
            std::fill(target_.begin(), target_.end(), 0.0F);
            target_[label] = 1.0F;
        }

        // Inference over the evaluation split: outputs of every sample, accuracy, mean loss.
        [[nodiscard]] auto evaluate(std::string_view phase, std::uint32_t& correct) noexcept -> Status
        {
            const auto count = case_.dataset.count(Split::Eval);
            const ConstSpan<float> output(output_.data(), output_.size());
            correct = 0;
            float loss_sum = 0.0F;
            std::uint64_t micros = 0;
            for (std::uint32_t index = 0; index < count; ++index) {
                std::uint32_t label = 0;
                EDGEIST_RETURN_IF_ERROR(load_sample(Split::Eval, index, label));
                const auto started = now();
                EDGEIST_RETURN_IF_ERROR(run_inference(output_));
                micros += now() - started;
                const auto predicted = argmax(output);
                correct += predicted == label ? 1U : 0U;
                set_target(label);
                float loss = 0.0F;
                EDGEIST_RETURN_IF_ERROR(losses::value(case_.config.loss, output, ConstSpan<float>(target_.data(), target_.size()), loss));
                loss_sum += loss;
                if (options_.log_outputs) {
                    for (std::size_t offset = 0; offset < output.size(); offset += kFloatsPerLine) {
                        log_.begin("out")
                            .text("phase", phase)
                            .number("index", index)
                            .number("label", label)
                            .number("predicted", predicted)
                            .number("offset", offset)
                            .float_list("bits", output.subspan(offset, kFloatsPerLine))
                            .end();
                    }
                }
            }
            log_time(phase == "before" ? "eval_before" : "eval_after", count, micros);
            const float mean_loss = count != 0U ? loss_sum / static_cast<float>(count) : 0.0F;
            log_.begin("eval").text("phase", phase).number("correct", correct).number("total", count).real("loss", mean_loss).end();
            char loss_text[16];
            format_fixed3(loss_text, sizeof(loss_text), mean_loss);
            status("%s: %lu/%lu richtig, Verlust %s", phase == "before" ? "Vorher" : "Nachher", static_cast<unsigned long>(correct),
                static_cast<unsigned long>(count), loss_text);
            return Status::success();
        }

#if EDGEIST_ENABLE_TRAINING
        // The recipe: `steps` optimizer steps of `micro_batch_size` samples each, in the stored order.
        [[nodiscard]] auto train() noexcept -> Status
        {
            const auto& recipe = case_.recipe;
            const ConstSpan<float> target(target_.data(), target_.size());
            std::uint64_t micros = 0;
            std::uint32_t position = 0;
            for (std::uint32_t step = 0; step < recipe.steps; ++step) {
                float loss_sum = 0.0F;
                EDGEIST_RETURN_IF_ERROR(coordinator_ != nullptr ? coordinator_->begin_micro_batch() : runtime_->begin_micro_batch());
                for (std::uint32_t slot = 0; slot < recipe.micro_batch_size; ++slot, ++position) {
                    std::uint32_t label = 0;
                    EDGEIST_RETURN_IF_ERROR(load_sample(Split::Train, recipe.order(position), label));
                    set_target(label);
                    float loss = 0.0F;
                    const auto started = now();
                    if (coordinator_ != nullptr) {
                        EDGEIST_RETURN_IF_ERROR(coordinator_->train_sample(ConstSpan<float>(input_.data(), input_.size()), target, &loss));
                    } else if (case_.quantised) {
                        EDGEIST_RETURN_IF_ERROR(runtime_->train_sample_u8(pixels_, target, &loss));
                    } else {
                        EDGEIST_RETURN_IF_ERROR(runtime_->train_sample(ConstSpan<float>(input_.data(), input_.size()), target, &loss));
                    }
                    micros += now() - started;
                    loss_sum += loss;
                }
                const auto started = now();
                EDGEIST_RETURN_IF_ERROR(coordinator_ != nullptr ? coordinator_->apply_updates(recipe.micro_batch_size) : runtime_->apply_updates(recipe.micro_batch_size));
                micros += now() - started;
                const float step_loss = loss_sum / static_cast<float>(recipe.micro_batch_size);
                log_.begin("step").number("index", step).real("loss", step_loss).end();
                const std::uint32_t every = recipe.steps >= 10U ? recipe.steps / 5U : 1U;
                if ((step + 1U) % every == 0U || step + 1U == recipe.steps) {
                    char loss_text[16];
                    format_fixed3(loss_text, sizeof(loss_text), step_loss);
                    status("Schritt %lu/%lu: Verlust %s", static_cast<unsigned long>(step + 1U), static_cast<unsigned long>(recipe.steps), loss_text);
                }
                if (step == 0U) {
                    summary_.first_step_loss = step_loss;
                }
                summary_.last_step_loss = step_loss;
                summary_.steps = step + 1U;
            }
            log_time("train", position, micros);
            return Status::success();
        }

        // The parameter blocks of the trained layers, weights block then bias block, as stored,
        // and the checksum of the complete trainable image. `read(offset, out)` copies bytes
        // [offset, offset + out.size()) of the complete trainable image: from this device's
        // image, or (`by_windows`) from the nodes of the cluster that trained them; a range it is
        // then asked for never crosses from one node's window into the next (trainable_window()).
        template <typename Read>
        [[nodiscard]] auto log_parameters(Read&& read, bool by_windows) noexcept -> Status
        {
            std::byte piece[kParameterPieceBytes];
            for (std::size_t i = 0; i < case_.info.layers.size(); ++i) {
                if (!training_mode_trains_layer(case_.info, case_.recipe_config, i)) {
                    continue;
                }
                const auto& layer = case_.info.layers[i];
                // The blocks as they are stored: float32, or int8 weights (of a quantised
                // layer, one byte each) with a float32 bias.
                const bool int8_weights = layer.data_encoding == DataEncodingId::Int8;
                if ((!int8_weights && layer.data_encoding != DataEncodingId::Float32) || layer.bias_encoding != DataEncodingId::Float32) {
                    return make_status(ErrorCode::UnsupportedDataEncoding, "the parameters of a trained layer are neither float32 nor int8 weights with a float32 bias");
                }
                const std::size_t weight_bytes = static_cast<std::size_t>(layer.weights_trainable) * data_encoding_bytes(layer.data_encoding);
                const std::size_t bias_bytes = static_cast<std::size_t>(layer.bias_trainable) * data_encoding_bytes(layer.bias_encoding);
                const std::size_t starts[] = { layer.offsets.weightsTrainableOffset, layer.offsets.biasTrainableOffset };
                const std::size_t sizes[] = { weight_bytes, bias_bytes };
                log_.begin("params")
                    .number("layer", i)
                    .text("kind", layer_name(layer.id))
                    .number("weights", layer.weights_trainable)
                    .number("bias", layer.bias_trainable)
                    .number("bytes", weight_bytes + bias_bytes)
                    .text("encoding", int8_weights ? "int8" : "float32")
                    .text("bias_encoding", "float32")
                    .end();
                std::uint32_t crc = 0;
                std::size_t offset = 0;
                for (std::size_t block = 0; block < 2U; ++block) {
                    for (std::size_t done = 0; done < sizes[block];) {
                        const std::size_t count = std::min(sizeof(piece), sizes[block] - done);
                        const ByteSpan bytes(piece, count);
                        EDGEIST_RETURN_IF_ERROR(read(starts[block] + done, bytes));
                        const ConstByteSpan values(piece, count);
                        crc = crc32(values, crc);
                        if (options_.log_parameters) {
                            for (std::size_t at = 0; at < count; at += kHexBytesPerLine) {
                                log_.begin("p").number("layer", i).number("offset", offset + at).hex_bytes("hex", values.subspan(at, kHexBytesPerLine)).end();
                            }
                        }
                        offset += count;
                        done += count;
                    }
                }
                log_.begin("params_end").number("layer", i).hex32("crc", crc).end();
            }
            // The complete trainable image: window by window, one node after the other, when it
            // is read from the nodes of a cluster, else as one range.
            const auto& info = case_.info;
            const ClusterRun* cluster = by_windows ? options_.cluster : nullptr;
            const std::size_t windows = cluster != nullptr ? cluster->partitions.size() : 1U;
            std::uint32_t crc = 0;
            for (std::size_t node = 0; node < windows; ++node) {
                std::size_t window = 0;
                std::size_t window_bytes = info.partition_image.complete_trainable_bytes;
                if (cluster != nullptr) {
                    const auto& partition = cluster->partitions[node];
                    const std::size_t last = partition.last_layer == kPartitionEnd ? info.layers.size() : partition.last_layer;
                    EDGEIST_RETURN_IF_ERROR(trainable_window(info, partition.first_layer, last, window, window_bytes));
                }
                for (std::size_t done = 0; done < window_bytes;) {
                    const std::size_t count = std::min(sizeof(piece), window_bytes - done);
                    EDGEIST_RETURN_IF_ERROR(read(window + done, ByteSpan(piece, count)));
                    crc = crc32(ConstByteSpan(piece, count), crc);
                    done += count;
                }
            }
            log_.begin("trainable").hex32("crc", crc).end();
            return Status::success();
        }
#endif

        const CaseFiles& files_;
        const Workspace& workspace_;
        const RunOptions& options_;
        LineWriter& log_;
        RunSummary& summary_;
        ParsedCase case_ {};
        ModelRuntime* runtime_ { nullptr };
        distributed::Coordinator* coordinator_ { nullptr }; // distributed run: computes instead of runtime_
        distributed::Coordinator coordinator_object_ {};
        distributed::NodeConfig node_config_ {};
        Span<float> input_ {}; // empty in an int8 case
        ConstSpan<std::uint8_t> pixels_ {}; // the current sample of an int8 case
        Span<float> output_ {};
        Span<float> target_ {};
    };

} // namespace

auto case_requirements(const CaseFiles& files, Requirements& out) -> Status
{
    ParsedCase parsed;
    EDGEIST_RETURN_IF_ERROR(parse_case(files, parsed));
    return fill_requirements(files, parsed, out);
}

auto node_requirements(const CaseFiles& files, ConstSpan<PartitionConfig> partitions, std::size_t node, Requirements& out) -> Status
{
    if (node >= partitions.size()) {
        return make_status(ErrorCode::InvalidArgument, "the node is not in the partition table");
    }
    ParsedCase parsed;
    EDGEIST_RETURN_IF_ERROR(parse_model_and_recipe(files, parsed));
    EDGEIST_RETURN_IF_ERROR(fill_requirements(files, parsed, out, &partitions[node]));
    if (node != 0U) {
        // A worker carves no sample buffers.
        out.arena_bytes -= out.sample_buffer_bytes;
        out.sample_buffer_bytes = 0;
    }
    std::size_t protocol = 0;
    EDGEIST_RETURN_IF_ERROR(distributed::Node::arena_bytes(parsed.info, partitions, static_cast<distributed::NodeIndex>(node), protocol));
    out.arena_bytes += protocol;
    const auto& partition = partitions[node];
    const std::size_t last = partition.last_layer == kPartitionEnd ? parsed.info.layers.size() : partition.last_layer;
    std::size_t window = 0;
    return trainable_window(parsed.info, partition.first_layer, last, window, out.weights_bytes);
}

auto run_case(const CaseFiles& files, const Workspace& workspace, LineSink& sink, const RunOptions& options, RunSummary* summary) -> Status
{
    if (workspace.line.data() == nullptr || workspace.line.size() < kMinLineChars) {
        return make_status(ErrorCode::BufferTooSmall, "the line buffer must hold at least kMinLineChars characters");
    }
    LineWriter log(workspace.line, sink);
    RunSummary local;
    RunSummary& result = summary != nullptr ? *summary : local;
    result = RunSummary {};
    Run run(files, workspace, options, log, result);
    auto status = run.execute();
    if (status.ok() && log.overflowed()) {
        status = make_status(ErrorCode::BufferTooSmall, "a log line did not fit into the line buffer");
    }
    if (!status.ok()) {
        log.begin("error").text("code", to_string(status.code)).text("message", status.message).end();
    }
    const auto lines = log.lines();
    const auto crc = log.crc();
    log.begin("end").text("status", status.ok() ? "ok" : "failed").number("lines", lines).hex32("crc", crc).end();
    return status;
}

auto CaseWorker::init(const CaseFiles& files, const Workspace& workspace, distributed::Transport& transport, ConstSpan<PartitionConfig> partitions,
    std::uint32_t io_timeout_ms) -> Status
{
    // The parsed case holds a copy of the layer table (ModelInfo::layers, one LayerInfo per
    // layer on the heap) and goes out of scope before the runtime makes its own: a board with
    // a small heap holds one copy at a time (MobileNetV3-Small has 80 layers, about 14 KB on a
    // 32-bit core; the MCBSTM32F200 has about 43 KB of heap).
    {
        ParsedCase parsed;
        EDGEIST_RETURN_IF_ERROR(parse_model_and_recipe(files, parsed));
        if (parsed.quantised) {
            return make_status(ErrorCode::InvalidArgument, "a distributed run takes fp32 cases (the coordinator has no 8-bit calls)");
        }
        config_ = parsed.config;
    }
    const auto self = transport.self();
    if (self == 0U || partitions.size() != transport.node_count() || self >= partitions.size()) {
        return make_status(ErrorCode::InvalidArgument, "a worker is node 1, 2, ... of a transport with one partition per node");
    }
    if (workspace.weights.size() < files.trainable.size()) {
        return make_status(ErrorCode::BufferTooSmall, "the buffer for the working copy of the weights is smaller than the trainable image");
    }
    partition_ = partitions[self];
    // The trainable image of this node: the complete one, or with a partition image the window
    // of its layers (doc/file_format.md, section 3.3), which may be empty.
    const ByteSpan weights = workspace.weights.subspan(0U, files.trainable.size());
    if (!weights.empty()) {
        std::memcpy(weights.data(), files.trainable.data(), weights.size());
    }
    arena_.emplace(workspace.arena);
    storage_.emplace(weights);
    EDGEIST_RETURN_IF_ERROR(runtime_.init(ModelView { files.model, ConstByteSpan(weights.data(), weights.size()) }, *storage_, *arena_, config_, partition_));
    node_config_.partitions = partitions;
    node_config_.io_timeout_ms = io_timeout_ms;
    node_config_.sync_full_image = false;
    return worker_.init(transport, runtime_, weights, node_config_, *arena_, nullptr);
}

auto CaseWorker::serve(std::uint32_t idle_timeout_ms) -> Status
{
    return worker_.serve(idle_timeout_ms);
}

} // namespace edgeist::train_compare
