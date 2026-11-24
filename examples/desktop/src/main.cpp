// edgeist-desktop: model validation, memory report, and end-to-end MNIST
// training/evaluation on the host.
//
// Without dataset arguments (or with --validate-only) the program validates the
// model and prints the memory report, exactly as it did before the training
// options were added.

#include "edgeist/edgeist.hpp"
#include "mnist_dataset.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef EDGEIST_DESKTOP_VERSION
#define EDGEIST_DESKTOP_VERSION "unknown"
#endif

namespace {

using edgeist::desktop::MnistDataset;

struct Options {
    std::string model_path;
    std::string trainable_path;
    std::string train_images;
    std::string test_images;
    std::string save_trainable;
    std::string checkpoint_dir;
    bool validate_only { false };
    bool legacy_train_flag { false };
    bool mode_given { false };
    bool restore_factory { false };
    edgeist::RuntimeMode mode { edgeist::RuntimeMode::FullTraining };
    std::uint32_t frozen_prefix { 0 };
    std::uint32_t epochs { 1 };
    std::uint32_t batch_size { 64 };
    float learning_rate { 0.001F };
    edgeist::OptimizerKind optimizer { edgeist::OptimizerKind::Sgd };
    edgeist::LossKind loss { edgeist::LossKind::CrossEntropy };
    edgeist::NumericDataType inference_type { edgeist::NumericDataType::Float32 };
    edgeist::NumericDataType training_type { edgeist::NumericDataType::Float32 };
    double min_accuracy { -1.0 };
};

auto load_file(const std::string& path) -> std::vector<std::byte>
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open file: " + path);
    }
    in.seekg(0, std::ios::end);
    const auto size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::byte> data(static_cast<std::size_t>(size));
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
    if (!in) {
        throw std::runtime_error("failed to read file: " + path);
    }
    return data;
}

void save_file(const std::string& path, edgeist::ConstByteSpan data)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!out) {
        throw std::runtime_error("failed to write file: " + path);
    }
}

void print_usage(const char* executable)
{
    std::cout << "Usage: " << executable << " --model model.nmcf --trainable model_trainable.bin [options]\n"
              << "\n"
              << "Without --train-images/--test-images the model is validated and the memory report is printed.\n"
              << "\n"
              << "Paths:\n"
              << "  --model, -m <file>               NMCF fixed image\n"
              << "  --trainable, -t <file>           Trainable image (factory weights)\n"
              << "  --train-images <file>            Packed training set (784 float32 + 1 label byte per record)\n"
              << "  --test-images <file>             Packed test set, evaluated before training and after every epoch\n"
              << "Training:\n"
              << "  --epochs <n>                     Number of passes over the training set (default 1)\n"
              << "  --batch-size <n>                 Micro-batch size; gradients are accumulated per sample (default 64)\n"
              << "  --learning-rate <f>              Learning rate (default 0.001)\n"
              << "  --optimizer sgd|momentum|adam    Optimizer (default sgd)\n"
              << "  --mode full|last-layer|frozen:<n>  Training strategy (default full); frozen:<n> freezes the first n layers\n"
              << "  --loss cross-entropy|softmax-cross-entropy|mse|sigmoid-bce  Loss (default cross-entropy)\n"
              << "  --train                          Same as --mode last-layer (kept for compatibility)\n"
              << "Data types:\n"
              << "  --inference-type int8|fp16|fp32  Inference dtype; must match exported parameter encoding\n"
              << "  --training-type int8|fp16|fp32   Training dtype; must match exported trainable parameter encoding\n"
              << "Output:\n"
              << "  --save-trainable <file>          Write the trained trainable image\n"
              << "  --checkpoint-dir <dir>           Keep A/B checkpoints in <dir>/checkpoint_flash.bin (simulated flash):\n"
              << "                                   start from the newest checkpoint, commit after training\n"
              << "  --restore-factory                With --checkpoint-dir: start from the factory weights instead\n"
              << "  --min-accuracy <percent>         Exit with status 3 if the final test accuracy is lower\n"
              << "Other:\n"
              << "  --validate-only                  Only validate the model and print the memory report\n"
              << "  --version, -V                    Show the version\n"
              << "  --help, -h                       Show this help\n";
}

bool parse_type_argument(const std::string& value, edgeist::NumericDataType& out)
{
    const auto status = edgeist::parse_numeric_data_type(value, out);
    if (!status.ok()) {
        std::cerr << "invalid data type '" << value << "': " << status.message << "\n";
        return false;
    }
    return true;
}

bool parse_unsigned(const std::string& text, std::uint32_t minimum, std::uint32_t& out)
{
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        return false;
    }
    char* end = nullptr;
    const auto value = std::strtoull(text.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || value < minimum || value > std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    out = static_cast<std::uint32_t>(value);
    return true;
}

bool parse_real(const std::string& text, double& out)
{
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    out = std::strtod(text.c_str(), &end);
    return end != nullptr && *end == '\0';
}

bool parse_mode(const std::string& text, Options& options)
{
    if (text == "full") {
        options.mode = edgeist::RuntimeMode::FullTraining;
        return true;
    }
    if (text == "last-layer") {
        options.mode = edgeist::RuntimeMode::LastLayerTraining;
        return true;
    }
    const std::string prefix = "frozen:";
    if (text.rfind(prefix, 0) == 0) {
        options.mode = edgeist::RuntimeMode::FrozenLayerTraining;
        return parse_unsigned(text.substr(prefix.size()), 0U, options.frozen_prefix);
    }
    return false;
}

bool parse_optimizer(const std::string& text, edgeist::OptimizerKind& out)
{
    if (text == "sgd") {
        out = edgeist::OptimizerKind::Sgd;
    } else if (text == "momentum") {
        out = edgeist::OptimizerKind::Momentum;
    } else if (text == "adam") {
        out = edgeist::OptimizerKind::Adam;
    } else {
        return false;
    }
    return true;
}

// Returns 0 to continue, otherwise the process exit code + 1 (so that "exit 0" can be signalled).
int parse_arguments(int argc, char** argv, Options& options)
{
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        auto invalid = [&](const char* what) {
            std::cerr << "invalid value for " << arg << ": " << what << "\n";
            return 3;
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 1;
        }
        if (arg == "--version" || arg == "-V") {
            std::cout << "edgeist-desktop version " << EDGEIST_DESKTOP_VERSION << "\n";
            return 1;
        }
        if ((arg == "--model" || arg == "-m") && has_value) {
            options.model_path = argv[++i];
        } else if ((arg == "--trainable" || arg == "-t") && has_value) {
            options.trainable_path = argv[++i];
        } else if (arg == "--train-images" && has_value) {
            options.train_images = argv[++i];
        } else if (arg == "--test-images" && has_value) {
            options.test_images = argv[++i];
        } else if (arg == "--save-trainable" && has_value) {
            options.save_trainable = argv[++i];
        } else if (arg == "--checkpoint-dir" && has_value) {
            options.checkpoint_dir = argv[++i];
        } else if (arg == "--restore-factory") {
            options.restore_factory = true;
        } else if (arg == "--validate-only") {
            options.validate_only = true;
        } else if (arg == "--train") {
            options.legacy_train_flag = true;
        } else if (arg == "--epochs" && has_value) {
            if (!parse_unsigned(argv[++i], 1U, options.epochs)) {
                return invalid("expected an integer >= 1");
            }
        } else if (arg == "--batch-size" && has_value) {
            if (!parse_unsigned(argv[++i], 1U, options.batch_size)) {
                return invalid("expected an integer >= 1");
            }
        } else if (arg == "--learning-rate" && has_value) {
            double value = 0.0;
            if (!parse_real(argv[++i], value) || !(value > 0.0)) {
                return invalid("expected a number > 0");
            }
            options.learning_rate = static_cast<float>(value);
        } else if (arg == "--optimizer" && has_value) {
            if (!parse_optimizer(argv[++i], options.optimizer)) {
                return invalid("expected sgd, momentum or adam");
            }
        } else if (arg == "--mode" && has_value) {
            options.mode_given = true;
            if (!parse_mode(argv[++i], options)) {
                return invalid("expected full, last-layer or frozen:<n>");
            }
        } else if (arg == "--loss" && has_value) {
            const auto status = edgeist::parse_loss_kind(argv[++i], options.loss);
            if (!status.ok()) {
                return invalid(status.message.data());
            }
        } else if (arg == "--min-accuracy" && has_value) {
            if (!parse_real(argv[++i], options.min_accuracy) || options.min_accuracy < 0.0 || options.min_accuracy > 100.0) {
                return invalid("expected a percentage between 0 and 100");
            }
        } else if (arg == "--inference-type" && has_value) {
            if (!parse_type_argument(argv[++i], options.inference_type)) {
                return 3;
            }
        } else if (arg == "--training-type" && has_value) {
            if (!parse_type_argument(argv[++i], options.training_type)) {
                return 3;
            }
        } else {
            std::cerr << "unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 3;
        }
    }
    return 0;
}

auto make_config(const Options& options, bool training) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    if (options.mode_given) {
        config.mode = options.mode;
    } else if (options.legacy_train_flag) {
        config.mode = edgeist::RuntimeMode::LastLayerTraining;
    } else {
        config.mode = training ? edgeist::RuntimeMode::FullTraining : edgeist::RuntimeMode::InferenceOnly;
    }
    config.frozen_prefix_layers = options.frozen_prefix;
    config.optimizer = options.optimizer;
    config.loss = options.loss;
    config.learning_rate = options.learning_rate;
    config.micro_batch_size = options.batch_size;
    config.inference_data_type = options.inference_type;
    config.training_data_type = options.training_type;
    return config;
}

[[noreturn]] void fail(const std::string& what, edgeist::Status status)
{
    throw std::runtime_error(what + ": " + std::string(edgeist::to_string(status.code)) + ": " + std::string(status.message));
}

void check(edgeist::Status status, const std::string& what)
{
    if (!status.ok()) {
        fail(what, status);
    }
}

auto load_dataset(const std::string& path, std::size_t classes) -> MnistDataset
{
    MnistDataset dataset;
    std::string error;
    const auto status = dataset.load(path, error);
    if (!status.ok()) {
        throw std::runtime_error(error);
    }
    for (std::size_t i = 0; i < dataset.size(); ++i) {
        if (dataset.label(i) >= classes) {
            throw std::runtime_error("record " + std::to_string(i) + " of " + path + " has label " + std::to_string(dataset.label(i))
                + ", but the model has only " + std::to_string(classes) + " outputs");
        }
    }
    return dataset;
}

struct Evaluation {
    double accuracy { 0.0 };
    double mean_loss { 0.0 };
};

auto evaluate(edgeist::ModelRuntime& runtime, const MnistDataset& dataset, edgeist::LossKind loss_kind, std::size_t classes,
    const std::string& label) -> Evaluation
{
    std::vector<float> output(classes, 0.0F);
    std::vector<float> target(classes, 0.0F);
    std::size_t correct = 0;
    double total_loss = 0.0;
    for (std::size_t i = 0; i < dataset.size(); ++i) {
        check(runtime.inference(dataset.image(i), edgeist::Span<float>(output.data(), output.size())), "inference failed");
        const auto predicted = static_cast<std::size_t>(std::max_element(output.begin(), output.end()) - output.begin());
        correct += predicted == dataset.label(i) ? 1U : 0U;
        target[dataset.label(i)] = 1.0F;
        float loss = 0.0F;
        check(edgeist::losses::value(loss_kind, edgeist::ConstSpan<float>(output.data(), output.size()),
            edgeist::ConstSpan<float>(target.data(), target.size()), loss), "loss evaluation failed");
        target[dataset.label(i)] = 0.0F;
        total_loss += static_cast<double>(loss);
    }
    Evaluation result;
    result.accuracy = 100.0 * static_cast<double>(correct) / static_cast<double>(dataset.size());
    result.mean_loss = total_loss / static_cast<double>(dataset.size());
    std::cout << "Accuracy " << label << ": " << result.accuracy << "%\n"
              << "Loss " << label << ": " << result.mean_loss << "\n";
    return result;
}

auto seconds_since(std::chrono::steady_clock::time_point start) -> double
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

auto source_name(edgeist::CheckpointSource source) -> const char*
{
    switch (source) {
    case edgeist::CheckpointSource::SlotA:
        return "slot A";
    case edgeist::CheckpointSource::SlotB:
        return "slot B";
    case edgeist::CheckpointSource::Factory:
        break;
    }
    return "factory image";
}

int validate_only(const Options& options, const edgeist::ModelInfo& info)
{
    edgeist::TrainingConfig config;
    if (options.mode_given) {
        config.mode = options.mode;
    } else {
        config.mode = options.legacy_train_flag ? edgeist::RuntimeMode::LastLayerTraining : edgeist::RuntimeMode::InferenceOnly;
    }
    config.frozen_prefix_layers = options.frozen_prefix;
    config.optimizer = options.optimizer;
    config.learning_rate = options.learning_rate;
    config.inference_data_type = options.inference_type;
    config.training_data_type = options.training_type;
    edgeist::MemoryReport report;
    const auto status = edgeist::MemoryPlanner::estimate(info, config, report);
    if (!status.ok()) {
        std::cerr << "memory planning failed: " << status.message << "\n";
        return 1;
    }

    std::cout << "Model validated successfully.\n"
              << "Layers: " << info.layers.size() << "\n"
              << "Model bytes: " << info.model_bytes << "\n"
              << "Trainable bytes: " << info.trainable_bytes << "\n"
              << "Inference type: " << edgeist::numeric_data_type_name(config.inference_data_type) << "\n"
              << "Training type: " << edgeist::numeric_data_type_name(config.training_data_type) << "\n"
              << "Memory report:\n" << report.to_json() << "\n";
    return 0;
}

int run(const Options& options, const std::vector<std::byte>& model, const std::vector<std::byte>& factory, const edgeist::ModelInfo& info)
{
    const bool training = !options.train_images.empty();
    const auto config = make_config(options, training);
    std::size_t classes = 0;
    std::size_t input_elements = 0;
    check(info.output.elements(classes), "model output shape invalid");
    check(info.input.elements(input_elements), "model input shape invalid");
    if (input_elements != edgeist::desktop::kMnistPixels) {
        throw std::runtime_error("the dataset has " + std::to_string(edgeist::desktop::kMnistPixels) + " values per record, but the model input has "
            + std::to_string(input_elements));
    }

    MnistDataset train_set;
    MnistDataset test_set;
    if (training) {
        train_set = load_dataset(options.train_images, classes);
        std::cout << "Training records: " << train_set.size() << "\n";
    }
    if (!options.test_images.empty()) {
        test_set = load_dataset(options.test_images, classes);
        std::cout << "Test records: " << test_set.size() << "\n";
    }

    // Working copy of the trainable image. Training never modifies the factory image.
    std::vector<std::byte> working = factory;
    const edgeist::ConstByteSpan model_span(model.data(), model.size());
    const edgeist::ConstByteSpan factory_span(factory.data(), factory.size());
    const edgeist::ByteSpan working_span(working.data(), working.size());

    // Optional A/B checkpoints on a simulated flash device that is kept in a file.
    constexpr std::size_t sector_bytes = 8192;
    constexpr std::size_t program_bytes = 16;
    const auto slot_sectors = (working.size() + 2U * edgeist::kCheckpointHeaderBytes + sector_bytes - 1U) / sector_bytes;
    edgeist::SimulatedFlashDriver flash(2U * slot_sectors * sector_bytes, sector_bytes, program_bytes);
    edgeist::CheckpointManager checkpoints(flash, factory_span, edgeist::model_fingerprint(model_span));
    const bool use_checkpoints = !options.checkpoint_dir.empty();
    std::string flash_file;
    if (use_checkpoints) {
        std::filesystem::create_directories(options.checkpoint_dir);
        flash_file = (std::filesystem::path(options.checkpoint_dir) / "checkpoint_flash.bin").string();
        if (std::filesystem::exists(flash_file)) {
            const auto stored = load_file(flash_file);
            const auto status = flash.load_image(edgeist::ConstByteSpan(stored.data(), stored.size()));
            if (!status.ok()) {
                throw std::runtime_error("checkpoint file " + flash_file + " does not belong to this model (size mismatch); remove it to start over");
            }
        }
        check(checkpoints.init(), "checkpoint init failed");
        edgeist::CheckpointInfo loaded;
        if (options.restore_factory) {
            check(checkpoints.restore_factory(working_span), "factory restore failed");
            std::cout << "Checkpoint: factory weights restored (newest stored sequence " << checkpoints.latest().sequence << " ignored)\n";
        } else {
            check(checkpoints.load_latest(working_span, &loaded), "checkpoint load failed");
            std::cout << "Checkpoint: started from " << source_name(loaded.source) << ", sequence " << loaded.sequence << "\n";
        }
    } else if (options.restore_factory) {
        throw std::runtime_error("--restore-factory needs --checkpoint-dir");
    }

    edgeist::MemoryReport report;
    check(edgeist::MemoryPlanner::estimate(info, config, report), "memory planning failed");
    std::vector<std::byte> scratch(2U * report.total_peak_sram_bytes + 64U * 1024U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { working_span };
    edgeist::ModelRuntime runtime;
    check(runtime.init(edgeist::ModelView { model_span, edgeist::ConstByteSpan(working.data(), working.size()) }, storage, arena, config),
        "runtime init failed");

    std::cout << "Layers: " << info.layers.size() << ", trainable bytes: " << info.trainable_bytes << "\n"
              << "Loss: " << edgeist::loss_kind_name(config.loss) << ", inference type: " << edgeist::numeric_data_type_name(config.inference_data_type)
              << ", training type: " << edgeist::numeric_data_type_name(config.training_data_type) << "\n"
              << "Arena peak: " << arena.peak() << " bytes\n";

    Evaluation last_evaluation;
    bool evaluated = false;
    if (test_set.size() != 0U) {
        last_evaluation = evaluate(runtime, test_set, config.loss, classes, "before training");
        evaluated = true;
    }

    if (training) {
        std::cout << "=== Training started ===\n"
                  << "Epochs: " << options.epochs << ", batch size: " << options.batch_size << ", learning rate: " << options.learning_rate << "\n";
        std::vector<float> target(classes, 0.0F);
        const auto training_start = std::chrono::steady_clock::now();
        double evaluation_seconds = 0.0;
        for (std::uint32_t epoch = 0; epoch < options.epochs; ++epoch) {
            std::cout << "Epoch " << epoch + 1U << " started...\n";
            const auto epoch_start = std::chrono::steady_clock::now();
            double loss_sum = 0.0;
            for (std::size_t start = 0; start < train_set.size(); start += options.batch_size) {
                const auto count = std::min<std::size_t>(options.batch_size, train_set.size() - start);
                check(runtime.begin_micro_batch(), "begin_micro_batch failed");
                for (std::size_t i = start; i < start + count; ++i) {
                    target[train_set.label(i)] = 1.0F;
                    float loss = 0.0F;
                    check(runtime.train_sample(train_set.image(i), edgeist::ConstSpan<float>(target.data(), target.size()), &loss),
                        "train_sample failed");
                    target[train_set.label(i)] = 0.0F;
                    loss_sum += static_cast<double>(loss);
                }
                check(runtime.apply_updates(static_cast<std::uint32_t>(count)), "apply_updates failed");
            }
            std::cout << "Epoch " << epoch + 1U << " finished in " << seconds_since(epoch_start) << " seconds, mean training loss "
                      << loss_sum / static_cast<double>(train_set.size()) << "\n";
            if (test_set.size() != 0U) {
                const auto evaluation_start = std::chrono::steady_clock::now();
                last_evaluation = evaluate(runtime, test_set, config.loss, classes, "after epoch " + std::to_string(epoch + 1U));
                evaluation_seconds += seconds_since(evaluation_start);
                evaluated = true;
            }
        }
        std::cout << "Training time: " << seconds_since(training_start) - evaluation_seconds << " seconds for " << options.epochs
                  << " epoch(s), " << runtime.stats().trained_samples << " samples\n";

        if (use_checkpoints) {
            edgeist::CheckpointInfo committed;
            check(checkpoints.commit(edgeist::ConstByteSpan(working.data(), working.size()), &committed), "checkpoint commit failed");
            save_file(flash_file, std::as_const(flash).image());
            std::cout << "Checkpoint: committed sequence " << committed.sequence << " to " << source_name(committed.source) << " in " << flash_file << "\n";
        }
    }

    if (!options.save_trainable.empty()) {
        save_file(options.save_trainable, edgeist::ConstByteSpan(working.data(), working.size()));
        std::cout << "Trainable image written to " << options.save_trainable << "\n";
    }

    if (options.min_accuracy >= 0.0) {
        if (!evaluated) {
            throw std::runtime_error("--min-accuracy needs --test-images");
        }
        if (last_evaluation.accuracy < options.min_accuracy) {
            std::cerr << "final accuracy " << last_evaluation.accuracy << "% is below the required " << options.min_accuracy << "%\n";
            return 3;
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        Options options;
        const int parsed = parse_arguments(argc, argv, options);
        if (parsed != 0) {
            return parsed - 1;
        }

        if (options.model_path.empty() || options.trainable_path.empty()) {
            print_usage(argv[0]);
            return 2;
        }

        auto model = load_file(options.model_path);
        auto trainable = load_file(options.trainable_path);
        edgeist::ModelInfo info;
        auto status = edgeist::validate_model(edgeist::ConstByteSpan(model), edgeist::ConstByteSpan(trainable), &info);
        if (!status.ok()) {
            std::cerr << "model validation failed: " << edgeist::to_string(status.code) << ": " << status.message << "\n";
            return 1;
        }

        if (options.validate_only || (options.train_images.empty() && options.test_images.empty())) {
            return validate_only(options, info);
        }
        return run(options, model, trainable, info);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
