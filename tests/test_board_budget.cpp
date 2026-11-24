// The board budget: flash and RAM of the reference models on the NUCLEO-H563ZI.
//
// doc/memory_budget.md quotes, for every reference model, encoding, placement of the
// parameter blocks and use (inference, head training, training of everything), the bytes
// that the memory planner reports. This test computes all of these numbers and requires the
// document to contain each table row exactly as it is generated here, so the document
// cannot drift from the planner: a change of a number fails the test until the document is
// brought up to date (the test prints the tables; copy them).
//
// It also checks that ModelRuntime::init takes from the arena what the planner announced,
// that the constants of the board used here are those of the firmware (linker script and
// CMake defaults), and it pins the headline numbers that other documents quote in prose.
//
// The reference models (test_support.hpp): MobileNetV1 0.25 for 96 x 96 x 3 and two classes;
// an LSTM and a GRU classifier with I = 9, H = 64, T = 128 and six classes; and the model
// of the default firmware application, examples/mnist_training.
#include "test_support.hpp"

#include <regex>

#ifndef EDGEIST_SOURCE_DIR
#define EDGEIST_SOURCE_DIR "."
#endif

namespace {

using namespace testsupport;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::DataEncodingId;
using edgeist::OptimizerKind;
using edgeist::RuntimeMode;

// --- The board (boards/nucleo-h563zi) ---------------------------------------------------------

constexpr std::size_t kKiB = 1024;
constexpr std::size_t kBoardRamBytes = 640U * kKiB; // RAM region of the linker script
constexpr std::size_t kBoardFirmwareFlashBytes = 1856U * kKiB; // FLASH region: firmware, model image, factory weights, samples
constexpr std::size_t kBoardCheckpointBytes = 128U * kKiB; // CHECKPOINT region: two slots
constexpr std::size_t kBoardSectorBytes = 0x2000;
constexpr std::size_t kBoardProgramBytes = 16; // quad-word
constexpr std::size_t kBoardDefaultArenaBytes = 262144; // EDGEIST_BOARD_ARENA_BYTES

auto read_text(const std::string& path) -> std::string
{
    std::ifstream file(path);
    std::stringstream buffer;
    buffer << file.rdbuf();
    if (!file) {
        fail("file can be read", __FILE__, __LINE__, path);
    }
    return buffer.str();
}

// The largest trainable image that a checkpoint slot of the board holds.
auto board_slot_capacity() -> std::size_t
{
    static const std::vector<std::byte> factory(16);
    edgeist::SimulatedFlashDriver flash(kBoardCheckpointBytes, kBoardSectorBytes, kBoardProgramBytes);
    edgeist::CheckpointManager checkpoints(flash, ConstByteSpan(factory.data(), factory.size()), 0U);
    EXPECT_OK(checkpoints.init());
    return checkpoints.payload_capacity();
}

void test_the_constants_are_those_of_the_firmware()
{
    const auto script = read_text(std::string(EDGEIST_SOURCE_DIR) + "/boards/nucleo-h563zi/startup/STM32H563xx_FLASH.ld");
    const auto region_kib = [&](const char* name) -> std::size_t {
        std::smatch match;
        const std::regex pattern(std::string(name) + R"(\s*\([a-z]+\)\s*:\s*ORIGIN\s*=\s*0x[0-9A-Fa-f]+,\s*LENGTH\s*=\s*([0-9]+)K)");
        if (!std::regex_search(script, match, pattern)) {
            fail("the linker script has the region", __FILE__, __LINE__, name);
            return 0;
        }
        return static_cast<std::size_t>(std::stoul(match[1].str()));
    };
    EXPECT_EQ(region_kib("RAM") * kKiB, kBoardRamBytes);
    EXPECT_EQ(region_kib("FLASH") * kKiB, kBoardFirmwareFlashBytes);
    EXPECT_EQ(region_kib("CHECKPOINT") * kKiB, kBoardCheckpointBytes);
    EXPECT_TRUE(script.find("__edgeist_flash_sector_size = 0x2000;") != std::string::npos);
    const auto cmake = read_text(std::string(EDGEIST_SOURCE_DIR) + "/boards/common/cmake/EdgeistFirmware.cmake");
    // The default application has a fixed arena; the train_compare application sizes its own for the case.
    EXPECT_TRUE(cmake.find("set(_arena_default " + std::to_string(kBoardDefaultArenaBytes) + ")") != std::string::npos);
    // Two slots of eight sectors; a slot holds the image behind 80 bytes of header and commit marker.
    EXPECT_EQ(board_slot_capacity(), 8U * kBoardSectorBytes - 80U);
    EXPECT_EQ(board_slot_capacity(), 65456U);
}

// --- The reference models and their uses -------------------------------------------------------

struct Variant {
    std::string model;
    std::string encoding;
    std::string placement;
    BuiltModel built;
    edgeist::LossKind loss { edgeist::LossKind::SoftmaxCrossEntropy };
    bool recurrent { false };
};

auto load_bytes(const std::string& path) -> std::vector<std::byte>
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::vector<std::byte> bytes;
    if (!file) {
        fail("file can be read", __FILE__, __LINE__, path);
        return bytes;
    }
    bytes.resize(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return bytes;
}

auto variants() -> const std::vector<Variant>&
{
    static const std::vector<Variant> list = [] {
        std::vector<Variant> made;
        const auto placements = { std::pair<const char*, ReferencePlacement> { "frozen", ReferencePlacement::Frozen },
            { "frozen, head trainable", ReferencePlacement::TrainableHead }, { "trainable", ReferencePlacement::Trainable } };
        for (const auto& [encoding_name, encoding] : { std::pair<const char*, DataEncodingId> { "int8", DataEncodingId::Int8 }, { "fp32", DataEncodingId::Float32 } }) {
            for (const auto& [placement_name, placement] : placements) {
                made.push_back({ "MobileNetV1 0.25", encoding_name, placement_name, mobilenet_v1_quarter(encoding, placement) });
            }
        }
        for (const auto& [name, layer] : { std::pair<const char*, LayerSpec> { "LSTM classifier", lstm(9, 64, 128) }, { "GRU classifier", gru(9, 64, 128) } }) {
            for (const auto& [placement_name, placement] : placements) {
                made.push_back({ name, "fp32", placement_name, recurrent_classifier(layer, placement), edgeist::LossKind::SoftmaxCrossEntropy, true });
            }
        }
        // The model of the default firmware application: Linear(784, 10) and Softmax, layout 2.
        Variant mnist { "MNIST example", "fp32", "trainable", {}, edgeist::LossKind::CrossEntropy };
        mnist.built.model = load_bytes(std::string(EDGEIST_SOURCE_DIR) + "/examples/mnist_training/model.hex");
        mnist.built.trainable = load_bytes(std::string(EDGEIST_SOURCE_DIR) + "/examples/mnist_training/model_trainable.hex");
        made.push_back(std::move(mnist));
        return made;
    }();
    return list;
}

struct Use {
    const char* name;
    RuntimeMode mode;
    OptimizerKind optimizer;
    std::uint32_t bptt_window; // recurrent models
    bool in_place; // StorageKind::Flash: the trainable image is read where it is stored
};

// What a row of the RAM table is computed from.
auto config_for(const Variant& variant, const Use& use) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = use.mode;
    config.optimizer = use.optimizer;
    config.loss = variant.loss;
    config.inference_data_type = variant.encoding == "int8" ? edgeist::NumericDataType::Int8 : edgeist::NumericDataType::Float32;
    config.training_data_type = config.inference_data_type;
    config.bptt_window = use.bptt_window;
    config.trainable_storage = use.in_place ? edgeist::StorageKind::Flash : edgeist::StorageKind::Sram;
    return config;
}

// The uses of a variant. Inference reads the trainable image in place where there is one
// (it may also run on the SRAM copy that training needs); training needs the SRAM copy.
auto uses_of(const Variant& variant) -> std::vector<Use>
{
    const bool has_trainable = !variant.built.trainable.empty();
    std::vector<Use> uses { { "inference", RuntimeMode::InferenceOnly, OptimizerKind::Sgd, 0U, true } };
    if (!has_trainable) {
        return uses;
    }
    uses.push_back({ "head training, SGD", RuntimeMode::LastLayerTraining, OptimizerKind::Sgd, 0U, false });
    uses.push_back({ "head training, Adam", RuntimeMode::LastLayerTraining, OptimizerKind::Adam, 0U, false });
    if (variant.placement != "trainable") {
        return uses;
    }
    if (variant.recurrent) {
        uses.push_back({ "training, BPTT over 16 steps, SGD", RuntimeMode::FullTraining, OptimizerKind::Sgd, 16U, false });
        uses.push_back({ "training, BPTT over 128 steps, SGD", RuntimeMode::FullTraining, OptimizerKind::Sgd, 128U, false });
        uses.push_back({ "training, BPTT over 128 steps, Adam", RuntimeMode::FullTraining, OptimizerKind::Adam, 128U, false });
    } else {
        uses.push_back({ "training of all layers, SGD", RuntimeMode::FullTraining, OptimizerKind::Sgd, 0U, false });
        uses.push_back({ "training of all layers, Adam", RuntimeMode::FullTraining, OptimizerKind::Adam, 0U, false });
    }
    return uses;
}

auto yes_no(bool value) -> std::string
{
    return value ? "yes" : "no";
}

// --- The tables --------------------------------------------------------------------------------

struct Tables {
    std::vector<std::string> flash;
    std::vector<std::string> ram;
    std::vector<std::string> refused;
};

auto make_tables() -> Tables
{
    Tables tables;
    const std::size_t slot = board_slot_capacity();
    for (const auto& variant : variants()) {
        const auto info = parse_built(variant.built);
        const std::string label = "| " + variant.model + " | " + variant.encoding + " | " + variant.placement + " | ";
        const std::size_t trainable = variant.built.trainable.size();
        // Flash: the model image and the factory copy of the trainable image in the firmware
        // region, and a checkpoint slot that holds the trainable image.
        tables.flash.push_back(label + std::to_string(info.layers.size()) + " | " + std::to_string(variant.built.model.size()) + " | "
            + std::to_string(trainable) + " | " + std::to_string(variant.built.model.size() + trainable) + " | "
            + (trainable == 0U ? std::string("no checkpoint needed") : yes_no(trainable <= slot)) + " |");
        for (const auto& use : uses_of(variant)) {
#if !EDGEIST_ENABLE_TRAINING
            if (use.mode != RuntimeMode::InferenceOnly) {
                continue; // this build has no training: its rows are checked by the builds that have
            }
#endif
            const auto config = config_for(variant, use);
            edgeist::MemoryReport report;
            const auto planned = edgeist::MemoryPlanner::estimate(info, config, report);
            if (!planned.ok()) {
                fail("the planner has a plan for the use", __FILE__, __LINE__, label + use.name + ": " + status_text(planned));
                continue;
            }
            // init() takes what the planner announced, apart from the padding of aligned blocks.
            // It also checks what the planner does not look at: a use that it turns down is
            // listed as refused, whatever the planner computed for it.
            const std::size_t slack = 16U * alignof(std::max_align_t);
            std::vector<std::byte> scratch(report.total_peak_sram_bytes + slack);
            edgeist::ScratchArena arena { ByteSpan(scratch.data(), scratch.size()) };
            auto image = variant.built.trainable;
            edgeist::SramStorage sram { ByteSpan(image.data(), image.size()) };
            edgeist::FlashStorage in_place { ConstByteSpan(image.data(), image.size()) };
            edgeist::ModelRuntime runtime;
            edgeist::StorageBackend& storage = use.in_place ? static_cast<edgeist::StorageBackend&>(in_place) : sram;
            const auto init = runtime.init(edgeist::ModelView { model_span(variant.built), ConstByteSpan(image.data(), image.size()) }, storage, arena, config);
            if (!init.ok()) {
                tables.refused.push_back(label + use.name + " | `" + std::string(edgeist::to_string(init.code)) + "` | "
                    + std::to_string(report.total_peak_sram_bytes) + " |");
                continue;
            }
            EXPECT_TRUE(arena.used() >= report.total_peak_sram_bytes && arena.used() <= report.total_peak_sram_bytes + slack);
            EXPECT_EQ(report.model_flash_bytes, variant.built.model.size());
            EXPECT_EQ(report.trainable_storage_bytes, trainable);
            EXPECT_EQ(report.trainable_sram_bytes, use.in_place ? 0U : trainable);
            const std::size_t total = report.total_peak_sram_bytes + report.trainable_sram_bytes;
            tables.ram.push_back(label + use.name + " | " + std::to_string(report.activation_scratch_bytes) + " | "
                + std::to_string(report.persistent_sram_bytes) + " | " + std::to_string(report.temporary_bytes) + " | "
                + std::to_string(report.gradient_bytes) + " | " + std::to_string(report.optimizer_state_bytes) + " | "
                + std::to_string(report.bptt_cache_bytes) + " | " + std::to_string(report.total_peak_sram_bytes) + " | "
                + std::to_string(report.trainable_sram_bytes) + " | " + std::to_string(total) + " | "
                + yes_no(report.total_peak_sram_bytes <= kBoardDefaultArenaBytes) + " | " + yes_no(total <= kBoardRamBytes) + " |");
        }
    }
    return tables;
}

const char* const kFlashHeader = "| Model | Encoding | Placement | Layers | Model image | Trainable image | Flash for the model | Trainable image fits a "
                                 "checkpoint slot |\n| --- | --- | --- | ---: | ---: | ---: | ---: | --- |";
const char* const kRamHeader
    = "| Model | Encoding | Placement | Use | Activation buffers | Saved tensors, state, masks | Gradient buffers, temporaries | Parameter gradients | "
      "Optimizer state | BPTT cache | Arena | SRAM copy of the trainable image | RAM for the model | Within the default arena | Within 640 KiB |\n"
      "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |";
const char* const kRefusedHeader = "| Model | Encoding | Placement | Use | Status of `ModelRuntime::init` | Arena the planner computes |\n"
                                   "| --- | --- | --- | --- | --- | ---: |";

void test_the_document_quotes_the_numbers_of_the_planner()
{
    const auto tables = make_tables();
    const auto document = read_text(std::string(EDGEIST_SOURCE_DIR) + "/doc/memory_budget.md");
    const auto check = [&](const char* title, const char* header, const std::vector<std::string>& rows) {
        std::cout << "\n"
                  << title << "\n\n"
                  << header << "\n";
        for (const auto& row : rows) {
            std::cout << row << "\n";
        }
        if (document.find(header) == std::string::npos) {
            fail("doc/memory_budget.md has the table", __FILE__, __LINE__, title);
        }
        for (const auto& row : rows) {
            if (document.find(row + "\n") == std::string::npos) {
                fail("doc/memory_budget.md has the row of the planner", __FILE__, __LINE__, row);
            }
        }
    };
    check("Flash", kFlashHeader, tables.flash);
    check("RAM", kRamHeader, tables.ram);
    check("Refused", kRefusedHeader, tables.refused);
    std::cout << "\n";
    EXPECT_EQ(tables.flash.size(), 13U);
#if EDGEIST_ENABLE_TRAINING
    EXPECT_EQ(tables.ram.size(), 41U);
    EXPECT_EQ(tables.refused.size(), 2U);
#else
    EXPECT_EQ(tables.ram.size(), 13U);
    EXPECT_EQ(tables.refused.size(), 0U);
#endif
    // The board constants that the document states.
    for (const std::string text : { "640 KiB", "1856 KiB", "128 KiB", "65456 bytes", "262144 bytes" }) {
        if (document.find(text) == std::string::npos) {
            fail("doc/memory_budget.md states the board constant", __FILE__, __LINE__, text);
        }
    }
}

// The headline numbers that README.md, doc/quantisation.md, doc/recurrent_layers.md and
// doc/on_device_training.md quote in prose. (tests/test_frozen_blocks.cpp and
// tests/test_recurrent.cpp pin the composition of the int8 MobileNet and of the recurrent
// classifiers; here are the totals side by side, and what those tests do not have.)
void test_headline_numbers()
{
    const auto report = [](const BuiltModel& built, const edgeist::TrainingConfig& config) {
        edgeist::MemoryReport result;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(parse_built(built), config, result));
        return result;
    };
    const auto config = [](DataEncodingId encoding, RuntimeMode mode, OptimizerKind optimizer = OptimizerKind::Sgd, std::uint32_t window = 0U) {
        edgeist::TrainingConfig made;
        made.mode = mode;
        made.optimizer = optimizer;
        made.loss = edgeist::LossKind::SoftmaxCrossEntropy;
        made.inference_data_type = edgeist::data_encoding_to_numeric_type(encoding);
        made.training_data_type = made.inference_data_type;
        made.bptt_window = window;
        return made;
    };
    const auto int8 = DataEncodingId::Int8;
    const auto fp32 = DataEncodingId::Float32;

    // MobileNetV1 0.25 in int8: 232822 bytes of flash, 73728 bytes of RAM for inference; the
    // head (520 bytes) is trained in 78088 bytes with SGD and 82200 with Adam.
    const auto frozen = mobilenet_v1_quarter(int8, ReferencePlacement::Frozen);
    const auto head = mobilenet_v1_quarter(int8, ReferencePlacement::TrainableHead);
    const auto trainable = mobilenet_v1_quarter(int8, ReferencePlacement::Trainable);
    EXPECT_EQ(frozen.model.size(), 232822U);
    EXPECT_EQ(frozen.trainable.size(), 0U);
    EXPECT_EQ(report(frozen, config(int8, RuntimeMode::InferenceOnly)).total_peak_sram_bytes, 73728U);
    EXPECT_EQ(head.trainable.size(), 520U);
    EXPECT_EQ(head.model.size() + head.trainable.size(), frozen.model.size());
    EXPECT_EQ(report(head, config(int8, RuntimeMode::LastLayerTraining)).total_peak_sram_bytes, 78088U);
    EXPECT_EQ(report(head, config(int8, RuntimeMode::LastLayerTraining, OptimizerKind::Adam)).total_peak_sram_bytes, 82200U);
    // With every block in the trainable image the parameters (219064 bytes) leave the model
    // image; training the head then needs them in SRAM as well, and no slot holds them.
    EXPECT_EQ(trainable.trainable.size(), 219064U);
    EXPECT_EQ(trainable.model.size() + trainable.trainable.size(), frozen.model.size());
    EXPECT_EQ(report(trainable, config(int8, RuntimeMode::LastLayerTraining)).total_peak_sram_bytes, 78088U);
    EXPECT_TRUE(trainable.trainable.size() > board_slot_capacity());
    // In fp32 the parameters are 843400 bytes and inference needs four times the buffers.
    const auto float_trainable = mobilenet_v1_quarter(fp32, ReferencePlacement::Trainable);
    EXPECT_EQ(float_trainable.trainable.size(), 843400U);
    EXPECT_EQ(report(float_trainable, config(fp32, RuntimeMode::InferenceOnly)).total_peak_sram_bytes, 4U * 73728U);

    // The recurrent classifiers: parameters, inference, head training, BPTT over 16 and 128 steps.
    struct Recurrent {
        LayerSpec layer;
        std::size_t parameters, inference, head_training, bptt_16, bptt_128;
    };
    for (const auto& r : { Recurrent { lstm(9, 64, 128), 78360, 10752, 13080, 128280, 300312 }, Recurrent { gru(9, 64, 128), 59160, 10496, 12824, 104472, 247832 } }) {
        const auto all = recurrent_classifier(r.layer, ReferencePlacement::Trainable);
        const auto only_head = recurrent_classifier(r.layer, ReferencePlacement::TrainableHead);
        EXPECT_EQ(all.trainable.size(), r.parameters);
        EXPECT_EQ(only_head.trainable.size(), (64U * 6U + 6U) * sizeof(float));
        EXPECT_EQ(report(all, config(fp32, RuntimeMode::InferenceOnly)).total_peak_sram_bytes, r.inference);
        EXPECT_EQ(report(all, config(fp32, RuntimeMode::LastLayerTraining)).total_peak_sram_bytes, r.head_training);
        EXPECT_EQ(report(only_head, config(fp32, RuntimeMode::LastLayerTraining)).total_peak_sram_bytes, r.head_training);
        EXPECT_EQ(report(all, config(fp32, RuntimeMode::FullTraining, OptimizerKind::Sgd, 16U)).total_peak_sram_bytes, r.bptt_16);
        EXPECT_EQ(report(all, config(fp32, RuntimeMode::FullTraining, OptimizerKind::Sgd, 128U)).total_peak_sram_bytes, r.bptt_128);
    }
    // The trainable image of the LSTM classifier is larger than a checkpoint slot of the
    // default linker script, that of the GRU classifier fits.
    EXPECT_TRUE(recurrent_classifier(lstm(9, 64, 128), ReferencePlacement::Trainable).trainable.size() > board_slot_capacity());
    EXPECT_TRUE(recurrent_classifier(gru(9, 64, 128), ReferencePlacement::Trainable).trainable.size() <= board_slot_capacity());
}

} // namespace

int main()
{
    RUN_TEST(test_the_constants_are_those_of_the_firmware);
    RUN_TEST(test_the_document_quotes_the_numbers_of_the_planner);
    RUN_TEST(test_headline_numbers);
    return testsupport::finish("Edgeist board budget");
}
