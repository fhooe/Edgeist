// F1: loss-function selection and Softmax backward, checked against tools/python_golden_model.py.
#include "test_support.hpp"

namespace {

using namespace testsupport;
using edgeist::ConstSpan;
using edgeist::LossKind;
using edgeist::Span;

void check_loss(const GoldenMap& golden, LossKind kind, const std::vector<float>& prediction, const std::vector<float>& target,
    const std::string& key, double value_tolerance, double gradient_tolerance)
{
    float loss = -1.0F;
    EXPECT_OK(edgeist::losses::value(kind, ConstSpan<float>(prediction.data(), prediction.size()),
        ConstSpan<float>(target.data(), target.size()), loss));
    EXPECT_NEAR(loss, require_key(golden, key + "_value").front(), value_tolerance);
    std::vector<float> grad(prediction.size(), 0.0F);
    EXPECT_OK(edgeist::losses::gradient(kind, ConstSpan<float>(prediction.data(), prediction.size()),
        ConstSpan<float>(target.data(), target.size()), Span<float>(grad.data(), grad.size())));
    expect_vector_near(grad, require_key(golden, key + "_gradient"), gradient_tolerance, key + " gradient");
}

void test_loss_values_and_gradients_python_golden()
{
    const auto golden = run_python_case("losses");
    const std::vector<float> logits { 0.5F, -1.25F, 2.0F, 0.25F };
    const std::vector<float> one_hot { 0.0F, 0.0F, 1.0F, 0.0F };
    const std::vector<float> soft { 0.125F, 0.25F, 0.5F, 0.125F };

    std::array<float, 4> probabilities {};
    std::array<float, 4> logits_array { 0.5F, -1.25F, 2.0F, 0.25F };
    EXPECT_OK(edgeist::layers::SoftmaxLayer::forward(
        edgeist::ConstTypedTensorView { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(logits_array.data()), sizeof(logits_array)),
            edgeist::NumericDataType::Float32, 4, 1.0F },
        edgeist::MutableTypedTensorView { edgeist::ByteSpan(reinterpret_cast<std::byte*>(probabilities.data()), sizeof(probabilities)),
            edgeist::NumericDataType::Float32, 4, 1.0F }));
    const std::vector<float> probs(probabilities.begin(), probabilities.end());

    check_loss(golden, LossKind::CrossEntropy, probs, one_hot, "ce", 1.0e-6, 1.0e-6);
    check_loss(golden, LossKind::SoftmaxCrossEntropy, logits, one_hot, "softmax_ce", 1.0e-6, 1.0e-6);
    check_loss(golden, LossKind::SoftmaxCrossEntropy, logits, soft, "softmax_ce_soft", 1.0e-6, 1.0e-6);
    check_loss(golden, LossKind::MeanSquaredError, logits, { 1.0F, 0.0F, 0.0F, 0.5F }, "mse", 1.0e-6, 1.0e-6);
    check_loss(golden, LossKind::SigmoidBinaryCrossEntropy, logits, { 1.0F, 0.0F, 1.0F, 0.0F }, "sigmoid_bce", 1.0e-6, 1.0e-6);

    // Numerical stability: these inputs overflow a naive exp()/log() implementation.
    check_loss(golden, LossKind::SoftmaxCrossEntropy, { 1000.0F, 0.0F, -1000.0F }, { 0.0F, 1.0F, 0.0F }, "softmax_ce_extreme", 1.0e-3, 1.0e-6);
    check_loss(golden, LossKind::SigmoidBinaryCrossEntropy, { 100.0F, -100.0F, 40.0F, -40.0F }, { 0.0F, 1.0F, 1.0F, 0.0F },
        "sigmoid_bce_extreme", 1.0e-5, 1.0e-6);
}

void test_loss_argument_validation()
{
    const std::array<float, 2> prediction { 0.25F, 0.75F };
    const std::array<float, 1> short_target { 1.0F };
    std::array<float, 2> grad {};
    float loss = 0.0F;
    EXPECT_CODE(edgeist::losses::value(LossKind::MeanSquaredError, ConstSpan<float>(prediction), ConstSpan<float>(short_target), loss),
        edgeist::ErrorCode::BufferTooSmall);
    EXPECT_CODE(edgeist::losses::value(LossKind::MeanSquaredError, ConstSpan<float>(), ConstSpan<float>(prediction), loss),
        edgeist::ErrorCode::NullPointer);
    EXPECT_CODE(edgeist::losses::gradient(LossKind::MeanSquaredError, ConstSpan<float>(prediction), ConstSpan<float>(prediction),
                    Span<float>(grad.data(), 1)),
        edgeist::ErrorCode::BufferTooSmall);
    EXPECT_CODE(edgeist::losses::value(static_cast<LossKind>(99), ConstSpan<float>(prediction), ConstSpan<float>(prediction), loss),
        edgeist::ErrorCode::InvalidArgument);

    LossKind parsed = LossKind::CrossEntropy;
    EXPECT_OK(edgeist::parse_loss_kind("mse", parsed));
    EXPECT_TRUE(parsed == LossKind::MeanSquaredError);
    EXPECT_OK(edgeist::parse_loss_kind("sigmoid-bce", parsed));
    EXPECT_TRUE(parsed == LossKind::SigmoidBinaryCrossEntropy);
    EXPECT_OK(edgeist::parse_loss_kind("softmax-cross-entropy", parsed));
    EXPECT_TRUE(parsed == LossKind::SoftmaxCrossEntropy);
    EXPECT_OK(edgeist::parse_loss_kind("cross-entropy", parsed));
    EXPECT_TRUE(parsed == LossKind::CrossEntropy);
    EXPECT_CODE(edgeist::parse_loss_kind("hinge", parsed), edgeist::ErrorCode::InvalidArgument);
    for (const auto kind : { LossKind::CrossEntropy, LossKind::SoftmaxCrossEntropy, LossKind::MeanSquaredError, LossKind::SigmoidBinaryCrossEntropy }) {
        LossKind round_trip = LossKind::CrossEntropy;
        EXPECT_OK(edgeist::parse_loss_kind(edgeist::loss_kind_name(kind), round_trip));
        EXPECT_TRUE(round_trip == kind);
    }
}

void test_softmax_backward_jacobian_python_golden()
{
    const auto golden = run_python_case("softmax_jvp");
    std::array<float, 3> logits { 1.0F, 2.0F, 3.0F };
    std::array<float, 3> probabilities {};
    const edgeist::ConstTypedTensorView logits_view { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(logits.data()), sizeof(logits)),
        edgeist::NumericDataType::Float32, 3, 1.0F };
    EXPECT_OK(edgeist::layers::SoftmaxLayer::forward(logits_view,
        edgeist::MutableTypedTensorView { edgeist::ByteSpan(reinterpret_cast<std::byte*>(probabilities.data()), sizeof(probabilities)),
            edgeist::NumericDataType::Float32, 3, 1.0F }));
    const std::array<float, 3> grad_out { 0.25F, -0.5F, 0.75F };

    std::array<float, 3> from_output {};
    EXPECT_OK(edgeist::layers::SoftmaxLayer::backward(ConstSpan<float>(probabilities), ConstSpan<float>(grad_out), Span<float>(from_output)));
    expect_vector_near(ConstSpan<float>(from_output), require_key(golden, "grad_input"), 1.0e-6, "softmax backward");

    std::array<float, 3> from_input {};
    EXPECT_OK(edgeist::layers::SoftmaxLayer::backward_from_input(logits_view, ConstSpan<float>(grad_out), Span<float>(from_input)));
    expect_vector_near(ConstSpan<float>(from_input), require_key(golden, "grad_input"), 1.0e-6, "softmax backward_from_input");

    // A Jacobian-vector product of a probability simplex map sums to zero.
    EXPECT_NEAR(from_input[0] + from_input[1] + from_input[2], 0.0, 1.0e-6);
}

#if EDGEIST_ENABLE_TRAINING
auto init_status(const std::vector<LayerSpec>& spec, LossKind loss, edgeist::RuntimeMode mode) -> edgeist::Status
{
    auto built = build_model(spec);
    std::vector<std::byte> scratch(1U << 16U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(built.trainable.data(), built.trainable.size()) };
    edgeist::ModelView view { edgeist::ConstByteSpan(built.model.data(), built.model.size()),
        edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()) };
    edgeist::TrainingConfig config;
    config.mode = mode;
    config.loss = loss;
    edgeist::ModelRuntime runtime;
    return runtime.init(view, storage, arena, config);
}

void test_loss_and_model_output_must_match_at_init()
{
    const std::vector<LayerSpec> logits_model { linear(3, 4), relu(4), linear(4, 2) };
    const std::vector<LayerSpec> softmax_model { linear(2, 3), relu(3), linear(3, 2), softmax(2) };
    const auto training = edgeist::RuntimeMode::FullTraining;

    EXPECT_CODE(init_status(logits_model, LossKind::CrossEntropy, training), edgeist::ErrorCode::InvalidArgument);
    EXPECT_CODE(init_status(softmax_model, LossKind::SoftmaxCrossEntropy, training), edgeist::ErrorCode::InvalidArgument);
    EXPECT_CODE(init_status(softmax_model, LossKind::SigmoidBinaryCrossEntropy, training), edgeist::ErrorCode::InvalidArgument);
    EXPECT_CODE(init_status(softmax_model, static_cast<LossKind>(42), training), edgeist::ErrorCode::InvalidArgument);

    EXPECT_OK(init_status(softmax_model, LossKind::CrossEntropy, training));
    EXPECT_OK(init_status(logits_model, LossKind::SoftmaxCrossEntropy, training));
    EXPECT_OK(init_status(logits_model, LossKind::SigmoidBinaryCrossEntropy, training));
    EXPECT_OK(init_status(logits_model, LossKind::MeanSquaredError, training));
    EXPECT_OK(init_status(softmax_model, LossKind::MeanSquaredError, training));
    EXPECT_OK(init_status(softmax_model, LossKind::CrossEntropy, edgeist::RuntimeMode::LastLayerTraining));
    EXPECT_CODE(init_status(logits_model, LossKind::CrossEntropy, edgeist::RuntimeMode::LastLayerTraining), edgeist::ErrorCode::InvalidArgument);

    // The loss is irrelevant for inference: today's default config keeps working on a logits model.
    EXPECT_OK(init_status(logits_model, LossKind::CrossEntropy, edgeist::RuntimeMode::InferenceOnly));
    EXPECT_OK(init_status(softmax_model, LossKind::SoftmaxCrossEntropy, edgeist::RuntimeMode::InferenceOnly));
}

void expect_training_matches(const std::string& case_name, const TrainSetup& setup)
{
    const auto golden = run_python_case(case_name);
    const auto result = run_single_device_training(setup);
    expect_vector_near(result.losses, require_key(golden, "losses"), 1.0e-5, case_name + " losses");
    expect_vector_near(result.final_trainable, require_key(golden, "final_trainable"), 1.0e-5, case_name + " final trainable");
    expect_vector_near(result.final_output, require_key(golden, "final_output"), 1.0e-5, case_name + " final output");
}

void test_mse_regression_training_python_golden()
{
    TrainSetup setup;
    setup.spec = { linear(3, 4), relu(4), linear(4, 2) };
    setup.loss = LossKind::MeanSquaredError;
    setup.targets = TargetMode::Regression;
    setup.batch = 2;
    setup.samples = 8;
    expect_training_matches("mse_regression_training", setup);
}

void test_sigmoid_bce_binary_classifier_training_python_golden()
{
    TrainSetup setup;
    setup.spec = { linear(3, 4), relu(4), linear(4, 1) };
    setup.loss = LossKind::SigmoidBinaryCrossEntropy;
    setup.targets = TargetMode::Binary;
    setup.batch = 2;
    setup.samples = 8;
    expect_training_matches("bce_binary_training", setup);
}

void test_mse_on_softmax_output_uses_real_jacobian_python_golden()
{
    TrainSetup setup;
    setup.spec = { linear(2, 3), relu(3), linear(3, 2), softmax(2) };
    setup.loss = LossKind::MeanSquaredError;
    setup.targets = TargetMode::OneHot;
    setup.batch = 2;
    setup.samples = 8;
    expect_training_matches("mse_softmax_training", setup);
}

void test_softmax_ce_on_logits_equals_fused_cross_entropy_python_golden()
{
    // Same parameters and sample as full_training in test_runtime.cpp, minus the Softmax layer.
    const auto golden = run_python_case("softmax_ce_logits_training");
    const auto fused = run_python_case("full_training");
    auto built = build_model({ linear(2, 3), relu(3), linear(3, 2) });
    const std::vector<float> initial {
        0.2F,
        -0.1F,
        -0.3F,
        0.4F,
        0.1F,
        0.2F,
        0.0F,
        0.1F,
        -0.1F,
        0.3F,
        -0.2F,
        0.1F,
        -0.4F,
        0.2F,
        0.5F,
        0.0F,
        0.0F,
    };
    std::memcpy(built.trainable.data(), initial.data(), initial.size() * sizeof(float));

    std::vector<std::byte> scratch(1U << 16U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(built.trainable.data(), built.trainable.size()) };
    edgeist::ModelView view { edgeist::ConstByteSpan(built.model.data(), built.model.size()),
        edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()) };
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::FullTraining;
    config.loss = LossKind::SoftmaxCrossEntropy;
    config.learning_rate = 0.05F;
    edgeist::ModelRuntime runtime;
    EXPECT_OK(runtime.init(view, storage, arena, config));

    const std::array<float, 2> input { 0.6F, -0.4F };
    const std::array<float, 2> target { 1.0F, 0.0F };
    std::vector<float> losses(3, 0.0F);
    for (auto& loss : losses) {
        EXPECT_OK(runtime.begin_micro_batch());
        EXPECT_OK(runtime.train_sample(ConstSpan<float>(input), ConstSpan<float>(target), &loss));
        EXPECT_OK(runtime.apply_updates(1));
    }
    expect_vector_near(losses, require_key(golden, "losses"), 1.0e-6, "softmax-ce losses");
    expect_vector_near(losses, require_key(fused, "losses"), 1.0e-6, "softmax-ce losses equal fused CE losses");
    const auto trained = floats_from_bytes(built.trainable);
    expect_vector_near(trained, require_key(golden, "final_trainable"), 1.0e-5, "softmax-ce final trainable");
    expect_vector_near(trained, require_key(fused, "final_trainable"), 1.0e-5, "softmax-ce weights equal fused CE weights");
    std::array<float, 2> logits {};
    EXPECT_OK(runtime.inference(ConstSpan<float>(input), Span<float>(logits)));
    expect_vector_near(ConstSpan<float>(logits), require_key(golden, "final_output"), 1.0e-6, "softmax-ce final logits");
    EXPECT_NEAR(runtime.stats().last_loss, losses.back(), 0.0);
}
#endif // EDGEIST_ENABLE_TRAINING

} // namespace

int main()
{
    RUN_TEST(test_loss_values_and_gradients_python_golden);
    RUN_TEST(test_loss_argument_validation);
    RUN_TEST(test_softmax_backward_jacobian_python_golden);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_loss_and_model_output_must_match_at_init);
    RUN_TEST(test_mse_regression_training_python_golden);
    RUN_TEST(test_sigmoid_bce_binary_classifier_training_python_golden);
    RUN_TEST(test_mse_on_softmax_output_uses_real_jacobian_python_golden);
    RUN_TEST(test_softmax_ce_on_logits_equals_fused_cross_entropy_python_golden);
#endif
    return testsupport::finish("Edgeist loss");
}
