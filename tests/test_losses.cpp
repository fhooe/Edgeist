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

auto to_floats(const std::vector<double>& values) -> std::vector<float>
{
    std::vector<float> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        out[i] = static_cast<float>(values[i]);
    }
    return out;
}

void test_sigmoid_bce_on_probabilities_python_golden()
{
    // The form of SigmoidBinaryCrossEntropy for a model that already applied the sigmoid.
    const auto golden = run_python_case("sigmoid_bce_probabilities");
    const auto logits = to_floats(require_key(golden, "logits"));
    const auto target = to_floats(require_key(golden, "target"));
    std::vector<float> probabilities(logits.size(), 0.0F);
    EXPECT_OK(edgeist::activations::sigmoid(ConstSpan<float>(logits), Span<float>(probabilities)));
    expect_vector_near(probabilities, require_key(golden, "probabilities"), 1.0e-6, "probabilities");

    float loss = -1.0F;
    EXPECT_OK(edgeist::losses::sigmoid_bce_value_from_probabilities(ConstSpan<float>(probabilities), ConstSpan<float>(target), loss));
    EXPECT_NEAR(loss, require_key(golden, "value").front(), 1.0e-6);
    std::vector<float> grad(logits.size(), -1.0F);
    EXPECT_OK(edgeist::losses::sigmoid_bce_gradient_from_probabilities(ConstSpan<float>(probabilities), ConstSpan<float>(target), Span<float>(grad)));
    expect_vector_near(grad, require_key(golden, "gradient"), 1.0e-6, "gradient at the logits");

    // It is the same loss as the logit form: same value, and the gradient at the logits bit for bit.
    float logit_loss = -1.0F;
    EXPECT_OK(edgeist::losses::value(LossKind::SigmoidBinaryCrossEntropy, ConstSpan<float>(logits), ConstSpan<float>(target), logit_loss));
    EXPECT_NEAR(logit_loss, require_key(golden, "logit_value").front(), 1.0e-6);
    EXPECT_NEAR(loss, logit_loss, 1.0e-6);
    std::vector<float> logit_grad(logits.size(), -1.0F);
    EXPECT_OK(edgeist::losses::gradient(LossKind::SigmoidBinaryCrossEntropy, ConstSpan<float>(logits), ConstSpan<float>(target), Span<float>(logit_grad)));
    for (std::size_t i = 0; i < grad.size(); ++i) {
        EXPECT_TRUE(std::memcmp(&grad[i], &logit_grad[i], sizeof(float)) == 0);
    }

    // Probabilities of exactly 0 and 1 (a float32 sigmoid returns them for large |z|): the
    // logarithm is clamped at 1e-7 as in CrossEntropy, the gradient needs no clamp.
    const auto saturated = to_floats(require_key(golden, "saturated"));
    const auto saturated_target = to_floats(require_key(golden, "saturated_target"));
    EXPECT_OK(edgeist::losses::sigmoid_bce_value_from_probabilities(ConstSpan<float>(saturated), ConstSpan<float>(saturated_target), loss));
    EXPECT_NEAR(loss, require_key(golden, "saturated_value").front(), 1.0e-5);
    grad.assign(saturated.size(), -1.0F);
    EXPECT_OK(edgeist::losses::sigmoid_bce_gradient_from_probabilities(ConstSpan<float>(saturated), ConstSpan<float>(saturated_target), Span<float>(grad)));
    expect_vector_near(grad, require_key(golden, "saturated_gradient"), 1.0e-7, "gradient of saturated probabilities");

    // Arguments are checked like those of the other losses.
    const std::array<float, 1> short_span { 1.0F };
    EXPECT_CODE(edgeist::losses::sigmoid_bce_value_from_probabilities(ConstSpan<float>(saturated), ConstSpan<float>(short_span), loss),
        edgeist::ErrorCode::BufferTooSmall);
    EXPECT_CODE(edgeist::losses::sigmoid_bce_value_from_probabilities(ConstSpan<float>(), ConstSpan<float>(saturated_target), loss),
        edgeist::ErrorCode::NullPointer);
    EXPECT_CODE(edgeist::losses::sigmoid_bce_gradient_from_probabilities(ConstSpan<float>(saturated), ConstSpan<float>(saturated_target),
                    Span<float>(grad.data(), 2)),
        edgeist::ErrorCode::BufferTooSmall);
    EXPECT_CODE(edgeist::losses::sigmoid_bce_gradient_from_probabilities(ConstSpan<float>(saturated), ConstSpan<float>(saturated_target), Span<float>()),
        edgeist::ErrorCode::NullPointer);
    EXPECT_CODE(edgeist::losses::sigmoid_bce_gradient_from_probabilities(ConstSpan<float>(saturated), ConstSpan<float>(short_span), Span<float>(grad)),
        edgeist::ErrorCode::BufferTooSmall);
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

    // A model that ends in a Sigmoid layer: SigmoidBinaryCrossEntropy takes its probabilities
    // (see test_sigmoid_bce_on_a_final_sigmoid_layer_python_golden); it is no Softmax model.
    const std::vector<LayerSpec> sigmoid_model { linear(3, 4), relu(4), linear(4, 2), sigmoid(2) };
    EXPECT_OK(init_status(sigmoid_model, LossKind::SigmoidBinaryCrossEntropy, training));
    EXPECT_OK(init_status(sigmoid_model, LossKind::SigmoidBinaryCrossEntropy, edgeist::RuntimeMode::LastLayerTraining));
    EXPECT_OK(init_status(sigmoid_model, LossKind::MeanSquaredError, training));
    EXPECT_CODE(init_status(sigmoid_model, LossKind::CrossEntropy, training), edgeist::ErrorCode::InvalidArgument);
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

void test_sigmoid_bce_on_a_final_sigmoid_layer_python_golden()
{
    // SigmoidBinaryCrossEntropy applies the sigmoid itself. On a model that ends in a Sigmoid
    // layer it must not apply a second one: the loss is evaluated on the layer's
    // probabilities and the gradient is taken at the layer's input, as CrossEntropy does
    // with a final Softmax.
    struct Case {
        const char* golden;
        std::uint32_t outputs;
    };
    for (const auto& c : { Case { "bce_sigmoid_layer_training", 1 }, Case { "bce_sigmoid_layer_wide_training", 3 } }) {
        const auto golden = run_python_case(c.golden);
        TrainSetup setup;
        setup.spec = { linear(3, 4), relu(4), linear(4, c.outputs), sigmoid(c.outputs) };
        setup.loss = LossKind::SigmoidBinaryCrossEntropy;
        setup.targets = TargetMode::Binary;
        setup.batch = 2;
        setup.samples = 8;
        const auto result = run_single_device_training(setup);
        expect_vector_near(result.losses, require_key(golden, "losses"), 1.0e-5, std::string(c.golden) + " losses");
        expect_vector_near(result.final_trainable, require_key(golden, "final_trainable"), 1.0e-5, std::string(c.golden) + " final trainable");
        expect_vector_near(result.final_output, require_key(golden, "final_output"), 1.0e-5, std::string(c.golden) + " final output");

        // The same layers without the Sigmoid layer, trained on logits: identical parameters,
        // bit for bit, the same losses, and an output that is the sigmoid of these logits.
        auto logits_setup = setup;
        logits_setup.spec.pop_back();
        const auto logits = run_single_device_training(logits_setup);
        expect_vector_near(logits.losses, require_key(golden, "logit_losses"), 1.0e-5, std::string(c.golden) + " logit losses");
        expect_vector_near(logits.final_output, require_key(golden, "final_logits"), 1.0e-5, std::string(c.golden) + " final logits");
        expect_vectors_close(result.losses, logits.losses, 1.0e-6, std::string(c.golden) + " loss on probabilities equals loss on logits");
        EXPECT_EQ(result.final_trainable.size(), logits.final_trainable.size());
        EXPECT_EQ(result.final_output.size(), logits.final_output.size());
        for (std::size_t i = 0; i < result.final_trainable.size() && i < logits.final_trainable.size(); ++i) {
            EXPECT_TRUE(std::memcmp(&result.final_trainable[i], &logits.final_trainable[i], sizeof(float)) == 0);
        }
        for (std::size_t i = 0; i < result.final_output.size() && i < logits.final_output.size(); ++i) {
            const float expected = edgeist::activations::sigmoid(logits.final_output[i]);
            EXPECT_TRUE(std::memcmp(&result.final_output[i], &expected, sizeof(float)) == 0);
        }

        // With MSE the Sigmoid layer is an ordinary layer with its real derivative: other parameters.
        auto mse_setup = setup;
        mse_setup.loss = LossKind::MeanSquaredError;
        const auto mse = run_single_device_training(mse_setup);
        bool differs = false;
        for (std::size_t i = 0; i < mse.final_trainable.size() && i < result.final_trainable.size(); ++i) {
            differs = differs || mse.final_trainable[i] != result.final_trainable[i];
        }
        EXPECT_TRUE(differs);
    }
    // A Sigmoid layer that is not the last layer has nothing to do with the loss.
    TrainSetup inner;
    inner.spec = { linear(3, 4), sigmoid(4), linear(4, 1) };
    inner.loss = LossKind::SigmoidBinaryCrossEntropy;
    inner.targets = TargetMode::Binary;
    inner.batch = 2;
    inner.samples = 8;
    const auto with_sigmoid = run_single_device_training(inner);
    inner.spec[1] = tanh_layer(4);
    const auto with_tanh = run_single_device_training(inner);
    EXPECT_TRUE(with_sigmoid.final_trainable != with_tanh.final_trainable);
    for (const float loss : with_sigmoid.losses) {
        EXPECT_TRUE(std::isfinite(loss) && loss > 0.0F);
    }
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
    RUN_TEST(test_sigmoid_bce_on_probabilities_python_golden);
    RUN_TEST(test_loss_argument_validation);
    RUN_TEST(test_softmax_backward_jacobian_python_golden);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_loss_and_model_output_must_match_at_init);
    RUN_TEST(test_mse_regression_training_python_golden);
    RUN_TEST(test_sigmoid_bce_binary_classifier_training_python_golden);
    RUN_TEST(test_sigmoid_bce_on_a_final_sigmoid_layer_python_golden);
    RUN_TEST(test_mse_on_softmax_output_uses_real_jacobian_python_golden);
    RUN_TEST(test_softmax_ce_on_logits_equals_fused_cross_entropy_python_golden);
#endif
    return testsupport::finish("Edgeist loss");
}
