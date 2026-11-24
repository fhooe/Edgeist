// The matrix-vector kernels of edgeist/runtime/layers/kernels.hpp: their documented order of
// operations (checked bit for bit against loops over read_typed_value()), the variants for
// typed and float32 vectors, their argument checks, and their use by the Linear layer.
#include "random_tensors.hpp"
#include "test_support.hpp"

#include <cstdint>
#include <limits>

namespace {

using namespace testsupport;
using edgeist::ActivationKind;
using edgeist::ConstSpan;
using edgeist::ErrorCode;
using edgeist::Span;
namespace kernels = edgeist::layers::kernels;

const std::array<NumericDataType, 3> kTypes { NumericDataType::Float32, NumericDataType::Float16, NumericDataType::Int8 };

auto element(ConstTypedTensorView view, std::size_t index) -> float
{
    float value = 0.0F;
    EXPECT_OK(edgeist::read_typed_value(view, index, value));
    return value;
}

auto decoded(const Tensor& tensor) -> std::vector<float>
{
    std::vector<float> values(tensor.elements);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = element(tensor.view(), i);
    }
    return values;
}

// The contracts of kernels.hpp, written out with read_typed_value().
auto reference_matvec(const Tensor& weights, const std::vector<float>& start, const std::vector<float>& x, std::size_t rows, std::size_t cols)
    -> std::vector<float>
{
    std::vector<float> y(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        float acc = start[r];
        for (std::size_t c = 0; c < cols; ++c) {
            acc += x[c] * element(weights.view(), r * cols + c);
        }
        y[r] = acc;
    }
    return y;
}

auto reference_transposed(const Tensor& weights, const std::vector<float>& g, std::vector<float> out, std::size_t rows, std::size_t cols)
    -> std::vector<float>
{
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out[c] += g[r] * element(weights.view(), r * cols + c);
        }
    }
    return out;
}

auto reference_rank1(std::vector<float> gradient, const std::vector<float>& g, const std::vector<float>& x, std::size_t rows, std::size_t cols)
    -> std::vector<float>
{
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            gradient[r * cols + c] += g[r] * x[c];
        }
    }
    return gradient;
}

struct Size {
    std::size_t rows;
    std::size_t cols;
};

const std::array<Size, 9> kSizes { { { 1, 1 }, { 1, 7 }, { 7, 1 }, { 5, 9 }, { 33, 4 }, { 4, 40 }, { 0, 5 }, { 5, 0 }, { 0, 0 } } };

void test_matvec_follows_its_contract()
{
    Rng rng(1);
    for (const auto size : kSizes) {
        for (const auto weight_type : kTypes) {
            for (const auto bias_type : kTypes) {
                const Tensor weights(rng, weight_type, size.rows * size.cols);
                const Tensor bias(rng, bias_type, size.rows);
                const std::string what = type_name(weight_type) + " weights, " + type_name(bias_type) + " bias, " + std::to_string(size.rows) + "x"
                    + std::to_string(size.cols);

                // A float32 vector.
                const auto x = random_floats(rng, size.cols);
                const auto expected = reference_matvec(weights, decoded(bias), x, size.rows, size.cols);
                std::vector<float> y(size.rows, 123.0F); // overwritten
                EXPECT_OK(kernels::matvec(weights.view(), bias.view(), ConstSpan<float>(x), Span<float>(y), size.rows, size.cols));
                expect_same_floats(y, expected, "matvec, " + what);

                // matvec_accumulate continues from what y holds: the same sum from another start value.
                const auto start = random_floats(rng, size.rows);
                auto continued = start;
                EXPECT_OK(kernels::matvec_accumulate(weights.view(), ConstSpan<float>(x), Span<float>(continued), size.rows, size.cols));
                expect_same_floats(continued, reference_matvec(weights, start, x, size.rows, size.cols), "matvec_accumulate, " + what);

                // A typed vector of every type gives what its decoded values give.
                for (const auto vector_type : kTypes) {
                    const Tensor vector(rng, vector_type, size.cols);
                    std::vector<float> typed(size.rows, -1.0F);
                    EXPECT_OK(kernels::matvec(weights.view(), bias.view(), vector.view(), Span<float>(typed), size.rows, size.cols));
                    expect_same_floats(typed, reference_matvec(weights, decoded(bias), decoded(vector), size.rows, size.cols),
                        "matvec with a " + type_name(vector_type) + " vector, " + what);
                    auto typed_continued = start;
                    EXPECT_OK(kernels::matvec_accumulate(weights.view(), vector.view(), Span<float>(typed_continued), size.rows, size.cols));
                    expect_same_floats(typed_continued, reference_matvec(weights, start, decoded(vector), size.rows, size.cols),
                        "matvec_accumulate with a " + type_name(vector_type) + " vector, " + what);
                }
            }
        }
    }
}

void test_matvec_transposed_follows_its_contract()
{
    Rng rng(2);
    for (const auto size : kSizes) {
        for (const auto weight_type : kTypes) {
            const Tensor weights(rng, weight_type, size.rows * size.cols);
            const auto g = random_floats(rng, size.rows);
            const std::string what = type_name(weight_type) + " weights, " + std::to_string(size.rows) + "x" + std::to_string(size.cols);
            std::vector<float> out(size.cols, 55.0F); // overwritten: the sums start from +0
            EXPECT_OK(kernels::matvec_transposed(weights.view(), ConstSpan<float>(g), Span<float>(out), size.rows, size.cols, false));
            expect_same_floats(out, reference_transposed(weights, g, std::vector<float>(size.cols, 0.0F), size.rows, size.cols),
                "matvec_transposed, " + what);
            const auto start = random_floats(rng, size.cols);
            auto continued = start;
            EXPECT_OK(kernels::matvec_transposed(weights.view(), ConstSpan<float>(g), Span<float>(continued), size.rows, size.cols, true));
            expect_same_floats(continued, reference_transposed(weights, g, start, size.rows, size.cols), "matvec_transposed accumulate, " + what);
        }
    }
    // A sum that starts from +0: a column of negative zeros gives +0, not -0.
    const std::vector<float> weights { 1.0F, 1.0F };
    const std::vector<float> g { -0.0F, -0.0F };
    std::vector<float> out { 9.0F };
    const ConstTypedTensorView view { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(weights.data()), 8), NumericDataType::Float32, 2, 1.0F };
    EXPECT_OK(kernels::matvec_transposed(view, ConstSpan<float>(g), Span<float>(out), 2, 1, false));
    EXPECT_EQ(bits_of(out[0]), bits_of(0.0F));
}

void test_rank1_accumulate_follows_its_contract()
{
    Rng rng(3);
    for (const auto size : kSizes) {
        const auto g = random_floats(rng, size.rows);
        const auto before = random_floats(rng, size.rows * size.cols);
        const std::string what = std::to_string(size.rows) + "x" + std::to_string(size.cols);
        const auto x = random_floats(rng, size.cols);
        auto gradient = before;
        EXPECT_OK(kernels::rank1_accumulate(ConstSpan<float>(g), ConstSpan<float>(x), Span<float>(gradient), size.rows, size.cols));
        expect_same_floats(gradient, reference_rank1(before, g, x, size.rows, size.cols), "rank1_accumulate, " + what);
        for (const auto vector_type : kTypes) {
            const Tensor vector(rng, vector_type, size.cols);
            auto typed = before;
            EXPECT_OK(kernels::rank1_accumulate(ConstSpan<float>(g), vector.view(), Span<float>(typed), size.rows, size.cols));
            expect_same_floats(typed, reference_rank1(before, g, decoded(vector), size.rows, size.cols),
                "rank1_accumulate with a " + type_name(vector_type) + " vector, " + what);
        }
    }
}

// The order within a sum is part of the contract: float addition is not associative.
void test_sums_run_in_ascending_order()
{
    // 2^24 + 1 + 1 is 2^24 when the ones are added one after the other, 2^24 + 2 when they are added first.
    const float big = 16777216.0F;
    const std::vector<float> row { 1.0F, 1.0F, 1.0F };
    const ConstTypedTensorView weights { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(row.data()), 12), NumericDataType::Float32, 3, 1.0F };
    const std::vector<float> zero_bias { 0.0F };
    const ConstTypedTensorView bias { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(zero_bias.data()), 4), NumericDataType::Float32, 1, 1.0F };

    std::vector<float> y(1, 0.0F);
    const std::vector<float> ascending { big, 1.0F, 1.0F };
    EXPECT_OK(kernels::matvec(weights, bias, ConstSpan<float>(ascending), Span<float>(y), 1, 3));
    EXPECT_EQ(bits_of(y[0]), bits_of(big));
    const std::vector<float> descending { 1.0F, 1.0F, big };
    EXPECT_OK(kernels::matvec(weights, bias, ConstSpan<float>(descending), Span<float>(y), 1, 3));
    EXPECT_EQ(bits_of(y[0]), bits_of(big + 2.0F));
    // The start value comes first: the bias, or what y holds.
    const std::vector<float> big_bias { big };
    const ConstTypedTensorView start { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(big_bias.data()), 4), NumericDataType::Float32, 1, 1.0F };
    const std::vector<float> ones { 1.0F, 1.0F, 0.0F };
    EXPECT_OK(kernels::matvec(weights, start, ConstSpan<float>(ones), Span<float>(y), 1, 3));
    EXPECT_EQ(bits_of(y[0]), bits_of(big));
    y[0] = big;
    EXPECT_OK(kernels::matvec_accumulate(weights, ConstSpan<float>(ones), Span<float>(y), 1, 3));
    EXPECT_EQ(bits_of(y[0]), bits_of(big));

    // matvec_transposed sums over the rows, top to bottom.
    std::vector<float> out(1, 0.0F);
    EXPECT_OK(kernels::matvec_transposed(weights, ConstSpan<float>(ascending), Span<float>(out), 3, 1, false));
    EXPECT_EQ(bits_of(out[0]), bits_of(big));
    EXPECT_OK(kernels::matvec_transposed(weights, ConstSpan<float>(descending), Span<float>(out), 3, 1, false));
    EXPECT_EQ(bits_of(out[0]), bits_of(big + 2.0F));
    out[0] = big;
    EXPECT_OK(kernels::matvec_transposed(weights, ConstSpan<float>(ones), Span<float>(out), 3, 1, true));
    EXPECT_EQ(bits_of(out[0]), bits_of(big));
}

void test_kernels_check_their_arguments()
{
    Rng rng(4);
    const std::size_t rows = 3;
    const std::size_t cols = 4;
    const Tensor weights(rng, NumericDataType::Float32, rows * cols);
    const Tensor bias(rng, NumericDataType::Float32, rows);
    const Tensor vector(rng, NumericDataType::Float16, cols);
    const auto x = random_floats(rng, cols);
    const auto g = random_floats(rng, rows);
    const std::vector<float> untouched(rows * cols, 7.0F);
    auto y = untouched;
    const auto short_view = [](ConstTypedTensorView view) {
        view.bytes = view.bytes.subspan(0, view.bytes.size() - 1U);
        return view;
    };

    // Spans and views that are too short. Nothing is written.
    EXPECT_CODE(kernels::matvec(short_view(weights.view()), bias.view(), ConstSpan<float>(x), Span<float>(y), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec(weights.view(), short_view(bias.view()), ConstSpan<float>(x), Span<float>(y), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec(weights.view(), bias.view(), ConstSpan<float>(x.data(), cols - 1U), Span<float>(y), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec(weights.view(), bias.view(), short_view(vector.view()), Span<float>(y), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec(weights.view(), bias.view(), ConstSpan<float>(x), Span<float>(y.data(), rows - 1U), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec_accumulate(short_view(weights.view()), ConstSpan<float>(x), Span<float>(y), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec_accumulate(weights.view(), short_view(vector.view()), Span<float>(y), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec_accumulate(weights.view(), ConstSpan<float>(x), Span<float>(y.data(), rows - 1U), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec_transposed(short_view(weights.view()), ConstSpan<float>(g), Span<float>(y), rows, cols, false), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec_transposed(weights.view(), ConstSpan<float>(g.data(), rows - 1U), Span<float>(y), rows, cols, false),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::matvec_transposed(weights.view(), ConstSpan<float>(g), Span<float>(y.data(), cols - 1U), rows, cols, false),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::rank1_accumulate(ConstSpan<float>(g.data(), rows - 1U), ConstSpan<float>(x), Span<float>(y), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::rank1_accumulate(ConstSpan<float>(g), ConstSpan<float>(x.data(), cols - 1U), Span<float>(y), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::rank1_accumulate(ConstSpan<float>(g), short_view(vector.view()), Span<float>(y), rows, cols), ErrorCode::BufferTooSmall);
    EXPECT_CODE(kernels::rank1_accumulate(ConstSpan<float>(g), ConstSpan<float>(x), Span<float>(y.data(), rows * cols - 1U), rows, cols),
        ErrorCode::BufferTooSmall);

    // Null spans that would have to hold elements.
    EXPECT_CODE(kernels::matvec(weights.view(), bias.view(), ConstSpan<float>(nullptr, cols), Span<float>(y), rows, cols), ErrorCode::NullPointer);
    EXPECT_CODE(kernels::matvec(weights.view(), bias.view(), ConstSpan<float>(x), Span<float>(nullptr, rows), rows, cols), ErrorCode::NullPointer);
    EXPECT_CODE(kernels::matvec_transposed(weights.view(), ConstSpan<float>(nullptr, rows), Span<float>(y), rows, cols, true), ErrorCode::NullPointer);
    EXPECT_CODE(kernels::rank1_accumulate(ConstSpan<float>(g), ConstSpan<float>(x), Span<float>(nullptr, rows * cols), rows, cols), ErrorCode::NullPointer);

    // An int8 view needs a finite, positive scale; an unknown type is no type.
    Tensor int8_weights(rng, NumericDataType::Int8, rows * cols);
    auto bad_scale = int8_weights.view();
    bad_scale.scale = 0.0F;
    EXPECT_CODE(kernels::matvec(bad_scale, bias.view(), ConstSpan<float>(x), Span<float>(y), rows, cols), ErrorCode::NumericError);
    EXPECT_CODE(kernels::matvec_transposed(bad_scale, ConstSpan<float>(g), Span<float>(y), rows, cols, false), ErrorCode::NumericError);
    bad_scale.scale = std::numeric_limits<float>::quiet_NaN();
    EXPECT_CODE(kernels::matvec_accumulate(bad_scale, ConstSpan<float>(x), Span<float>(y), rows, cols), ErrorCode::NumericError);
    auto bad_vector = int8_weights.view();
    bad_vector.scale = -1.0F;
    EXPECT_CODE(kernels::rank1_accumulate(ConstSpan<float>(g), bad_vector, Span<float>(y), rows, cols), ErrorCode::NumericError);
    auto unknown = weights.view();
    unknown.type = static_cast<NumericDataType>(9);
    EXPECT_CODE(kernels::matvec(unknown, bias.view(), ConstSpan<float>(x), Span<float>(y), rows, cols), ErrorCode::UnsupportedDataEncoding);
    EXPECT_CODE(kernels::matvec_transposed(unknown, ConstSpan<float>(g), Span<float>(y), rows, cols, false), ErrorCode::UnsupportedDataEncoding);

    // rows * cols that does not fit.
    const auto huge = std::numeric_limits<std::size_t>::max() / 2U + 1U;
    EXPECT_CODE(kernels::matvec(weights.view(), bias.view(), ConstSpan<float>(x), Span<float>(y), huge, 2), ErrorCode::OutOfBounds);
    EXPECT_CODE(kernels::matvec_transposed(weights.view(), ConstSpan<float>(g), Span<float>(y), huge, 2, false), ErrorCode::OutOfBounds);
    EXPECT_CODE(kernels::rank1_accumulate(ConstSpan<float>(g), ConstSpan<float>(x), Span<float>(y), huge, 2), ErrorCode::OutOfBounds);

    expect_same_floats(y, untouched, "outputs after rejected calls");

    // Spans may be longer than needed; the rest is left alone.
    auto long_y = untouched;
    EXPECT_OK(kernels::matvec(weights.view(), bias.view(), ConstSpan<float>(x), Span<float>(long_y), rows, cols));
    for (std::size_t i = rows; i < long_y.size(); ++i) {
        EXPECT_EQ(bits_of(long_y[i]), bits_of(7.0F));
    }
    auto long_out = untouched;
    EXPECT_OK(kernels::matvec_transposed(weights.view(), ConstSpan<float>(g), Span<float>(long_out), rows, cols, false));
    for (std::size_t i = cols; i < long_out.size(); ++i) {
        EXPECT_EQ(bits_of(long_out[i]), bits_of(7.0F));
    }
    // Nothing to do is not an error, also with empty spans.
    EXPECT_OK(kernels::matvec(ConstTypedTensorView {}, ConstTypedTensorView {}, ConstSpan<float>(), Span<float>(), 0, 0));
    EXPECT_OK(kernels::matvec_transposed(ConstTypedTensorView {}, ConstSpan<float>(), Span<float>(), 0, 0, false));
    EXPECT_OK(kernels::rank1_accumulate(ConstSpan<float>(), ConstSpan<float>(), Span<float>(), 0, 0));
}

// The Linear layer is these kernels: its float32 forward pass is matvec plus the fused activation,
// its backward pass matvec_transposed and rank1_accumulate.
void test_linear_layer_is_built_from_the_kernels()
{
    Rng rng(5);
    const std::uint32_t inputs = 37;
    const std::uint32_t outputs = 45; // more than one block of rows
    for (const auto type : kTypes) {
        const Tensor input(rng, type, inputs);
        const Tensor weights(rng, type, static_cast<std::size_t>(inputs) * outputs);
        const Tensor bias(rng, type, outputs);
        for (const auto activation : { ActivationKind::None, ActivationKind::Tanh }) {
            std::vector<float> sums(outputs, 0.0F);
            EXPECT_OK(kernels::matvec(weights.view(), bias.view(), input.view(), Span<float>(sums), outputs, inputs));
            EXPECT_OK(edgeist::activations::apply(activation, ConstSpan<float>(sums), Span<float>(sums)));
            std::vector<float> output(outputs, 0.0F);
            const MutableTypedTensorView out { edgeist::ByteSpan(reinterpret_cast<std::byte*>(output.data()), output.size() * sizeof(float)),
                NumericDataType::Float32, outputs, 1.0F };
            EXPECT_OK(edgeist::layers::LinearLayer::forward(input.view(), weights.view(), bias.view(), out, inputs, outputs, activation));
            // (With a float32 output also int8 inputs and weights are summed in float.)
            expect_same_floats(output, sums, "linear forward into float32, " + type_name(type));
        }

        const auto grad_output = random_floats(rng, outputs);
        std::vector<float> grad_input(inputs, 3.0F);
        std::vector<float> grad_weights(static_cast<std::size_t>(inputs) * outputs, 0.0F);
        std::vector<float> grad_bias(outputs, 0.0F);
        EXPECT_OK(edgeist::layers::LinearLayer::backward(input.view(), ConstSpan<float>(grad_output), weights.view(), Span<float>(grad_input),
            Span<float>(grad_weights), Span<float>(grad_bias), inputs, outputs, false));
        std::vector<float> expected_input(inputs, 3.0F);
        std::vector<float> expected_weights(grad_weights.size(), 0.0F);
        EXPECT_OK(kernels::matvec_transposed(weights.view(), ConstSpan<float>(grad_output), Span<float>(expected_input), outputs, inputs, false));
        EXPECT_OK(kernels::rank1_accumulate(ConstSpan<float>(grad_output), input.view(), Span<float>(expected_weights), outputs, inputs));
        expect_same_floats(grad_input, expected_input, "linear grad_input, " + type_name(type));
        expect_same_floats(grad_weights, expected_weights, "linear grad_weights, " + type_name(type));
        expect_same_floats(grad_bias, grad_output, "linear grad_bias, " + type_name(type));
    }
}

// How a recurrent gate uses the kernels: a = W_ih x + b_ih, then a += W_hh h, with the input
// in the tensor type and the state in float32.
void test_two_products_into_one_sum()
{
    Rng rng(6);
    const std::size_t hidden = 6;
    const std::size_t inputs = 5;
    for (const auto type : kTypes) {
        const Tensor w_ih(rng, type, hidden * inputs);
        const Tensor w_hh(rng, type, hidden * hidden);
        const Tensor b_ih(rng, type, hidden);
        const Tensor x(rng, type, inputs);
        const auto h = random_floats(rng, hidden);
        std::vector<float> gate(hidden, 0.0F);
        EXPECT_OK(kernels::matvec(w_ih.view(), b_ih.view(), x.view(), Span<float>(gate), hidden, inputs));
        EXPECT_OK(kernels::matvec_accumulate(w_hh.view(), ConstSpan<float>(h), Span<float>(gate), hidden, hidden));
        const auto first = reference_matvec(w_ih, decoded(b_ih), decoded(x), hidden, inputs);
        expect_same_floats(gate, reference_matvec(w_hh, first, h, hidden, hidden), "two products, " + type_name(type));
    }
}

} // namespace

int main()
{
    RUN_TEST(test_matvec_follows_its_contract);
    RUN_TEST(test_matvec_transposed_follows_its_contract);
    RUN_TEST(test_rank1_accumulate_follows_its_contract);
    RUN_TEST(test_sums_run_in_ascending_order);
    RUN_TEST(test_kernels_check_their_arguments);
    RUN_TEST(test_linear_layer_is_built_from_the_kernels);
    RUN_TEST(test_two_products_into_one_sum);
    return testsupport::finish("Edgeist matrix kernel");
}
