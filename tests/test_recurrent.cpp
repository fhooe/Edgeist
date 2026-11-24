// Recurrent layers: the LSTM and GRU kernels, models with them through ModelRuntime (state
// modes, partitions, memory), training with frozen recurrent layers and with truncated
// back-propagation through time, gradient clipping, and the same over the distributed stack.
// Reference model: tools/golden_recurrent.py; design: doc/recurrent_layers.md.
#include "random_tensors.hpp"
#include "test_support.hpp"

#include "edgeist/distributed/host_loopback.hpp"
#include "edgeist/distributed/node.hpp"
#include "edgeist/runtime/graph_plan.hpp"
#include "edgeist/runtime/recurrent_plan.hpp"

#include <limits>
#include <memory>
#include <thread>

namespace {

using namespace testsupport;
using edgeist::ActivationKind;
using edgeist::ConstSpan;
using edgeist::DataEncodingId;
using edgeist::ErrorCode;
using edgeist::ForwardMode;
using edgeist::LossKind;
using edgeist::OptimizerKind;
using edgeist::RecurrentStateMode;
using edgeist::RuntimeMode;
using edgeist::Span;
using edgeist::Status;
using edgeist::TrainingConfig;
using edgeist::layers::RecurrentKind;
using edgeist::layers::RecurrentLayer;
using edgeist::layers::RecurrentShape;
namespace act = edgeist::activations;

const std::array<DataEncodingId, 3> kEncodings { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 };
const std::array<NumericDataType, 3> kTypes { NumericDataType::Float32, NumericDataType::Float16, NumericDataType::Int8 };

auto encoding_name(DataEncodingId encoding) -> std::string
{
    return std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)));
}

auto kind_name(RecurrentKind kind) -> std::string
{
    return kind == RecurrentKind::Lstm ? "lstm" : "gru";
}

auto const_view(const std::vector<std::byte>& bytes, NumericDataType type, float scale) -> ConstTypedTensorView
{
    return { edgeist::ConstByteSpan(bytes.data(), bytes.size()), type, bytes.size() / edgeist::numeric_data_type_bytes(type), scale };
}

auto mutable_view(std::vector<std::byte>& bytes, NumericDataType type, float scale) -> MutableTypedTensorView
{
    return { edgeist::ByteSpan(bytes.data(), bytes.size()), type, bytes.size() / edgeist::numeric_data_type_bytes(type), scale };
}

auto encode(const std::vector<float>& values, NumericDataType type, float scale) -> std::vector<std::byte>
{
    std::vector<std::byte> bytes(edgeist::typed_tensor_bytes(values.size(), type));
    EXPECT_OK(edgeist::encode_float_span(ConstSpan<float>(values), mutable_view(bytes, type, scale)));
    return bytes;
}

auto decode(ConstTypedTensorView view) -> std::vector<float>
{
    std::vector<float> values(view.elements, 0.0F);
    EXPECT_OK(edgeist::decode_to_float_span(view, Span<float>(values)));
    return values;
}

auto decode(const std::vector<std::byte>& bytes, NumericDataType type, float scale) -> std::vector<float>
{
    return decode(const_view(bytes, type, scale));
}

void expect_status(Status status, ErrorCode code, const std::string& message_part, const std::string& name)
{
    if (status.code != code || status.message.find(message_part) == std::string_view::npos) {
        fail("status has the expected code and message", __FILE__, __LINE__,
            name + ": " + status_text(status) + ", expected " + std::string(edgeist::to_string(code)) + " with \"" + message_part + "\"");
    }
}

// --- A second implementation of the layers -----------------------------------------------------------
//
// Plain loops over decoded values, one vector per quantity and per time step, nothing shared
// with runtime/src/layers/recurrent_layer.cpp but the scalar gate functions of the activation
// module. Every float32 operation is written in the order that
// runtime/include/edgeist/runtime/layers/recurrent_layer.hpp documents, so the kernels must
// produce the same bits.

struct RefLayer {
    RecurrentKind kind { RecurrentKind::Lstm };
    std::size_t inputs { 0 };
    std::size_t hidden { 0 };
    std::size_t steps { 0 };
    bool sequences { false };
    std::vector<float> w_ih; // G*H rows of I
    std::vector<float> w_hh; // G*H rows of H
    std::vector<float> b_ih;
    std::vector<float> b_hh;

    [[nodiscard]] auto gates() const -> std::size_t { return kind == RecurrentKind::Lstm ? 4U : 3U; }
    [[nodiscard]] auto rows() const -> std::size_t { return gates() * hidden; }
    [[nodiscard]] auto shape() const -> RecurrentShape
    {
        return { kind, static_cast<std::uint32_t>(inputs), static_cast<std::uint32_t>(hidden), static_cast<std::uint32_t>(steps), sequences };
    }
};

// Decodes the parameter blocks of a layer: W_ih then W_hh, b_ih then b_hh.
auto make_ref_layer(RecurrentKind kind, std::size_t inputs, std::size_t hidden, std::size_t steps, bool sequences, ConstTypedTensorView weights,
    ConstTypedTensorView bias) -> RefLayer
{
    RefLayer layer { kind, inputs, hidden, steps, sequences, {}, {}, {}, {} };
    const auto read = [](ConstTypedTensorView view, std::size_t first, std::size_t count) {
        std::vector<float> values(count, 0.0F);
        for (std::size_t i = 0; i < count; ++i) {
            EXPECT_OK(edgeist::read_typed_value(view, first + i, values[i]));
        }
        return values;
    };
    const auto rows = layer.rows();
    layer.w_ih = read(weights, 0U, rows * inputs);
    layer.w_hh = read(weights, rows * inputs, rows * hidden);
    layer.b_ih = read(bias, 0U, rows);
    layer.b_hh = read(bias, rows, rows);
    return layer;
}

struct RefStep {
    std::vector<float> x;
    std::vector<float> h_before;
    std::vector<float> c_before;
    // LSTM: i, f, g, o. GRU: r, z, n and gh = W_hn h + b_hn.
    std::vector<float> i, f, g, o;
    std::vector<float> r, z, n, gh;
};

struct RefState {
    std::vector<float> h;
    std::vector<float> c;
};

struct RefForward {
    std::vector<float> rows; // the hidden state after every step, T * H values, not rounded
    std::vector<RefStep> steps;

    // What the layer writes into its output tensor, before it is stored in the tensor's type.
    [[nodiscard]] auto output(const RefLayer& layer) const -> std::vector<float>
    {
        return layer.sequences ? rows : std::vector<float>(rows.end() - static_cast<std::ptrdiff_t>(layer.hidden), rows.end());
    }
};

// ((b_ih[row] + W_ih[row] x) + W_hh[row] h) + b_hh[row]
auto ref_gate_sum(const RefLayer& layer, std::size_t row, const std::vector<float>& x, const std::vector<float>& h) -> float
{
    float acc = layer.b_ih[row];
    for (std::size_t k = 0; k < layer.inputs; ++k) {
        acc += x[k] * layer.w_ih[row * layer.inputs + k];
    }
    for (std::size_t k = 0; k < layer.hidden; ++k) {
        acc += h[k] * layer.w_hh[row * layer.hidden + k];
    }
    acc += layer.b_hh[row];
    return acc;
}

auto ref_forward(const RefLayer& layer, const std::vector<float>& input, RefState& state) -> RefForward
{
    const auto hidden = layer.hidden;
    RefForward run;
    for (std::size_t t = 0; t < layer.steps; ++t) {
        RefStep step;
        step.x.assign(input.begin() + static_cast<std::ptrdiff_t>(t * layer.inputs), input.begin() + static_cast<std::ptrdiff_t>((t + 1U) * layer.inputs));
        step.h_before = state.h;
        step.c_before = state.c;
        std::vector<float> h_after(hidden, 0.0F);
        if (layer.kind == RecurrentKind::Lstm) {
            std::vector<float> c_after(hidden, 0.0F);
            for (std::size_t j = 0; j < hidden; ++j) {
                step.i.push_back(act::sigmoid(ref_gate_sum(layer, j, step.x, state.h)));
                step.f.push_back(act::sigmoid(ref_gate_sum(layer, hidden + j, step.x, state.h)));
                step.g.push_back(act::tanh(ref_gate_sum(layer, 2U * hidden + j, step.x, state.h)));
                step.o.push_back(act::sigmoid(ref_gate_sum(layer, 3U * hidden + j, step.x, state.h)));
                c_after[j] = step.f[j] * state.c[j] + step.i[j] * step.g[j];
                h_after[j] = step.o[j] * act::tanh(c_after[j]);
            }
            state.c = c_after;
        } else {
            for (std::size_t j = 0; j < hidden; ++j) {
                step.r.push_back(act::sigmoid(ref_gate_sum(layer, j, step.x, state.h)));
                step.z.push_back(act::sigmoid(ref_gate_sum(layer, hidden + j, step.x, state.h)));
                const std::size_t row = 2U * hidden + j;
                float from_input = layer.b_ih[row];
                for (std::size_t k = 0; k < layer.inputs; ++k) {
                    from_input += step.x[k] * layer.w_ih[row * layer.inputs + k];
                }
                float from_state = layer.b_hh[row];
                for (std::size_t k = 0; k < hidden; ++k) {
                    from_state += state.h[k] * layer.w_hh[row * hidden + k];
                }
                step.gh.push_back(from_state);
                step.n.push_back(act::tanh(from_input + step.r[j] * from_state));
                h_after[j] = (1.0F - step.z[j]) * step.n[j] + step.z[j] * state.h[j];
            }
        }
        state.h = h_after;
        run.rows.insert(run.rows.end(), h_after.begin(), h_after.end());
        run.steps.push_back(std::move(step));
    }
    return run;
}

struct RefGradients {
    std::vector<float> input; // T * I
    std::vector<float> weights; // W_ih then W_hh
    std::vector<float> bias; // b_ih then b_hh
};

// gradient * slope, and +0 where the slope is zero (activations.hpp).
auto times_slope(float gradient, float slope) -> float
{
    return slope == 0.0F ? 0.0F : gradient * slope;
}

// Truncated BPTT over the last min(window, T) steps. `into` holds the parameter gradients
// that the new ones are added to.
auto ref_backward(const RefLayer& layer, const RefForward& run, const std::vector<float>& grad_output, std::size_t window, bool input_gradient,
    RefGradients into) -> RefGradients
{
    const auto hidden = layer.hidden;
    const auto inputs = layer.inputs;
    const auto rows = layer.rows();
    const std::size_t first = layer.steps - std::min(window, layer.steps);
    RefGradients out = std::move(into);
    out.input.assign(layer.steps * inputs, 0.0F);
    std::vector<float> dh(hidden, 0.0F);
    std::vector<float> dc(hidden, 0.0F);
    for (std::size_t t = layer.steps; t-- > first;) {
        const auto& step = run.steps[t];
        const bool has_output_gradient = layer.sequences || t + 1U == layer.steps;
        const std::size_t output_row = layer.sequences ? t * hidden : 0U;
        std::vector<float> d_input(rows, 0.0F); // gradients at the sums on the side of W_ih
        std::vector<float> d_state(rows, 0.0F); // and on the side of W_hh
        std::vector<float> direct(hidden, 0.0F); // part of the gradient at h_before that does not pass W_hh
        for (std::size_t j = 0; j < hidden; ++j) {
            const float dh_j = has_output_gradient ? dh[j] + grad_output[output_row + j] : dh[j];
            if (layer.kind == RecurrentKind::Lstm) {
                const float tanh_c = act::tanh(step.f[j] * step.c_before[j] + step.i[j] * step.g[j]);
                const float dc_j = dc[j] + (dh_j * step.o[j]) * act::tanh_derivative(tanh_c);
                d_input[j] = times_slope(dc_j * step.g[j], act::sigmoid_derivative(step.i[j]));
                d_input[hidden + j] = times_slope(dc_j * step.c_before[j], act::sigmoid_derivative(step.f[j]));
                d_input[2U * hidden + j] = times_slope(dc_j * step.i[j], act::tanh_derivative(step.g[j]));
                d_input[3U * hidden + j] = times_slope(dh_j * tanh_c, act::sigmoid_derivative(step.o[j]));
                dc[j] = dc_j * step.f[j];
            } else {
                const float dn = times_slope(dh_j * (1.0F - step.z[j]), act::tanh_derivative(step.n[j]));
                d_input[2U * hidden + j] = dn;
                d_input[hidden + j] = times_slope(dh_j * (step.h_before[j] - step.n[j]), act::sigmoid_derivative(step.z[j]));
                d_input[j] = times_slope(dn * step.gh[j], act::sigmoid_derivative(step.r[j]));
                d_state[2U * hidden + j] = dn * step.r[j];
                direct[j] = dh_j * step.z[j];
            }
        }
        if (layer.kind == RecurrentKind::Lstm) {
            d_state = d_input;
        } else {
            std::copy(d_input.begin(), d_input.begin() + static_cast<std::ptrdiff_t>(2U * hidden), d_state.begin());
        }
        for (std::size_t row = 0; row < rows; ++row) {
            out.bias[row] += d_input[row];
            out.bias[rows + row] += d_state[row];
            for (std::size_t k = 0; k < inputs; ++k) {
                out.weights[row * inputs + k] += d_input[row] * step.x[k];
            }
            for (std::size_t k = 0; k < hidden; ++k) {
                out.weights[rows * inputs + row * hidden + k] += d_state[row] * step.h_before[k];
            }
        }
        if (input_gradient) {
            for (std::size_t k = 0; k < inputs; ++k) {
                float acc = 0.0F;
                for (std::size_t row = 0; row < rows; ++row) {
                    acc += d_input[row] * layer.w_ih[row * inputs + k];
                }
                out.input[t * inputs + k] = acc;
            }
        }
        for (std::size_t k = 0; k < hidden; ++k) {
            float acc = direct[k];
            for (std::size_t row = 0; row < rows; ++row) {
                acc += d_state[row] * layer.w_hh[row * hidden + k];
            }
            dh[k] = acc;
        }
    }
    return out;
}

auto zero_gradients(const RefLayer& layer) -> RefGradients
{
    return { {}, std::vector<float>(layer.rows() * (layer.inputs + layer.hidden), 0.0F), std::vector<float>(2U * layer.rows(), 0.0F) };
}

// --- The kernels ---------------------------------------------------------------------------------------

// Everything a call of the kernels needs, in buffers of exactly the documented sizes.
struct KernelCall {
    RecurrentShape shape;
    std::vector<float> state;
    std::vector<float> scratch;
    std::vector<float> cache;
    std::uint32_t cached_steps { 0 };

    KernelCall(RecurrentShape shape_, std::uint32_t cached_steps_)
        : shape(shape_)
        , state(RecurrentLayer::state_elements(shape_.kind, shape_.hidden_size), 0.0F)
        // The contents of the scratch do not matter: start from values that would show.
        , scratch(RecurrentLayer::backward_scratch_elements(shape_.kind, shape_.hidden_size), std::numeric_limits<float>::quiet_NaN())
        , cache(cached_steps_ * RecurrentLayer::cache_elements_per_step(shape_.kind, shape_.hidden_size), std::numeric_limits<float>::quiet_NaN())
        , cached_steps(cached_steps_)
    {
    }

    [[nodiscard]] auto output_elements() const -> std::size_t
    {
        return static_cast<std::size_t>(shape.return_sequences ? shape.time_steps : 1U) * shape.hidden_size;
    }

    auto forward(ConstTypedTensorView input, ConstTypedTensorView weights, ConstTypedTensorView bias, MutableTypedTensorView output) -> Status
    {
        return RecurrentLayer::forward(shape, input, weights, bias, Span<float>(state),
            Span<float>(scratch.data(), RecurrentLayer::forward_scratch_elements(shape.kind, shape.hidden_size)), output, Span<float>(cache), cached_steps);
    }

    auto backward(ConstTypedTensorView input, const std::vector<float>& grad_output, ConstTypedTensorView weights, RefGradients& gradients, bool accumulate,
        bool input_gradient = true) -> Status
    {
        gradients.input.assign(static_cast<std::size_t>(shape.time_steps) * shape.input_size, std::numeric_limits<float>::quiet_NaN());
        return RecurrentLayer::backward(shape, input, ConstSpan<float>(grad_output), weights, ConstSpan<float>(cache), cached_steps, Span<float>(scratch),
            Span<float>(gradients.input), Span<float>(gradients.weights), Span<float>(gradients.bias), accumulate, input_gradient);
    }
};

auto float_bytes(const std::vector<float>& values) -> std::vector<std::byte>
{
    return encode(values, NumericDataType::Float32, 1.0F);
}

auto grad_pattern(std::size_t count) -> std::vector<float>
{
    // grad_pattern() of tools/golden_activations.py: non-zero multiples of 1/4 of both signs.
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = (i % 2U == 0U ? 1.0F : -1.0F) * static_cast<float>((i * 5U) % 7U + 1U) / 4.0F;
    }
    return out;
}

void test_kernels_python_golden()
{
    const auto golden = run_python_case("rnn_kernels");
    struct Shape {
        const char* name;
        std::uint32_t inputs, hidden, steps;
    };
    for (const auto kind : { RecurrentKind::Lstm, RecurrentKind::Gru }) {
        const std::size_t gates = RecurrentLayer::gate_count(kind);
        for (const auto& s : { Shape { "step", 3, 4, 1 }, Shape { "seq", 3, 4, 5 } }) {
            const std::string prefix = kind_name(kind) + "_" + s.name;
            const auto weights = float_bytes(exact_params(gates * s.hidden * (s.inputs + s.hidden), 1));
            const auto bias = float_bytes(exact_params(2U * gates * s.hidden, 2));
            const auto w = const_view(weights, NumericDataType::Float32, 1.0F);
            const auto b = const_view(bias, NumericDataType::Float32, 1.0F);
            const auto first = float_bytes(exact_inputs(static_cast<std::size_t>(s.steps) * s.inputs, 0));
            const auto second = float_bytes(exact_inputs(static_cast<std::size_t>(s.steps) * s.inputs, 1));

            // The whole sequence and the last step, from a zero state; then a second call that
            // continues from the state of the first.
            KernelCall all({ kind, s.inputs, s.hidden, s.steps, true }, 0U);
            std::vector<std::byte> rows(all.output_elements() * sizeof(float));
            EXPECT_OK(all.forward(const_view(first, NumericDataType::Float32, 1.0F), w, b, mutable_view(rows, NumericDataType::Float32, 1.0F)));
            expect_vector_near(decode(rows, NumericDataType::Float32, 1.0F), require_key(golden, prefix + "_all"), 1.0e-6, prefix + " all");
            KernelCall last({ kind, s.inputs, s.hidden, s.steps, false }, 0U);
            std::vector<std::byte> row(last.output_elements() * sizeof(float));
            EXPECT_OK(last.forward(const_view(first, NumericDataType::Float32, 1.0F), w, b, mutable_view(row, NumericDataType::Float32, 1.0F)));
            expect_vector_near(decode(row, NumericDataType::Float32, 1.0F), require_key(golden, prefix + "_last"), 1.0e-6, prefix + " last");
            expect_vector_near(last.state, require_key(golden, prefix + "_state"), 1.0e-6, prefix + " state");
            expect_same_bits(last.state, all.state, prefix + " state with and without the sequence");
            EXPECT_OK(last.forward(const_view(second, NumericDataType::Float32, 1.0F), w, b, mutable_view(row, NumericDataType::Float32, 1.0F)));
            expect_vector_near(decode(row, NumericDataType::Float32, 1.0F), require_key(golden, prefix + "_next_last"), 1.0e-6, prefix + " next last");
            expect_vector_near(last.state, require_key(golden, prefix + "_next_state"), 1.0e-6, prefix + " next state");
        }

        // Gradients of the sequence shape for several windows.
        const std::uint32_t inputs = 3;
        const std::uint32_t hidden = 4;
        const std::uint32_t steps = 5;
        const auto weights = float_bytes(exact_params(gates * hidden * (inputs + hidden), 1));
        const auto bias = float_bytes(exact_params(2U * gates * hidden, 2));
        const auto w = const_view(weights, NumericDataType::Float32, 1.0F);
        const auto b = const_view(bias, NumericDataType::Float32, 1.0F);
        const auto x = float_bytes(exact_inputs(static_cast<std::size_t>(steps) * inputs, 0));
        for (const bool sequences : { true, false }) {
            for (const std::uint32_t window : { 1U, 2U, 5U, 8U }) {
                const std::string prefix = kind_name(kind) + "_seq_k" + std::to_string(window) + (sequences ? "_all" : "_last");
                KernelCall call({ kind, inputs, hidden, steps, sequences }, RecurrentLayer::cached_steps(steps, window));
                std::vector<std::byte> out(call.output_elements() * sizeof(float));
                EXPECT_OK(call.forward(const_view(x, NumericDataType::Float32, 1.0F), w, b, mutable_view(out, NumericDataType::Float32, 1.0F)));
                RefGradients gradients { {}, std::vector<float>(weights.size() / sizeof(float), 0.0F), std::vector<float>(bias.size() / sizeof(float), 0.0F) };
                EXPECT_OK(call.backward(const_view(x, NumericDataType::Float32, 1.0F), grad_pattern(call.output_elements()), w, gradients, true));
                expect_vector_near(gradients.input, require_key(golden, prefix + "_grad_input"), 1.0e-6, prefix + " grad_input");
                expect_vector_near(gradients.weights, require_key(golden, prefix + "_grad_weights"), 1.0e-6, prefix + " grad_weights");
                expect_vector_near(gradients.bias, require_key(golden, prefix + "_grad_bias"), 1.0e-6, prefix + " grad_bias");
            }
        }

        // Input, output and parameters in fp16 and int8; the golden samples have no value on a rounding tie.
        for (const auto type : { NumericDataType::Float16, NumericDataType::Int8 }) {
            const std::string key = kind_name(kind) + "_seq_" + type_name(type);
            const float scale = type == NumericDataType::Int8 ? kTestParamScale : 1.0F;
            const auto typed_weights = encode(exact_params(gates * hidden * (inputs + hidden), 1), type, scale);
            const auto typed_bias = encode(exact_params(2U * gates * hidden, 2), type, scale);
            std::vector<float> outputs;
            std::vector<float> fp32_outputs;
            for (const double sample : require_key(golden, key + "_samples")) {
                const auto values = exact_inputs(static_cast<std::size_t>(steps) * inputs, static_cast<std::size_t>(sample));
                const auto typed_input = encode(values, type, scale);
                KernelCall call({ kind, inputs, hidden, steps, true }, 0U);
                std::vector<std::byte> out(edgeist::typed_tensor_bytes(call.output_elements(), type));
                EXPECT_OK(call.forward(const_view(typed_input, type, scale), const_view(typed_weights, type, scale), const_view(typed_bias, type, scale),
                    mutable_view(out, type, scale)));
                const auto decoded = decode(out, type, scale);
                outputs.insert(outputs.end(), decoded.begin(), decoded.end());
                KernelCall reference({ kind, inputs, hidden, steps, true }, 0U);
                std::vector<std::byte> exact(call.output_elements() * sizeof(float));
                EXPECT_OK(reference.forward(const_view(float_bytes(values), NumericDataType::Float32, 1.0F), w, b, mutable_view(exact, NumericDataType::Float32, 1.0F)));
                const auto exact_values = decode(exact, NumericDataType::Float32, 1.0F);
                fp32_outputs.insert(fp32_outputs.end(), exact_values.begin(), exact_values.end());
                // The state is float32 whatever the tensors are: it is the fp32 state, because
                // these inputs and parameters are exact in every type.
                expect_same_bits(call.state, reference.state, key + " state is not rounded");
            }
            expect_vector_near(outputs, require_key(golden, key), 1.0e-6, key);
            bool differs = false;
            for (std::size_t i = 0; i < outputs.size(); ++i) {
                differs = differs || outputs[i] != fp32_outputs[i];
            }
            EXPECT_TRUE(differs); // the output really is stored in the lower precision
        }
    }
}

// Random layers of every size and type against the second implementation, bit for bit.
void test_kernels_equal_a_second_implementation()
{
    Rng rng(19);
    std::size_t lstm_layers = 0;
    std::size_t truncated = 0;
    std::size_t mixed_types = 0;
    for (std::size_t round = 0; round < 150; ++round) {
        const auto kind = rng.chance(50) ? RecurrentKind::Lstm : RecurrentKind::Gru;
        const std::uint32_t inputs = rng.range(1, 7);
        const std::uint32_t hidden = rng.range(1, 6);
        const std::uint32_t steps = rng.range(1, 7);
        const bool sequences = rng.chance(50);
        const std::string name = "round " + std::to_string(round) + " " + kind_name(kind) + " I" + std::to_string(inputs) + " H" + std::to_string(hidden)
            + " T" + std::to_string(steps) + (sequences ? " seq" : " last");
        const std::size_t gates = RecurrentLayer::gate_count(kind);
        // The runtime uses one type for everything; the kernels take any combination.
        const auto parameter_type = rng.pick(kTypes);
        const bool uniform = rng.chance(60);
        const auto input_type = uniform ? parameter_type : rng.pick(kTypes);
        const auto output_type = uniform ? parameter_type : rng.pick(kTypes);
        mixed_types += (input_type != parameter_type || output_type != parameter_type) ? 1U : 0U;
        const Tensor weights(rng, parameter_type, gates * hidden * (inputs + hidden));
        const Tensor bias(rng, rng.chance(80) ? parameter_type : NumericDataType::Float32, 2U * gates * hidden);
        const Tensor input(rng, input_type, static_cast<std::size_t>(steps) * inputs);
        const auto layer = make_ref_layer(kind, inputs, hidden, steps, sequences, weights.view(), bias.view());
        const std::uint32_t window = rng.chance(30) ? steps : rng.range(1, steps);
        lstm_layers += kind == RecurrentKind::Lstm ? 1U : 0U;
        truncated += window < steps ? 1U : 0U;

        KernelCall call(layer.shape(), window);
        RefState state { std::vector<float>(hidden, 0.0F), std::vector<float>(hidden, 0.0F) };
        if (rng.chance(50)) {
            // Continue from a state that an earlier call left.
            state.h = random_floats(rng, hidden);
            state.c = random_floats(rng, hidden);
            std::copy(state.h.begin(), state.h.end(), call.state.begin());
            if (kind == RecurrentKind::Lstm) {
                std::copy(state.c.begin(), state.c.end(), call.state.begin() + static_cast<std::ptrdiff_t>(hidden));
            }
        }
        const float output_scale = output_type == NumericDataType::Int8 ? rng.pick(kScales) : 1.0F;
        std::vector<std::byte> output(edgeist::typed_tensor_bytes(call.output_elements(), output_type));
        EXPECT_OK(call.forward(input.view(), weights.view(), bias.view(), mutable_view(output, output_type, output_scale)));
        const auto run = ref_forward(layer, decode(input.view()), state);
        expect_same_bytes(output, encode(run.output(layer), output_type, output_scale), name + ", output");
        auto expected_state = state.h;
        if (kind == RecurrentKind::Lstm) {
            expected_state.insert(expected_state.end(), state.c.begin(), state.c.end());
        }
        expect_same_floats(call.state, expected_state, name + ", state");

        // The cache changes nothing about the forward pass.
        KernelCall plain(layer.shape(), 0U);
        plain.state = call.state;
        std::vector<std::byte> again(output.size());
        EXPECT_OK(plain.forward(input.view(), weights.view(), bias.view(), mutable_view(again, output_type, output_scale)));
        KernelCall cached(layer.shape(), steps);
        cached.state = call.state;
        std::vector<std::byte> once_more(output.size());
        EXPECT_OK(cached.forward(input.view(), weights.view(), bias.view(), mutable_view(once_more, output_type, output_scale)));
        expect_same_bytes(again, once_more, name + ", forward with and without a cache");
        expect_same_floats(plain.state, cached.state, name + ", state with and without a cache");

        // Backward through the window: all gradients, added to what the spans hold.
        const auto grad_output = random_floats(rng, call.output_elements());
        RefGradients start = zero_gradients(layer);
        start.weights = random_floats(rng, start.weights.size());
        start.bias = random_floats(rng, start.bias.size());
        RefGradients actual = start;
        EXPECT_OK(call.backward(input.view(), grad_output, weights.view(), actual, true));
        const auto expected = ref_backward(layer, run, grad_output, window, true, start);
        expect_same_floats(actual.input, expected.input, name + ", grad_input, window " + std::to_string(window));
        expect_same_floats(actual.weights, expected.weights, name + ", grad_weights, window " + std::to_string(window));
        expect_same_floats(actual.bias, expected.bias, name + ", grad_bias, window " + std::to_string(window));
        // Steps in front of the window get no gradient.
        for (std::size_t i = 0; i < static_cast<std::size_t>(steps - window) * inputs; ++i) {
            EXPECT_TRUE(bits_of(actual.input[i]) == 0U);
        }

        // accumulate = false starts from zero, and without input_gradient the input gets zeros
        // while the parameter gradients stay the same.
        RefGradients fresh = start;
        EXPECT_OK(call.backward(input.view(), grad_output, weights.view(), fresh, false, false));
        const auto from_zero = ref_backward(layer, run, grad_output, window, false, zero_gradients(layer));
        expect_same_floats(fresh.weights, from_zero.weights, name + ", grad_weights without accumulation");
        expect_same_floats(fresh.bias, from_zero.bias, name + ", grad_bias without accumulation");
        expect_same_floats(fresh.input, std::vector<float>(fresh.input.size(), 0.0F), name + ", grad_input when it is not asked for");
    }
    EXPECT_TRUE(lstm_layers >= 40U && lstm_layers <= 110U);
    EXPECT_TRUE(truncated >= 40U);
    EXPECT_TRUE(mixed_types >= 20U);
    std::cout << "    150 random layers, " << lstm_layers << " LSTM, " << truncated << " with a window shorter than the sequence, " << mixed_types
              << " with mixed tensor types\n";
}

void test_kernels_check_their_arguments()
{
    const RecurrentShape shape { RecurrentKind::Lstm, 3, 2, 4, true };
    const auto weights = float_bytes(exact_params(4U * 2U * (3U + 2U), 1));
    const auto bias = float_bytes(exact_params(2U * 4U * 2U, 2));
    const auto input = float_bytes(exact_inputs(12, 0));
    const auto w = const_view(weights, NumericDataType::Float32, 1.0F);
    const auto b = const_view(bias, NumericDataType::Float32, 1.0F);
    const auto x = const_view(input, NumericDataType::Float32, 1.0F);
    std::vector<std::byte> output(8U * sizeof(float), std::byte { 0x5A });
    const auto untouched_output = output;
    std::vector<float> state(4, 7.0F);
    std::vector<float> scratch(12, 0.0F);
    std::vector<float> cache(4U * 12U, 9.0F);
    const auto out = [&output] { return mutable_view(output, NumericDataType::Float32, 1.0F); };
    const auto forward = [&](RecurrentShape s, ConstTypedTensorView in, ConstTypedTensorView wv, ConstTypedTensorView bv, Span<float> st, Span<float> sc,
                             Span<float> ca, std::uint32_t steps) { return RecurrentLayer::forward(s, in, wv, bv, st, sc, out(), ca, steps); };

    EXPECT_OK(forward(shape, x, w, b, Span<float>(state), Span<float>(scratch.data(), 8), Span<float>(), 0));
    output = untouched_output;
    state.assign(4, 7.0F);
    for (const auto& bad : { RecurrentShape { RecurrentKind::Lstm, 0, 2, 4, true }, RecurrentShape { RecurrentKind::Lstm, 3, 0, 4, true },
             RecurrentShape { RecurrentKind::Gru, 3, 2, 0, true } }) {
        EXPECT_CODE(forward(bad, x, w, b, Span<float>(state), Span<float>(scratch), Span<float>(), 0), ErrorCode::ShapeMismatch);
    }
    EXPECT_CODE(forward({ static_cast<RecurrentKind>(7), 3, 2, 4, true }, x, w, b, Span<float>(state), Span<float>(scratch), Span<float>(), 0),
        ErrorCode::InvalidArgument);
    EXPECT_CODE(forward(shape, x, w, b, Span<float>(state), Span<float>(scratch), Span<float>(cache), 5), ErrorCode::InvalidArgument); // more than T steps
    EXPECT_CODE(forward(shape, x, w, b, Span<float>(state.data(), 3), Span<float>(scratch), Span<float>(), 0), ErrorCode::BufferTooSmall);
    EXPECT_CODE(forward(shape, x, w, b, Span<float>(), Span<float>(scratch), Span<float>(), 0), ErrorCode::BufferTooSmall);
    EXPECT_CODE(forward(shape, x, w, b, Span<float>(nullptr, 4), Span<float>(scratch), Span<float>(), 0), ErrorCode::NullPointer);
    EXPECT_CODE(forward(shape, x, w, b, Span<float>(state), Span<float>(scratch.data(), 7), Span<float>(), 0), ErrorCode::BufferTooSmall);
    EXPECT_CODE(forward(shape, x, w, b, Span<float>(state), Span<float>(scratch), Span<float>(cache.data(), 23), 2), ErrorCode::BufferTooSmall);
    EXPECT_CODE(forward(shape, x, w, b, Span<float>(state), Span<float>(scratch), Span<float>(), 1), ErrorCode::BufferTooSmall);
    // Views that are too short for the shape.
    auto short_input = x;
    short_input.bytes = short_input.bytes.subspan(0, 11U * sizeof(float));
    EXPECT_TRUE(!forward(shape, short_input, w, b, Span<float>(state), Span<float>(scratch), Span<float>(), 0).ok());
    auto short_weights = w;
    short_weights.bytes = short_weights.bytes.subspan(0, 39U * sizeof(float));
    EXPECT_TRUE(!forward(shape, x, short_weights, b, Span<float>(state), Span<float>(scratch), Span<float>(), 0).ok());
    auto short_bias = b;
    short_bias.bytes = short_bias.bytes.subspan(0, 15U * sizeof(float));
    EXPECT_TRUE(!forward(shape, x, w, short_bias, Span<float>(state), Span<float>(scratch), Span<float>(), 0).ok());
    std::vector<std::byte> small_output(7U * sizeof(float));
    EXPECT_TRUE(!RecurrentLayer::forward(shape, x, w, b, Span<float>(state), Span<float>(scratch), mutable_view(small_output, NumericDataType::Float32, 1.0F)).ok());
    // An int8 view without a usable scale.
    const std::vector<std::byte> quantised(40);
    EXPECT_TRUE(!forward(shape, x, const_view(quantised, NumericDataType::Int8, 0.0F), b, Span<float>(state), Span<float>(scratch), Span<float>(), 0).ok());
    // Nothing was written by any of the refused calls.
    EXPECT_TRUE(output == untouched_output);
    expect_same_bits(state, std::vector<float>(4, 7.0F), "state after refused calls");
    expect_same_bits(cache, std::vector<float>(cache.size(), 9.0F), "cache after refused calls");

    // Backward.
    EXPECT_OK(forward(shape, x, w, b, Span<float>(state), Span<float>(scratch), Span<float>(cache), 4));
    const auto grad_output = grad_pattern(8);
    std::vector<float> grad_input(12, 3.0F);
    std::vector<float> grad_weights(40, 3.0F);
    std::vector<float> grad_bias(16, 3.0F);
    const auto backward = [&](RecurrentShape s, ConstSpan<float> go, ConstSpan<float> ca, std::uint32_t steps, Span<float> sc, Span<float> gi, Span<float> gw,
                              Span<float> gb) { return RecurrentLayer::backward(s, x, go, w, ca, steps, sc, gi, gw, gb, true); };
    const ConstSpan<float> go(grad_output);
    const ConstSpan<float> ca(cache);
    EXPECT_CODE(backward(shape, go, ca, 0, Span<float>(scratch), Span<float>(grad_input), Span<float>(grad_weights), Span<float>(grad_bias)),
        ErrorCode::InvalidArgument);
    EXPECT_CODE(backward(shape, go, ca, 5, Span<float>(scratch), Span<float>(grad_input), Span<float>(grad_weights), Span<float>(grad_bias)),
        ErrorCode::InvalidArgument);
    EXPECT_CODE(backward({ RecurrentKind::Lstm, 3, 2, 0, true }, go, ca, 1, Span<float>(scratch), Span<float>(grad_input), Span<float>(grad_weights),
                    Span<float>(grad_bias)),
        ErrorCode::ShapeMismatch);
    EXPECT_CODE(backward(shape, ConstSpan<float>(grad_output.data(), 7), ca, 4, Span<float>(scratch), Span<float>(grad_input), Span<float>(grad_weights),
                    Span<float>(grad_bias)),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(backward(shape, go, ConstSpan<float>(cache.data(), 47), 4, Span<float>(scratch), Span<float>(grad_input), Span<float>(grad_weights),
                    Span<float>(grad_bias)),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(backward(shape, go, ca, 4, Span<float>(scratch.data(), 11), Span<float>(grad_input), Span<float>(grad_weights), Span<float>(grad_bias)),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(backward(shape, go, ca, 4, Span<float>(scratch), Span<float>(grad_input.data(), 11), Span<float>(grad_weights), Span<float>(grad_bias)),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(backward(shape, go, ca, 4, Span<float>(scratch), Span<float>(grad_input), Span<float>(grad_weights.data(), 39), Span<float>(grad_bias)),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(backward(shape, go, ca, 4, Span<float>(scratch), Span<float>(grad_input), Span<float>(grad_weights), Span<float>(grad_bias.data(), 15)),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(backward(shape, go, ca, 4, Span<float>(scratch), Span<float>(grad_input), Span<float>(nullptr, 40), Span<float>(grad_bias)),
        ErrorCode::NullPointer);
    expect_same_bits(grad_input, std::vector<float>(12, 3.0F), "grad_input after refused calls");
    expect_same_bits(grad_weights, std::vector<float>(40, 3.0F), "grad_weights after refused calls");
    expect_same_bits(grad_bias, std::vector<float>(16, 3.0F), "grad_bias after refused calls");
    EXPECT_OK(backward(shape, go, ca, 4, Span<float>(scratch), Span<float>(grad_input), Span<float>(grad_weights), Span<float>(grad_bias)));

    // The sizes that the callers plan with.
    EXPECT_EQ(RecurrentLayer::gate_count(RecurrentKind::Lstm), 4U);
    EXPECT_EQ(RecurrentLayer::gate_count(RecurrentKind::Gru), 3U);
    EXPECT_EQ(RecurrentLayer::state_elements(RecurrentKind::Lstm, 64), 128U);
    EXPECT_EQ(RecurrentLayer::state_elements(RecurrentKind::Gru, 64), 64U);
    EXPECT_EQ(RecurrentLayer::forward_scratch_elements(RecurrentKind::Lstm, 64), 256U);
    EXPECT_EQ(RecurrentLayer::forward_scratch_elements(RecurrentKind::Gru, 64), 256U);
    EXPECT_EQ(RecurrentLayer::backward_scratch_elements(RecurrentKind::Lstm, 64), 384U);
    EXPECT_EQ(RecurrentLayer::backward_scratch_elements(RecurrentKind::Gru, 64), 320U);
    EXPECT_EQ(RecurrentLayer::cache_elements_per_step(RecurrentKind::Lstm, 64), 384U);
    EXPECT_EQ(RecurrentLayer::cache_elements_per_step(RecurrentKind::Gru, 64), 320U);
    EXPECT_EQ(RecurrentLayer::cached_steps(128, 0), 0U);
    EXPECT_EQ(RecurrentLayer::cached_steps(128, 16), 16U);
    EXPECT_EQ(RecurrentLayer::cached_steps(128, 128), 128U);
    EXPECT_EQ(RecurrentLayer::cached_steps(128, 4000000000U), 128U);
}

// --- Models ------------------------------------------------------------------------------------------

struct Network {
    const char* name; // key in tools/golden_recurrent.py
    std::vector<LayerSpec> spec;
    LossKind loss;
    TargetMode targets;
    bool typed; // fp16 and int8 golden outputs exist
};

// NETWORKS of tools/golden_recurrent.py, layer by layer.
auto networks() -> const std::vector<Network>&
{
    static const std::vector<Network> all {
        // The last hidden state into a classifier.
        { "lstm_cls", { lstm(3, 4, 5), linear(4, 3), softmax(3) }, LossKind::CrossEntropy, TargetMode::OneHot, false },
        { "gru_cls", { gru(3, 4, 5), linear(4, 3) }, LossKind::SoftmaxCrossEntropy, TargetMode::OneHot, true },
        // One time step.
        { "lstm_step", { lstm(3, 4, 1), linear(4, 2) }, LossKind::MeanSquaredError, TargetMode::Regression, true },
        { "gru_step", { gru(3, 4, 1) }, LossKind::MeanSquaredError, TargetMode::Regression, true },
        // The whole sequence into a Linear layer, and a recurrent layer as the last layer.
        { "lstm_seq", { lstm(2, 3, 4).sequences(), linear(12, 2) }, LossKind::MeanSquaredError, TargetMode::Regression, true },
        { "gru_seq", { gru(2, 3, 4).sequences() }, LossKind::MeanSquaredError, TargetMode::Regression, true },
        // Stacked layers: all but the last return the sequence.
        { "lstm_stack", { lstm(2, 3, 4).sequences(), lstm(3, 2, 4), linear(2, 2) }, LossKind::MeanSquaredError, TargetMode::Regression, true },
        { "mixed_stack", { gru(2, 4, 5).sequences(), lstm(4, 3, 5).sequences(), gru(3, 2, 5), linear(2, 3), softmax(3) }, LossKind::CrossEntropy,
            TargetMode::OneHot, false },
        // A trained layer in front of a recurrent layer.
        { "front_gru", { linear(6, 6).fused(ActivationKind::Tanh), gru(2, 3, 3), linear(3, 2) }, LossKind::MeanSquaredError, TargetMode::Regression, false },
        { "front_lstm", { linear(4, 8), lstm(2, 3, 4).sequences(), linear(12, 1) }, LossKind::SigmoidBinaryCrossEntropy, TargetMode::Binary, false },
        // A recurrent layer inside a skip connection: x + GRU(x) over the sequence.
        { "skip_gru", { linear(4, 6), gru(2, 2, 3).sequences(), add(6, 0, 1), linear(6, 2) }, LossKind::MeanSquaredError, TargetMode::Regression, true },
    };
    return all;
}

auto network(std::string_view name) -> const Network&
{
    for (const auto& net : networks()) {
        if (name == net.name) {
            return net;
        }
    }
    fail("network exists", __FILE__, __LINE__, std::string(name));
    return networks().front();
}

auto inference_config(DataEncodingId encoding, RecurrentStateMode state_mode = RecurrentStateMode::ResetPerCall) -> TrainingConfig
{
    TrainingConfig config;
    config.inference_data_type = edgeist::data_encoding_to_numeric_type(encoding);
    config.training_data_type = config.inference_data_type;
    config.quantization.weight_scale = kTestParamScale;
    config.quantization.bias_scale = kTestParamScale;
    config.recurrent_state_mode = state_mode;
    return config;
}

auto info_of(const BuiltModel& built) -> edgeist::ModelInfo
{
    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info));
    return info;
}

auto valid_cuts(const edgeist::ModelInfo& info) -> std::vector<std::uint32_t>
{
    std::size_t count = 0;
    EXPECT_CODE(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(), count), count == 0U ? ErrorCode::Ok : ErrorCode::BufferTooSmall);
    std::vector<std::uint32_t> cuts(count, 0U);
    EXPECT_OK(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(cuts.data(), cuts.size()), count));
    return cuts;
}

// Every way to split a model at its valid cuts into two partitions, into three with the
// middle one a single layer where that is possible, and into one partition per layer range
// between all cuts.
auto valid_splits(const std::vector<LayerSpec>& spec) -> std::vector<std::vector<std::uint32_t>>
{
    const auto cuts = valid_cuts(info_of(build_model(spec)));
    std::vector<std::vector<std::uint32_t>> splits;
    for (const auto cut : cuts) {
        splits.push_back({ 0U, cut });
    }
    for (std::size_t i = 0; i + 1U < cuts.size(); ++i) {
        if (cuts[i] + 1U == cuts[i + 1U]) {
            splits.push_back({ 0U, cuts[i], cuts[i + 1U] }); // layer cuts[i] alone in the middle
        }
    }
    if (cuts.size() > 2U) {
        std::vector<std::uint32_t> all { 0U };
        all.insert(all.end(), cuts.begin(), cuts.end());
        splits.push_back(all);
    }
    return splits;
}

auto split_name(const std::vector<std::uint32_t>& starts) -> std::string
{
    std::string name = "partitions at";
    for (const auto start : starts) {
        name += " " + std::to_string(start);
    }
    return name;
}

using Partitions = std::vector<std::unique_ptr<LocalPartition>>;

auto make_local_partitions(const BuiltModel& built, const TrainingConfig& config, const std::vector<std::uint32_t>& starts) -> Partitions
{
    Partitions nodes;
    for (const auto& partition : make_partitions(starts)) {
        nodes.push_back(std::make_unique<LocalPartition>(built, config, partition));
    }
    return nodes;
}

// One inference call: inference() for a single runtime, forward_partition() along the chain otherwise.
auto infer(Partitions& nodes, const std::vector<float>& input) -> std::vector<float>
{
    if (nodes.size() == 1U) {
        std::vector<float> output(nodes[0]->runtime.partition_output_elements(), 0.0F);
        EXPECT_OK(nodes[0]->runtime.inference(ConstSpan<float>(input), Span<float>(output)));
        return output;
    }
    std::vector<float> activation = input;
    for (auto& node : nodes) {
        std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
        EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation), Span<float>(next)));
        activation = std::move(next);
    }
    return activation;
}

// The outputs of one call per sample, one after the other.
auto run_inference(const BuiltModel& built, const TrainingConfig& config, const std::vector<std::size_t>& samples,
    const std::vector<std::uint32_t>& starts = { 0 }) -> std::vector<float>
{
    auto nodes = make_local_partitions(built, config, starts);
    std::vector<float> all;
    for (const auto sample : samples) {
        const auto output = infer(nodes, exact_inputs(built.input_elements, sample));
        all.insert(all.end(), output.begin(), output.end());
    }
    return all;
}

auto run_inference(const std::vector<LayerSpec>& spec, DataEncodingId encoding, const std::vector<std::size_t>& samples,
    const std::vector<std::uint32_t>& starts = { 0 }) -> std::vector<float>
{
    return run_inference(build_model(spec, encoding), inference_config(encoding), samples, starts);
}

auto init_status(const BuiltModel& built, const TrainingConfig& config, edgeist::PartitionConfig partition = {}) -> Status
{
    std::vector<std::byte> scratch(1U << 18U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    auto trainable = built.trainable;
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    return runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, config, partition);
}

// --- Inference ---------------------------------------------------------------------------------------

void test_inference_python_golden()
{
    const auto golden = run_python_case("rnn_inference");
    std::size_t typed = 0;
    for (const auto& net : networks()) {
        const std::string name = net.name;
        const auto fp32 = run_inference(net.spec, DataEncodingId::Float32, { 0, 1, 2 });
        expect_vector_near(fp32, require_key(golden, name + "_fp32"), 1.0e-6, name + " fp32");
        if (!net.typed) {
            continue;
        }
        for (const auto encoding : { DataEncodingId::Float16, DataEncodingId::Int8 }) {
            const std::string key = name + "_" + encoding_name(encoding);
            std::vector<std::size_t> samples;
            for (const double sample : require_key(golden, key + "_samples")) {
                samples.push_back(static_cast<std::size_t>(sample));
            }
            EXPECT_EQ(samples.size(), 3U);
            // The golden model only uses samples without a value on a rounding tie.
            const auto outputs = run_inference(net.spec, encoding, samples);
            expect_vector_near(outputs, require_key(golden, key), 1.0e-6, key);
            const auto reference = run_inference(net.spec, DataEncodingId::Float32, samples);
            bool differs = false;
            for (std::size_t i = 0; i < outputs.size() && i < reference.size(); ++i) {
                differs = differs || outputs[i] != reference[i];
            }
            EXPECT_TRUE(differs); // the lower precision is in effect
            ++typed;
        }
    }
    EXPECT_EQ(typed, 14U);
}

void test_inference_with_trace()
{
    const auto golden = run_python_case("rnn_inference");
    for (const auto& net : networks()) {
        const std::string name = net.name;
        const auto built = build_model(net.spec);
        const auto info = info_of(built);
        LocalPartition node(built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        const auto input = exact_inputs(built.input_elements, 0);
        std::vector<float> output(built.output_elements, 0.0F);
        std::vector<float> values(256, 0.0F);
        std::vector<std::uint32_t> offsets(net.spec.size() + 1U, 0U);
        edgeist::ActivationTraceBuffer trace { Span<float>(values), Span<std::uint32_t>(offsets), 0U, 0U };
        EXPECT_OK(node.runtime.inference_with_trace(ConstSpan<float>(input), Span<float>(output), trace));
        EXPECT_EQ(trace.layer_count, net.spec.size());
        // A recurrent layer's entry is the sequence or the last step, as its header says.
        for (std::size_t i = 0; i < info.layers.size(); ++i) {
            const auto& layer = info.layers[i];
            if (edgeist::layer_is_recurrent(layer.id)) {
                EXPECT_EQ(offsets[i + 1U] - offsets[i], (layer.return_sequences ? layer.time_steps : 1U) * layer.hidden_size);
            }
        }
        values.resize(trace.used_values);
        expect_vector_near(values, require_key(golden, name + "_trace"), 1.0e-6, name + " trace");
        std::vector<float> plain(built.output_elements, 0.0F);
        EXPECT_OK(node.runtime.inference(ConstSpan<float>(input), Span<float>(plain)));
        expect_same_bits(output, plain, name + " traced output");
    }
}

void test_inference_in_partitions()
{
    std::size_t splits_run = 0;
    std::size_t recurrent_first = 0;
    std::size_t recurrent_last = 0;
    std::size_t recurrent_alone = 0;
    for (const auto& net : networks()) {
        const auto info = info_of(build_model(net.spec));
        const auto splits = valid_splits(net.spec);
        for (const auto& starts : splits) {
            const auto partitions = make_partitions(starts);
            for (const auto& partition : partitions) {
                const std::size_t last = partition.last_layer == edgeist::kPartitionEnd ? info.layers.size() : partition.last_layer;
                const bool first_is_recurrent = edgeist::layer_is_recurrent(info.layers[partition.first_layer].id);
                const bool last_is_recurrent = edgeist::layer_is_recurrent(info.layers[last - 1U].id);
                recurrent_first += first_is_recurrent ? 1U : 0U;
                recurrent_last += last_is_recurrent ? 1U : 0U;
                recurrent_alone += (first_is_recurrent && last == partition.first_layer + 1U) ? 1U : 0U;
            }
        }
        for (const auto encoding : kEncodings) {
            const auto built = build_model(net.spec, encoding);
            for (const auto state_mode : { RecurrentStateMode::ResetPerCall, RecurrentStateMode::KeepAcrossCalls }) {
                // Four calls in a row: with the state kept, every partition carries the state of its own layers.
                const auto config = inference_config(encoding, state_mode);
                const std::vector<std::size_t> samples { 0, 1, 2, 3 };
                const auto single = run_inference(built, config, samples);
                for (const auto& starts : splits) {
                    expect_same_bits(run_inference(built, config, samples, starts), single,
                        std::string(net.name) + " " + encoding_name(encoding) + (state_mode == RecurrentStateMode::KeepAcrossCalls ? " keep, " : " reset, ")
                            + split_name(starts));
                    ++splits_run;
                }
            }
        }
    }
    EXPECT_TRUE(splits_run >= 100U);
    // A recurrent layer as the first and as the last layer of a partition, and as its only layer.
    EXPECT_TRUE(recurrent_first >= 10U && recurrent_last >= 10U && recurrent_alone >= 6U);
    std::cout << "    " << splits_run << " partitioned runs; partitions with a recurrent layer first: " << recurrent_first << ", last: " << recurrent_last
              << ", alone: " << recurrent_alone << "\n";
}

void test_lower_precision_stays_close_to_fp32()
{
    // For the networks without typed golden numbers (Softmax, fused activation): the fp16
    // and int8 results lie within the resolution of the type around the fp32 results.
    for (const auto* name : { "lstm_cls", "mixed_stack", "front_gru", "front_lstm" }) {
        const auto& net = network(name);
        const std::vector<std::size_t> samples { 0, 1, 2, 3, 4, 5 };
        const auto fp32 = run_inference(net.spec, DataEncodingId::Float32, samples);
        const auto fp16 = run_inference(net.spec, DataEncodingId::Float16, samples);
        const auto int8 = run_inference(net.spec, DataEncodingId::Int8, samples);
        expect_vectors_close(fp16, fp32, 2.0e-3, std::string(name) + " fp16 close to fp32");
        expect_vectors_close(int8, fp32, 0.1, std::string(name) + " int8 close to fp32");
        bool fp16_differs = false;
        bool int8_differs = false;
        for (std::size_t i = 0; i < fp32.size(); ++i) {
            fp16_differs = fp16_differs || fp16[i] != fp32[i];
            int8_differs = int8_differs || int8[i] != fp32[i];
        }
        EXPECT_TRUE(fp16_differs && int8_differs);
    }
}

// --- State -------------------------------------------------------------------------------------------

void test_state_modes()
{
    const auto golden = run_python_case("rnn_state");
    struct StateNet {
        const char* name;
        std::vector<LayerSpec> spec; // T steps
        std::vector<LayerSpec> twice; // the same network with 2 T steps
        bool sequences;
    };
    const std::vector<StateNet> nets {
        { "lstm", { lstm(2, 3, 3), linear(3, 2) }, { lstm(2, 3, 6), linear(3, 2) }, false },
        { "gru", { gru(2, 3, 3).sequences() }, { gru(2, 3, 6).sequences() }, true },
        { "stack", { gru(2, 3, 3).sequences(), lstm(3, 2, 3).sequences() }, { gru(2, 3, 6).sequences(), lstm(3, 2, 6).sequences() }, true },
    };
    const auto concat = [](std::vector<float> a, const std::vector<float>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    for (const auto& net : nets) {
        const std::string name = net.name;
        for (const auto encoding : kEncodings) {
            const std::string tag = name + " " + encoding_name(encoding);
            const auto built = build_model(net.spec, encoding);
            const auto twice = build_model(net.twice, encoding);
            EXPECT_TRUE(built.trainable == twice.trainable); // the parameters do not depend on T
            std::vector<std::vector<float>> inputs;
            for (std::size_t call = 0; call < 4; ++call) {
                inputs.push_back(exact_inputs(built.input_elements, call));
            }

            // ResetPerCall: every call is a sequence of its own, whatever came before.
            auto reset_nodes = make_local_partitions(built, inference_config(encoding), { 0 });
            std::vector<std::vector<float>> from_zero;
            for (const auto& input : inputs) {
                from_zero.push_back(infer(reset_nodes, input));
            }
            for (std::size_t call = 0; call < 4; ++call) {
                expect_same_bits(infer(reset_nodes, inputs[call]), from_zero[call], tag + ", a repeated call from a zero state");
            }
            EXPECT_OK(reset_nodes[0]->runtime.reset_state()); // allowed, and changes nothing
            expect_same_bits(infer(reset_nodes, inputs[1]), from_zero[1], tag + ", reset_state without effect");

            // KeepAcrossCalls: a call continues where the call before stopped.
            auto keep_nodes = make_local_partitions(built, inference_config(encoding, RecurrentStateMode::KeepAcrossCalls), { 0 });
            std::vector<std::vector<float>> kept;
            for (const auto& input : inputs) {
                kept.push_back(infer(keep_nodes, input));
            }
            expect_same_bits(kept[0], from_zero[0], tag + ", the first call starts from zero in both modes");
            for (std::size_t call = 1; call < 4; ++call) {
                EXPECT_TRUE(kept[call] != from_zero[call]);
            }
            if (encoding == DataEncodingId::Float32) {
                std::vector<float> all_reset;
                std::vector<float> all_kept;
                for (std::size_t call = 0; call < 4; ++call) {
                    all_reset = concat(all_reset, from_zero[call]);
                    all_kept = concat(all_kept, kept[call]);
                }
                expect_vector_near(all_reset, require_key(golden, name + "_reset"), 1.0e-6, tag + " reset");
                expect_vector_near(all_kept, require_key(golden, name + "_keep"), 1.0e-6, tag + " keep");
            }

            // Two calls that keep the state are one call over both sequences, bit for bit and in
            // every execution type: the state is carried in float32, not in the tensor type.
            // reset_state() starts the next sequence.
            auto long_nodes = make_local_partitions(twice, inference_config(encoding), { 0 });
            const auto first_pair = infer(long_nodes, concat(inputs[0], inputs[1]));
            const auto second_pair = infer(long_nodes, concat(inputs[2], inputs[3]));
            if (encoding == DataEncodingId::Float32) {
                expect_vector_near(concat(first_pair, second_pair), require_key(golden, name + "_long"), 1.0e-6, tag + " long");
            }
            auto pair_nodes = make_local_partitions(built, inference_config(encoding, RecurrentStateMode::KeepAcrossCalls), { 0 });
            const auto a0 = infer(pair_nodes, inputs[0]);
            const auto a1 = infer(pair_nodes, inputs[1]);
            EXPECT_OK(pair_nodes[0]->runtime.reset_state());
            const auto a2 = infer(pair_nodes, inputs[2]);
            const auto a3 = infer(pair_nodes, inputs[3]);
            expect_same_bits(net.sequences ? concat(a0, a1) : a1, first_pair, tag + ", two calls equal one long call");
            expect_same_bits(net.sequences ? concat(a2, a3) : a3, second_pair, tag + ", two calls after reset_state equal one long call");
            expect_same_bits(a2, from_zero[2], tag + ", the call after reset_state starts from zero");

            // A traced call advances the state like a plain one.
            auto traced_nodes = make_local_partitions(built, inference_config(encoding, RecurrentStateMode::KeepAcrossCalls), { 0 });
            std::vector<float> values(256, 0.0F);
            std::vector<std::uint32_t> offsets(net.spec.size() + 1U, 0U);
            edgeist::ActivationTraceBuffer trace { Span<float>(values), Span<std::uint32_t>(offsets), 0U, 0U };
            std::vector<float> traced(built.output_elements, 0.0F);
            EXPECT_OK(traced_nodes[0]->runtime.inference_with_trace(ConstSpan<float>(inputs[0]), Span<float>(traced), trace));
            expect_same_bits(traced, kept[0], tag + ", traced first call");
            expect_same_bits(infer(traced_nodes, inputs[1]), kept[1], tag + ", call after a traced call");

            // Initialising a runtime again sets its state to zero.
            auto& runtime = keep_nodes[0]->runtime;
            EXPECT_OK(runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, keep_nodes[0]->storage, keep_nodes[0]->arena,
                inference_config(encoding, RecurrentStateMode::KeepAcrossCalls)));
            expect_same_bits(infer(keep_nodes, inputs[2]), from_zero[2], tag + ", first call after init");
        }
    }

    // Single-step calls that keep the state are the sequence.
    for (const auto kind : { LayerSpec::Kind::Lstm, LayerSpec::Kind::Gru }) {
        for (const auto encoding : kEncodings) {
            const auto layer = [kind](std::uint32_t steps) { return kind == LayerSpec::Kind::Lstm ? lstm(3, 4, steps) : gru(3, 4, steps); };
            const auto sequence = build_model({ layer(5).sequences() }, encoding);
            const auto step = build_model({ layer(1) }, encoding);
            const auto input = exact_inputs(15, 3);
            auto whole = make_local_partitions(sequence, inference_config(encoding), { 0 });
            auto stepwise = make_local_partitions(step, inference_config(encoding, RecurrentStateMode::KeepAcrossCalls), { 0 });
            std::vector<float> rows;
            for (std::size_t t = 0; t < 5; ++t) {
                const auto row = infer(stepwise, std::vector<float>(input.begin() + static_cast<std::ptrdiff_t>(3U * t), input.begin() + static_cast<std::ptrdiff_t>(3U * t + 3U)));
                rows.insert(rows.end(), row.begin(), row.end());
            }
            expect_same_bits(rows, infer(whole, input), std::string("step by step, ") + encoding_name(encoding));
        }
    }

    // reset_state() needs an initialised runtime, and is fine for a model without recurrent layers.
    edgeist::ModelRuntime fresh;
    EXPECT_CODE(fresh.reset_state(), ErrorCode::NotInitialized);
    LocalPartition plain(build_model({ linear(4, 3), relu(3) }), inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
    EXPECT_OK(plain.runtime.reset_state());
    // An unknown mode is turned down for a model with recurrent layers.
    auto unknown = inference_config(DataEncodingId::Float32);
    unknown.recurrent_state_mode = static_cast<RecurrentStateMode>(9);
    expect_status(init_status(build_model(network("gru_cls").spec), unknown), ErrorCode::InvalidArgument, "recurrent state mode", "unknown state mode");
    EXPECT_OK(init_status(build_model({ linear(4, 3) }), unknown));
}

// --- Training configurations --------------------------------------------------------------------------

struct Training {
    RuntimeMode mode { RuntimeMode::FullTraining };
    std::uint32_t frozen_prefix_layers { 0 };
    OptimizerKind optimizer { OptimizerKind::Sgd };
    std::uint32_t window { 0 }; // TrainingConfig::bptt_window
    float clip_norm { 0.0F };
    RecurrentStateMode state_mode { RecurrentStateMode::ResetPerCall };
};

auto training_config(const Network& net, const Training& training, DataEncodingId encoding = DataEncodingId::Float32) -> TrainingConfig
{
    auto config = inference_config(encoding, training.state_mode);
    config.mode = training.mode;
    config.frozen_prefix_layers = training.frozen_prefix_layers;
    config.optimizer = training.optimizer;
    config.loss = net.loss;
    config.learning_rate = training.optimizer == OptimizerKind::Adam ? 0.01F : 0.05F; // LEARNING_RATES of the golden model
    config.micro_batch_size = 2;
    config.bptt_window = training.window;
    config.gradient_clip_norm = training.clip_norm;
    return config;
}

// --- Memory ------------------------------------------------------------------------------------------

// What init allocates for a chain and what the report says, written down independently of
// memory.cpp and recurrent_plan.cpp: the blocks of a chain as in tests/test_graph.cpp
// (plan_the_old_way), then state, gate buffer and BPTT cache of the recurrent layers.
struct ExpectedMemory {
    std::size_t activation { 0 };
    std::size_t persistent { 0 };
    std::size_t gradient { 0 };
    std::size_t optimizer { 0 };
    std::size_t temporary { 0 };
    std::size_t state { 0 };
    std::size_t cache { 0 };
    std::size_t total { 0 };
    std::size_t arena { 0 };
};

auto expected_memory(const edgeist::ModelInfo& info, const TrainingConfig& config, edgeist::PartitionConfig partition) -> ExpectedMemory
{
    const std::size_t first = partition.first_layer;
    const std::size_t last = partition.last_layer == edgeist::kPartitionEnd ? info.layers.size() : partition.last_layer;
    const bool training = config.mode != RuntimeMode::InferenceOnly;
    // Which layers the mode trains, over the whole model.
    std::vector<bool> trained(info.layers.size(), false);
    std::size_t last_with_parameters = info.layers.size();
    for (std::size_t i = 0; i < info.layers.size(); ++i) {
        const bool has = info.layers[i].has_trainable_params();
        last_with_parameters = has ? i : last_with_parameters;
        trained[i] = has && (config.mode == RuntimeMode::FullTraining || (config.mode == RuntimeMode::FrozenLayerTraining && i >= config.frozen_prefix_layers));
    }
    if (config.mode == RuntimeMode::LastLayerTraining && last_with_parameters < info.layers.size()) {
        trained[last_with_parameters] = true;
    }
    std::size_t first_trained = info.layers.size();
    for (std::size_t i = info.layers.size(); i-- > 0;) {
        first_trained = trained[i] ? i : first_trained;
    }
    // The layers that the backward pass is planned for (training_plan.hpp): all layers of the
    // range in FullTraining and when a layer in front of the range is trained, else those from
    // the first trained layer on. Inputs are saved and gradient buffers sized for them only.
    std::size_t pass_first = last;
    if (training) {
        pass_first = (config.mode == RuntimeMode::FullTraining || first_trained <= first) ? first : std::min(first_trained, last);
    }

    std::size_t largest = 0;
    std::size_t largest_gradient = 0;
    std::size_t saved = 0;
    std::size_t parameters = 0;
    std::size_t state = 0;
    std::size_t scratch = 0;
    std::size_t cache = 0;
    for (std::size_t i = first; i < last; ++i) {
        const auto& layer = info.layers[i];
        const auto in = edgeist::tensor_elements_or_zero(layer.input);
        const auto out = edgeist::tensor_elements_or_zero(layer.output);
        largest = std::max({ largest, in, out });
        if (i >= pass_first) {
            saved += in;
            largest_gradient = std::max({ largest_gradient, in, out });
        }
        if (training && i + 1U == info.layers.size()) {
            largest_gradient = std::max(largest_gradient, out); // the model output and the loss gradient
        }
        parameters += trained[i] ? layer.training_parameter_elements() : 0U;
        if (edgeist::layer_is_recurrent(layer.id)) {
            const std::size_t per_unit = layer.id == edgeist::LayerId::LSTM ? 2U : 1U;
            const bool passed = training && first_trained <= i;
            state += per_unit * layer.hidden_size;
            scratch = std::max<std::size_t>(scratch, (4U + (passed ? per_unit : 0U)) * layer.hidden_size);
            cache += passed ? std::min<std::size_t>(config.bptt_window, layer.time_steps) * (per_unit + 4U) * layer.hidden_size : 0U;
        }
    }
    const std::size_t states = config.optimizer == OptimizerKind::Adam ? 2U : (config.optimizer == OptimizerKind::Momentum ? 1U : 0U);
    const auto inference_bytes = edgeist::numeric_data_type_bytes(config.inference_data_type);
    const auto training_bytes = edgeist::numeric_data_type_bytes(config.training_data_type);
    const auto activation_bytes = training ? std::max(inference_bytes, training_bytes) : inference_bytes;

    ExpectedMemory plan;
    const auto take = [&plan](std::size_t bytes, std::size_t alignment) { plan.arena = edgeist::align_up(plan.arena, alignment) + bytes; };
    plan.activation = 2U * largest * activation_bytes;
    take(largest * activation_bytes, alignof(std::max_align_t));
    take(largest * activation_bytes, alignof(std::max_align_t));
    if (training) {
        plan.persistent = saved * training_bytes;
        plan.gradient = parameters * sizeof(float);
        plan.optimizer = states * parameters * sizeof(float);
        plan.temporary = 2U * largest_gradient * sizeof(float);
        take(largest_gradient * sizeof(float), alignof(float));
        take(largest_gradient * sizeof(float), alignof(float));
        take(saved * training_bytes, alignof(std::max_align_t));
        for (std::size_t n = 0; n < 1U + states; ++n) {
            take(parameters * sizeof(float), alignof(float));
        }
        take(0U, alignof(std::uint32_t)); // pooling indices and dropout masks: none in these models
    }
    // The recurrent layers come last, and only what is not empty.
    plan.state = state * sizeof(float);
    plan.cache = cache * sizeof(float);
    plan.persistent += plan.state;
    plan.temporary += scratch * sizeof(float);
    if (state != 0U) {
        take(state * sizeof(float), alignof(float));
        take(scratch * sizeof(float), alignof(float));
    }
    if (cache != 0U) {
        take(cache * sizeof(float), alignof(float));
    }
    plan.total = plan.activation + plan.persistent + plan.gradient + plan.optimizer + plan.temporary + plan.cache;
    return plan;
}

struct MemoryCase {
    std::string name;
    Training training;
};

// Inference, and with training compiled in: frozen recurrent layers and several windows.
auto memory_cases(const Network& net) -> std::vector<MemoryCase>
{
    std::vector<MemoryCase> cases { { "inference", { RuntimeMode::InferenceOnly } } };
#if EDGEIST_ENABLE_TRAINING
    cases.push_back({ "last layer, window 0", { RuntimeMode::LastLayerTraining, 0, OptimizerKind::Momentum, 0 } });
    cases.push_back({ "last layer, window 2", { RuntimeMode::LastLayerTraining, 0, OptimizerKind::Sgd, 2 } });
    for (const std::uint32_t window : { 1U, 3U, 100U }) {
        cases.push_back({ "full, window " + std::to_string(window), { RuntimeMode::FullTraining, 0, window == 3U ? OptimizerKind::Adam : OptimizerKind::Sgd, window } });
        for (std::uint32_t prefix = 1; prefix < net.spec.size(); ++prefix) {
            cases.push_back({ "frozen prefix " + std::to_string(prefix) + ", window " + std::to_string(window),
                { RuntimeMode::FrozenLayerTraining, prefix, OptimizerKind::Adam, window } });
        }
    }
#else
    (void)net;
#endif
    return cases;
}

void test_memory_plan()
{
    std::size_t compared = 0;
    std::size_t with_cache = 0;
    std::size_t frozen_recurrent = 0;
    for (const auto& net : networks()) {
        const bool chain = std::string(net.name) != "skip_gru";
        for (const auto encoding : kEncodings) {
            const auto built = build_model(net.spec, encoding);
            const auto info = info_of(built);
            std::vector<edgeist::PartitionConfig> partitions { edgeist::PartitionConfig {} };
            for (const auto cut : valid_cuts(info)) {
                partitions.push_back({ 0U, cut });
                partitions.push_back({ cut, edgeist::kPartitionEnd });
            }
            for (const auto& c : memory_cases(net)) {
                const auto config = training_config(net, c.training, encoding);
                for (const auto partition : partitions) {
                    const std::string name = std::string(net.name) + " " + encoding_name(encoding) + ", " + c.name + ", layers "
                        + std::to_string(partition.first_layer) + " to "
                        + (partition.last_layer == edgeist::kPartitionEnd ? std::string("end") : std::to_string(partition.last_layer));
                    edgeist::MemoryReport estimate;
                    const auto status = edgeist::MemoryPlanner::estimate(info, config, partition, estimate);
                    // The planner and init agree on what cannot work (test_training_configurations_are_checked).
                    EXPECT_CODE(init_status(built, config, partition), status.code);
                    if (!status.ok()) {
                        EXPECT_CODE(status, ErrorCode::InvalidArgument);
                        continue;
                    }
                    LocalPartition node(built, config, partition);
                    const auto& report = node.runtime.memory_report();
                    // The estimate is the report of the runtime.
                    if (estimate.to_json() != report.to_json()) {
                        fail("the estimate is what init reports", __FILE__, __LINE__, name + ": " + estimate.to_json() + " vs " + report.to_json());
                    }
                    // Everything init took from the arena is in the report: only the padding in
                    // front of aligned blocks comes on top.
                    EXPECT_TRUE(node.arena.used() >= report.total_peak_sram_bytes);
                    EXPECT_TRUE(node.arena.used() <= report.total_peak_sram_bytes + 12U * alignof(std::max_align_t));
                    EXPECT_TRUE(report.persistent_sram_bytes >= report.recurrent_state_bytes);
                    if (chain) {
                        const auto expected = expected_memory(info, config, partition);
                        const bool same = report.activation_scratch_bytes == expected.activation && report.persistent_sram_bytes == expected.persistent
                            && report.gradient_bytes == expected.gradient && report.optimizer_state_bytes == expected.optimizer
                            && report.temporary_bytes == expected.temporary && report.recurrent_state_bytes == expected.state
                            && report.bptt_cache_bytes == expected.cache && report.total_peak_sram_bytes == expected.total
                            && node.arena.used() == expected.arena && report.activation_hold_bytes + report.gradient_hold_bytes == 0U;
                        if (!same) {
                            fail("the memory plan follows the formulas", __FILE__, __LINE__,
                                name + ": " + report.to_json() + " arena " + std::to_string(node.arena.used()) + ", expected arena " + std::to_string(expected.arena)
                                    + " total " + std::to_string(expected.total));
                        }
                        with_cache += expected.cache != 0U ? 1U : 0U;
                        frozen_recurrent += (c.training.mode != RuntimeMode::InferenceOnly && expected.state != 0U && expected.cache == 0U) ? 1U : 0U;
                    }
                    ++compared;
                }
            }
        }
    }
    EXPECT_TRUE(compared >= 11U * 3U * 3U);
#if EDGEIST_ENABLE_TRAINING
    EXPECT_TRUE(with_cache >= 100U && frozen_recurrent >= 100U);
#else
    EXPECT_EQ(with_cache + frozen_recurrent, 0U);
#endif
    std::cout << "    " << compared << " memory plans compared, " << with_cache << " with a BPTT cache, " << frozen_recurrent
              << " training plans with frozen recurrent layers only\n";

    // The numbers of one model, worked out by hand: LSTM(3 -> 4, 5 steps), Linear(4 -> 3), Softmax, fp32.
    {
        const auto& net = network("lstm_cls");
        LocalPartition node(build_model(net.spec), inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        const auto& report = node.runtime.memory_report();
        EXPECT_EQ(report.activation_scratch_bytes, 2U * 15U * 4U); // the sequence of 5 x 3 values is the largest tensor
        EXPECT_EQ(report.recurrent_state_bytes, 2U * 4U * 4U); // h and c
        EXPECT_EQ(report.persistent_sram_bytes, 32U);
        EXPECT_EQ(report.temporary_bytes, 4U * 4U * 4U); // four gates
        EXPECT_EQ(report.bptt_cache_bytes, 0U);
        EXPECT_EQ(report.total_peak_sram_bytes, 120U + 32U + 64U);
        EXPECT_EQ(node.arena.used(), 220U); // 60, 4 bytes of padding, 60, 32, 64
        const auto json = report.to_json();
        EXPECT_TRUE(json.find("\"recurrent_state_bytes\": 32") != std::string::npos);
        EXPECT_TRUE(json.find("\"bptt_cache_bytes\": 0") != std::string::npos);
    }
#if EDGEIST_ENABLE_TRAINING
    {
        const auto& net = network("lstm_cls");
        LocalPartition node(build_model(net.spec), training_config(net, { RuntimeMode::FullTraining, 0, OptimizerKind::Sgd, 3 }), edgeist::PartitionConfig {});
        const auto& report = node.runtime.memory_report();
        EXPECT_EQ(report.recurrent_state_bytes, 32U);
        EXPECT_EQ(report.persistent_sram_bytes, (15U + 4U + 3U) * 4U + 32U); // the saved inputs of the three layers, and the state
        EXPECT_EQ(report.gradient_bytes, (4U * 4U * (3U + 4U) + 2U * 4U * 4U + 12U + 3U) * 4U);
        EXPECT_EQ(report.temporary_bytes, 2U * 15U * 4U + 6U * 4U * 4U); // two gradient buffers; gates, dh and dc
        EXPECT_EQ(report.bptt_cache_bytes, 3U * 6U * 4U * 4U); // three steps of h, c, i, f, g, o
        EXPECT_EQ(report.total_peak_sram_bytes, 120U + 120U + 636U + 216U + 288U);
        EXPECT_TRUE(report.to_json().find("\"bptt_cache_bytes\": 288") != std::string::npos);
        // A window beyond the sequence caches the sequence; head training caches nothing.
        LocalPartition whole(build_model(net.spec), training_config(net, { RuntimeMode::FullTraining, 0, OptimizerKind::Sgd, 1000 }), edgeist::PartitionConfig {});
        EXPECT_EQ(whole.runtime.memory_report().bptt_cache_bytes, 5U * 6U * 4U * 4U);
        LocalPartition head(build_model(net.spec), training_config(net, { RuntimeMode::LastLayerTraining, 0, OptimizerKind::Sgd, 1000 }), edgeist::PartitionConfig {});
        EXPECT_EQ(head.runtime.memory_report().bptt_cache_bytes, 0U);
        // Two gradient buffers for the backward pass of the head (4 values; before the memory
        // followed the pass, 15 for the input of the LSTM) and the gate buffer.
        EXPECT_EQ(head.runtime.memory_report().temporary_bytes, 2U * 4U * 4U + 4U * 4U * 4U);
        // The partition without the recurrent layer has none of it.
        LocalPartition tail(build_model(net.spec), training_config(net, { RuntimeMode::FullTraining, 0, OptimizerKind::Sgd, 3 }), edgeist::PartitionConfig { 1, 3 });
        EXPECT_EQ(tail.runtime.memory_report().recurrent_state_bytes + tail.runtime.memory_report().bptt_cache_bytes, 0U);
        EXPECT_EQ(tail.runtime.memory_report().temporary_bytes, 2U * 4U * 4U);
    }
#endif

    // A model without recurrent layers reports zeros and allocates nothing more than before
    // (tests/test_graph.cpp pins the numbers of such chains).
    {
        const auto built = build_model({ linear(6, 8), relu(8), linear(8, 4), softmax(4) });
        auto config = inference_config(DataEncodingId::Float32, RecurrentStateMode::KeepAcrossCalls);
        config.bptt_window = 7;
        LocalPartition node(built, config, edgeist::PartitionConfig {});
        EXPECT_EQ(node.runtime.memory_report().recurrent_state_bytes + node.runtime.memory_report().bptt_cache_bytes, 0U);
        EXPECT_EQ(node.runtime.memory_report().total_peak_sram_bytes, 64U);
        EXPECT_EQ(node.arena.used(), 64U);
    }

    // A sensor classifier of realistic size: 128 steps of 9 channels, 64 hidden units, 6 classes
    // (the numbers of doc/recurrent_layers.md).
    struct Sized {
        LayerSpec recurrent;
        std::uint32_t window;
        std::size_t state, cache, temporary, persistent, gradient, total;
    };
    const std::vector<Sized> sized {
        { lstm(9, 64, 128), 0, 512, 0, 1024, 512, 0, 10752 },
        { gru(9, 64, 128), 0, 256, 0, 1024, 256, 0, 10496 },
#if EDGEIST_ENABLE_TRAINING
        { lstm(9, 64, 128), 16, 512, 24576, 10752, 5376, 78360, 128280 },
        { lstm(9, 64, 128), 128, 512, 196608, 10752, 5376, 78360, 300312 },
        { gru(9, 64, 128), 16, 256, 20480, 10496, 5120, 59160, 104472 },
        { gru(9, 64, 128), 128, 256, 163840, 10496, 5120, 59160, 247832 },
#endif
    };
    for (const auto& s : sized) {
        const auto built = build_model({ s.recurrent, linear(64, 6) });
        auto config = inference_config(DataEncodingId::Float32);
        if (s.window != 0U) {
            config.mode = RuntimeMode::FullTraining;
            config.loss = LossKind::SoftmaxCrossEntropy;
            config.bptt_window = s.window;
        }
        edgeist::MemoryReport report;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(info_of(built), config, report));
        EXPECT_EQ(report.recurrent_state_bytes, s.state);
        EXPECT_EQ(report.bptt_cache_bytes, s.cache);
        EXPECT_EQ(report.temporary_bytes, s.temporary);
        EXPECT_EQ(report.persistent_sram_bytes, s.persistent);
        EXPECT_EQ(report.gradient_bytes, s.gradient);
        EXPECT_EQ(report.total_peak_sram_bytes, s.total);
        EXPECT_EQ(report.activation_scratch_bytes, 2U * 128U * 9U * 4U);
    }
#if EDGEIST_ENABLE_TRAINING
    {
        // Head training of the same classifiers (bptt_window == 0): the recurrent layer is frozen.
        // The backward pass is the Linear layer alone, and the memory follows it: its input is
        // saved (64 values) and the gradient buffers hold 64 values. Before that the input of the
        // recurrent layer was saved as well and the gradient buffers held 1152 values: 26392,
        // 26136 and 29512 bytes.
        struct Head {
            LayerSpec recurrent;
            OptimizerKind optimizer;
            std::size_t state, optimizer_state, total;
        };
        for (const auto& h : { Head { lstm(9, 64, 128), OptimizerKind::Sgd, 512, 0, 13080 }, Head { gru(9, 64, 128), OptimizerKind::Sgd, 256, 0, 12824 },
                 Head { lstm(9, 64, 128), OptimizerKind::Adam, 512, 3120, 16200 } }) {
            const auto built = build_model({ h.recurrent, linear(64, 6) });
            auto config = inference_config(DataEncodingId::Float32);
            config.mode = RuntimeMode::LastLayerTraining;
            config.loss = LossKind::SoftmaxCrossEntropy;
            config.optimizer = h.optimizer;
            edgeist::MemoryReport report;
            EXPECT_OK(edgeist::MemoryPlanner::estimate(info_of(built), config, report));
            EXPECT_EQ(report.recurrent_state_bytes, h.state);
            EXPECT_EQ(report.bptt_cache_bytes, 0U);
            EXPECT_EQ(report.activation_scratch_bytes, 2U * 1152U * 4U);
            EXPECT_EQ(report.temporary_bytes, 2U * 64U * 4U + 1024U); // two gradient buffers and the gate buffer
            EXPECT_EQ(report.persistent_sram_bytes, 64U * 4U + h.state); // the saved input of the head and the state
            EXPECT_EQ(report.gradient_bytes, (64U * 6U + 6U) * 4U);
            EXPECT_EQ(report.optimizer_state_bytes, h.optimizer_state);
            EXPECT_EQ(report.total_peak_sram_bytes, h.total);
        }
    }
#endif
}

// --- What init accepts -----------------------------------------------------------------------------

void test_training_configurations_are_checked()
{
    // Inference works with every window.
    for (const std::uint32_t window : { 0U, 4U }) {
        auto config = inference_config(DataEncodingId::Float32);
        config.bptt_window = window;
        EXPECT_OK(init_status(build_model(network("lstm_cls").spec), config));
    }
    // Parameter blocks of a recurrent layer that are stored frozen in the model image are read
    // in place, as for every other layer (tests/test_frozen_blocks.cpp): the model computes
    // what it computes with trainable blocks.
    {
        const std::vector<LayerSpec> spec { gru(2, 3, 3), linear(3, 2) };
        const auto frozen = build_model({ spec[0].as_frozen(), spec[1] });
        LocalPartition reference(build_model(spec), inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        LocalPartition node(frozen, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        std::vector<float> expected(2, 0.0F);
        std::vector<float> output(2, 0.0F);
        EXPECT_OK(reference.runtime.inference(ConstSpan<float>(exact_inputs(6, 0)), Span<float>(expected)));
        EXPECT_OK(node.runtime.inference(ConstSpan<float>(exact_inputs(6, 0)), Span<float>(output)));
        expect_same_bits(output, expected, "frozen recurrent blocks");
    }
#if EDGEIST_ENABLE_TRAINING
    struct Case {
        const char* network;
        Training training;
        bool accepted;
    };
    using enum RuntimeMode;
    const std::vector<Case> cases {
        // Without a window a recurrent layer cannot be trained ...
        { "lstm_cls", { FullTraining, 0, OptimizerKind::Sgd, 0 }, false },
        { "lstm_cls", { FrozenLayerTraining, 0, OptimizerKind::Sgd, 0 }, false },
        { "gru_seq", { LastLayerTraining, 0, OptimizerKind::Sgd, 0 }, false }, // the GRU is the last layer with parameters
        { "mixed_stack", { FrozenLayerTraining, 2, OptimizerKind::Adam, 0 }, false }, // the third recurrent layer is behind the prefix
        // ... and no gradient passes through it to a trained layer in front.
        { "front_gru", { FullTraining, 0, OptimizerKind::Sgd, 0 }, false },
        { "front_gru", { FrozenLayerTraining, 1, OptimizerKind::Sgd, 0 }, false },
        { "skip_gru", { FullTraining, 0, OptimizerKind::Sgd, 0 }, false },
        // The layers behind the recurrent layers can be trained.
        { "lstm_cls", { LastLayerTraining, 0, OptimizerKind::Sgd, 0 }, true },
        { "lstm_cls", { FrozenLayerTraining, 1, OptimizerKind::Sgd, 0 }, true },
        { "lstm_cls", { FrozenLayerTraining, 2, OptimizerKind::Sgd, 0 }, true }, // nothing is trained at all
        { "mixed_stack", { FrozenLayerTraining, 3, OptimizerKind::Adam, 0 }, true },
        { "front_gru", { LastLayerTraining, 0, OptimizerKind::Sgd, 0 }, true },
        { "front_gru", { FrozenLayerTraining, 2, OptimizerKind::Sgd, 0 }, true },
        { "skip_gru", { FrozenLayerTraining, 2, OptimizerKind::Sgd, 0 }, true },
        // With a window everything is possible.
        { "lstm_cls", { FullTraining, 0, OptimizerKind::Sgd, 1 }, true },
        { "gru_seq", { LastLayerTraining, 0, OptimizerKind::Sgd, 1 }, true },
        { "mixed_stack", { FrozenLayerTraining, 2, OptimizerKind::Adam, 1000 }, true },
        { "front_gru", { FullTraining, 0, OptimizerKind::Momentum, 2 }, true },
        { "skip_gru", { FullTraining, 0, OptimizerKind::Sgd, 3 }, true },
    };
    for (const auto& c : cases) {
        const auto& net = network(c.network);
        const std::string name = std::string(c.network) + ", mode " + std::to_string(static_cast<int>(c.training.mode)) + ", prefix "
            + std::to_string(c.training.frozen_prefix_layers) + ", window " + std::to_string(c.training.window);
        const auto built = build_model(net.spec);
        const auto info = info_of(built);
        const auto config = training_config(net, c.training);
        // Every partition of the model gives the answer of the model: all nodes of a cluster agree.
        std::vector<edgeist::PartitionConfig> partitions { edgeist::PartitionConfig {} };
        for (const auto cut : valid_cuts(info)) {
            partitions.push_back({ 0U, cut });
            partitions.push_back({ cut, edgeist::kPartitionEnd });
        }
        for (const auto partition : partitions) {
            edgeist::MemoryReport report;
            const auto planned = edgeist::MemoryPlanner::estimate(info, config, partition, report);
            const auto initialised = init_status(built, config, partition);
            if (c.accepted) {
                EXPECT_OK(planned);
                EXPECT_OK(initialised);
            } else {
                expect_status(planned, ErrorCode::InvalidArgument, "bptt_window is 0", name + ": planner");
                expect_status(initialised, ErrorCode::InvalidArgument, "bptt_window is 0", name + ": init");
            }
        }
    }

    // The functions that say which layers a mode trains and where the backward pass ends.
    {
        const auto info = info_of(build_model(network("mixed_stack").spec)); // gru, lstm, gru, linear, softmax
        TrainingConfig config;
        EXPECT_EQ(edgeist::first_trained_layer(info, config), 5U); // inference: none
        config.mode = FullTraining;
        EXPECT_EQ(edgeist::first_trained_layer(info, config), 0U);
        EXPECT_TRUE(edgeist::training_mode_trains_layer(info, config, 3) && !edgeist::training_mode_trains_layer(info, config, 4));
        EXPECT_TRUE(!edgeist::training_mode_trains_layer(info, config, 99));
        config.mode = LastLayerTraining;
        EXPECT_EQ(edgeist::first_trained_layer(info, config), 3U);
        EXPECT_TRUE(!edgeist::training_mode_trains_layer(info, config, 2));
        config.mode = FrozenLayerTraining;
        config.frozen_prefix_layers = 2;
        EXPECT_EQ(edgeist::first_trained_layer(info, config), 2U);
        config.frozen_prefix_layers = 4;
        EXPECT_EQ(edgeist::first_trained_layer(info, config), 5U);
        config.frozen_prefix_layers = 1;
        config.bptt_window = 3;
        EXPECT_EQ(edgeist::recurrent_cached_steps(info, config, 0), 0U); // frozen
        EXPECT_EQ(edgeist::recurrent_cached_steps(info, config, 1), 3U);
        EXPECT_EQ(edgeist::recurrent_cached_steps(info, config, 3), 0U); // not a recurrent layer
        config.bptt_window = 9;
        EXPECT_EQ(edgeist::recurrent_cached_steps(info, config, 2), 5U); // the sequence has five steps
        const auto shape = edgeist::recurrent_shape(info.layers[1]);
        EXPECT_TRUE(shape.kind == RecurrentKind::Lstm && shape.input_size == 4U && shape.hidden_size == 3U && shape.time_steps == 5U && shape.return_sequences);
        EXPECT_TRUE(edgeist::recurrent_shape(info.layers[2]).kind == RecurrentKind::Gru && !edgeist::recurrent_shape(info.layers[2]).return_sequences);
    }

    // The clip value must be a number that can be a norm.
    for (const float clip : { -1.0F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity() }) {
        const auto& net = network("lstm_cls");
        auto config = training_config(net, { LastLayerTraining });
        config.gradient_clip_norm = clip;
        expect_status(init_status(build_model(net.spec), config), ErrorCode::InvalidArgument, "gradient_clip_norm", "clip value");
        config.mode = InferenceOnly; // not looked at without training
        EXPECT_OK(init_status(build_model(net.spec), config));
    }
#endif
}

#if EDGEIST_ENABLE_TRAINING
// --- Training ----------------------------------------------------------------------------------------

struct TrainRun {
    std::vector<float> losses;
    std::vector<float> final_trainable;
    std::vector<float> final_output;
    std::vector<float> clip_factors; // one per micro batch
};

constexpr std::size_t kTrainingSamples = 6; // TRAINING_SAMPLES of the golden model
constexpr std::uint32_t kTrainingBatch = 2;

// net_train() of the golden model: micro batches of two samples, then one inference call from
// a zero state. { 0 } is one runtime that owns the whole model and is driven through
// train_sample() and apply_updates(). With several partitions the activations travel forward
// and the gradients back as between the nodes of a cluster: a partition hands a gradient to
// the partition before it only if a layer in front of it is trained, and the clip factor
// follows from the gradients of all partitions.
auto train(const BuiltModel& model, const TrainingConfig& config, TargetMode targets, const std::vector<std::uint32_t>& starts = { 0 },
    std::size_t samples = kTrainingSamples) -> TrainRun
{
    TrainRun result;
    auto nodes = make_local_partitions(model, config, starts);
    const bool whole_model = nodes.size() == 1U;
    for (std::size_t k = 0; k + 1U < nodes.size(); ++k) {
        EXPECT_TRUE(nodes[k]->runtime.needs_output_gradient() == nodes[k + 1U]->runtime.input_gradient_is_needed());
    }
    EXPECT_TRUE(!nodes[0]->runtime.input_gradient_is_needed());

    for (std::size_t start = 0; start < samples; start += kTrainingBatch) {
        const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(kTrainingBatch, samples - start));
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.begin_micro_batch());
        }
        for (std::size_t s = start; s < start + count; ++s) {
            std::vector<float> activation = exact_inputs(model.input_elements, s);
            const auto target = exact_targets(model.output_elements, s, targets);
            float loss = 0.0F;
            if (whole_model) {
                EXPECT_OK(nodes[0]->runtime.train_sample(ConstSpan<float>(activation), ConstSpan<float>(target), &loss));
            } else {
                for (auto& node : nodes) {
                    std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
                    EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation), Span<float>(next), ForwardMode::Training));
                    activation = std::move(next);
                }
                std::vector<float> grad;
                for (std::size_t k = nodes.size(); k-- > 0;) {
                    auto& runtime = nodes[k]->runtime;
                    std::vector<float> at_input(runtime.input_gradient_is_needed() ? runtime.partition_input_elements() : 0U, 0.0F);
                    const Span<float> grad_out = at_input.empty() ? Span<float>() : Span<float>(at_input);
                    if (k + 1U == nodes.size()) {
                        EXPECT_OK(runtime.loss_backward_partition(ConstSpan<float>(target), grad_out, &loss));
                    } else {
                        EXPECT_EQ(grad.size(), runtime.needs_output_gradient() ? runtime.partition_output_elements() : 0U);
                        EXPECT_OK(runtime.backward_partition(grad.empty() ? ConstSpan<float>() : ConstSpan<float>(grad), grad_out));
                    }
                    grad = std::move(at_input);
                }
            }
            result.losses.push_back(loss);
        }
        // The norm over the gradients of all partitions, summed in the order of the layers.
        float square_sum = 0.0F;
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.gradient_square_sum(count, square_sum));
        }
        const float factor = config.gradient_clip_norm > 0.0F ? edgeist::ModelRuntime::gradient_clip_factor(config.gradient_clip_norm, square_sum) : 1.0F;
        result.clip_factors.push_back(factor);
        for (auto& node : nodes) {
            if (whole_model || config.gradient_clip_norm == 0.0F) {
                EXPECT_OK(node->runtime.apply_updates(count));
            } else {
                EXPECT_OK(node->runtime.apply_clipped_updates(count, factor));
            }
        }
    }

    const auto info = info_of(model);
    std::vector<std::byte> merged = model.trainable;
    for (auto& node : nodes) {
        EXPECT_EQ(node->runtime.stats().trained_samples, samples);
        copy_partition_parameters(info, node->runtime.partition(), node->trainable, merged);
        EXPECT_OK(node->runtime.reset_state());
    }
    result.final_trainable = decode_trainable(merged, info.layers[0].data_encoding);
    result.final_output = infer(nodes, exact_inputs(model.input_elements, 0));
    return result;
}

auto train(const Network& net, const Training& training, const std::vector<std::uint32_t>& starts = { 0 }, DataEncodingId encoding = DataEncodingId::Float32)
    -> TrainRun
{
    return train(build_model(net.spec, encoding), training_config(net, training, encoding), net.targets, starts);
}

void expect_same_run(const TrainRun& actual, const TrainRun& expected, const std::string& name)
{
    // Identical float operations in identical order: bit-identical results.
    expect_same_bits(actual.losses, expected.losses, name + " losses");
    expect_same_bits(actual.final_trainable, expected.final_trainable, name + " final trainable");
    expect_same_bits(actual.final_output, expected.final_output, name + " final output");
    expect_same_bits(actual.clip_factors, expected.clip_factors, name + " clip factors");
}

void expect_matches_python(const TrainRun& result, const GoldenMap& golden, const std::string& name)
{
    expect_vector_near(result.losses, require_key(golden, "losses"), 1.0e-5, name + " losses");
    expect_vector_near(result.final_trainable, require_key(golden, "final_trainable"), 1.0e-5, name + " final trainable");
    expect_vector_near(result.final_output, require_key(golden, "final_output"), 1.0e-5, name + " final output");
    expect_vector_near(result.clip_factors, require_key(golden, "clip_factors"), 1.0e-5, name + " clip factors");
}

// Which layers of a model changed their parameters.
auto changed_layers(const BuiltModel& model, const TrainRun& result) -> std::vector<bool>
{
    const auto info = info_of(model);
    const auto initial = decode_trainable(model.trainable, info.layers[0].data_encoding);
    const auto element_bytes = edgeist::data_encoding_bytes(info.layers[0].data_encoding);
    std::vector<bool> changed(info.layers.size(), false);
    edgeist::PartitionRange all;
    EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, all));
    std::size_t cursor = 0;
    edgeist::ParameterBlock block;
    while (edgeist::next_parameter_block(info, all, cursor, block)) {
        for (std::size_t i = block.offset / element_bytes; i < (block.offset + block.bytes) / element_bytes; ++i) {
            changed[block.layer] = changed[block.layer] || bits_of(initial[i]) != bits_of(result.final_trainable[i]);
        }
    }
    return changed;
}

struct GoldenCase {
    std::string name; // case of tools/golden_recurrent.py
    std::string network;
    Training training;
};

// TRAINING_CASES of tools/golden_recurrent.py.
auto golden_cases() -> std::vector<GoldenCase>
{
    using enum RuntimeMode;
    using enum OptimizerKind;
    const auto keep = RecurrentStateMode::KeepAcrossCalls;
    std::vector<GoldenCase> cases {
        // Stage 1: the recurrent layers are frozen, the layers behind them are trained.
        { "rnn_head_lstm_cls_last_sgd", "lstm_cls", { LastLayerTraining, 0, Sgd } },
        { "rnn_head_gru_cls_last_adam", "gru_cls", { LastLayerTraining, 0, Adam } },
        { "rnn_head_lstm_seq_prefix_sgd", "lstm_seq", { FrozenLayerTraining, 1, Sgd } },
        { "rnn_head_mixed_stack_prefix_adam", "mixed_stack", { FrozenLayerTraining, 3, Adam } },
        { "rnn_head_lstm_stack_last_sgd", "lstm_stack", { LastLayerTraining, 0, Sgd } },
        { "rnn_head_lstm_cls_last_momentum", "lstm_cls", { LastLayerTraining, 0, Momentum } },
        // Truncated BPTT.
        { "rnn_tbptt_lstm_cls_k1_sgd", "lstm_cls", { FullTraining, 0, Sgd, 1 } },
        { "rnn_tbptt_lstm_cls_k3_adam", "lstm_cls", { FullTraining, 0, Adam, 3 } },
        { "rnn_tbptt_gru_cls_k2_sgd", "gru_cls", { FullTraining, 0, Sgd, 2 } },
        { "rnn_tbptt_gru_seq_k2_adam", "gru_seq", { FullTraining, 0, Adam, 2 } },
        { "rnn_tbptt_lstm_seq_k3_sgd", "lstm_seq", { FullTraining, 0, Sgd, 3 } },
        { "rnn_tbptt_mixed_stack_k2_sgd", "mixed_stack", { FullTraining, 0, Sgd, 2 } },
        { "rnn_tbptt_mixed_stack_k4_adam", "mixed_stack", { FullTraining, 0, Adam, 4 } },
        { "rnn_tbptt_front_gru_k1_sgd", "front_gru", { FullTraining, 0, Sgd, 1 } },
        { "rnn_tbptt_front_lstm_k2_adam", "front_lstm", { FullTraining, 0, Adam, 2 } },
        { "rnn_tbptt_skip_gru_k2_sgd", "skip_gru", { FullTraining, 0, Sgd, 2 } },
        { "rnn_tbptt_gru_cls_k3_momentum", "gru_cls", { FullTraining, 0, Momentum, 3 } },
        { "rnn_tbptt_mixed_stack_prefix_k3_sgd", "mixed_stack", { FrozenLayerTraining, 1, Sgd, 3 } },
        // The state is kept from one training call to the next.
        { "rnn_keep_lstm_cls_sgd", "lstm_cls", { FullTraining, 0, Sgd, 8, 0.0F, keep } },
        { "rnn_keep_gru_seq_k2_adam", "gru_seq", { FullTraining, 0, Adam, 2, 0.0F, keep } },
        { "rnn_keep_head_lstm_stack_sgd", "lstm_stack", { LastLayerTraining, 0, Sgd, 0, 0.0F, keep } },
        // Gradient clipping.
        { "rnn_clip_lstm_cls_sgd", "lstm_cls", { FullTraining, 0, Sgd, 8, 0.05F } },
        { "rnn_clip_gru_seq_adam", "gru_seq", { FullTraining, 0, Adam, 8, 0.05F } },
        { "rnn_clip_mixed_front_gru_sgd", "front_gru", { FullTraining, 0, Sgd, 2, 0.3F } },
        { "rnn_clip_off_lstm_cls_sgd", "lstm_cls", { FullTraining, 0, Sgd, 8, 100.0F } },
        { "rnn_clip_head_gru_cls_sgd", "gru_cls", { LastLayerTraining, 0, Sgd, 0, 0.05F } },
    };
    // Stage 2: a window of 8 steps covers every sequence, so this is full BPTT.
    for (const auto& net : networks()) {
        cases.push_back({ std::string("rnn_bptt_") + net.name + "_sgd", net.name, { FullTraining, 0, Sgd, 8 } });
        cases.push_back({ std::string("rnn_bptt_") + net.name + "_adam", net.name, { FullTraining, 0, Adam, 8 } });
    }
    return cases;
}

void test_training_python_golden()
{
    std::size_t clipped_cases = 0;
    for (const auto& c : golden_cases()) {
        const auto& net = network(c.network);
        const auto result = train(net, c.training);
        expect_matches_python(result, run_python_case(c.name), c.name);
        // The mode trains the layers it names.
        const auto built = build_model(net.spec);
        const auto info = info_of(built);
        const auto changed = changed_layers(built, result);
        const auto config = training_config(net, c.training);
        for (std::size_t i = 0; i < info.layers.size(); ++i) {
            EXPECT_TRUE(changed[i] == edgeist::training_mode_trains_layer(info, config, i));
        }
        clipped_cases += std::any_of(result.clip_factors.begin(), result.clip_factors.end(), [](float f) { return f < 1.0F; }) ? 1U : 0U;
    }
    EXPECT_EQ(golden_cases().size(), 48U);
    EXPECT_EQ(clipped_cases, 4U);
}

void test_training_in_partitions()
{
    std::size_t runs = 0;
    std::size_t frozen_partitions = 0;
    for (const auto& c : golden_cases()) {
        const auto& net = network(c.network);
        const auto single = train(net, c.training);
        const auto built = build_model(net.spec);
        const auto info = info_of(built);
        const auto first_trained = edgeist::first_trained_layer(info, training_config(net, c.training));
        for (const auto& starts : valid_splits(net.spec)) {
            // The same kernels on the same values: every cut gives the bits of the single runtime.
            expect_same_run(train(net, c.training, starts), single, c.name + ", " + split_name(starts));
            for (std::size_t k = 1; k < starts.size(); ++k) {
                frozen_partitions += starts[k] <= first_trained ? 1U : 0U; // the partition in front of it has no backward pass
            }
            ++runs;
        }
    }
    EXPECT_TRUE(runs >= 100U);
    EXPECT_TRUE(frozen_partitions >= 20U);
    std::cout << "    " << runs << " partitioned training runs, " << frozen_partitions << " partitions without a backward pass\n";
}

// The loop of train() for partitions with every gradient that a runtime can return: each
// partition gets the gradient at its output and is asked for the one at its input wherever it
// is planned for that (ModelRuntime::provides_input_gradient: everywhere in FullTraining, as
// before the backward pass could end early; in the other modes behind the first trained layer).
auto train_with_all_gradients(const BuiltModel& model, const TrainingConfig& config, TargetMode targets, const std::vector<std::uint32_t>& starts) -> TrainRun
{
    TrainRun result;
    auto nodes = make_local_partitions(model, config, starts);
    for (std::size_t start = 0; start < kTrainingSamples; start += kTrainingBatch) {
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.begin_micro_batch());
        }
        for (std::size_t s = start; s < start + kTrainingBatch; ++s) {
            std::vector<float> activation = exact_inputs(model.input_elements, s);
            const auto target = exact_targets(model.output_elements, s, targets);
            for (auto& node : nodes) {
                std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
                EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation), Span<float>(next), ForwardMode::Training));
                activation = std::move(next);
            }
            float loss = 0.0F;
            (void)testsupport::backward_through_partitions(nodes, target, &loss);
            result.losses.push_back(loss);
        }
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.apply_updates(kTrainingBatch));
        }
        result.clip_factors.push_back(1.0F);
    }
    const auto info = info_of(model);
    std::vector<std::byte> merged = model.trainable;
    for (auto& node : nodes) {
        EXPECT_EQ(node->runtime.stats().trained_samples, kTrainingSamples);
        copy_partition_parameters(info, node->runtime.partition(), node->trainable, merged);
    }
    result.final_trainable = decode_trainable(merged, info.layers[0].data_encoding);
    result.final_output = infer(nodes, exact_inputs(model.input_elements, 0));
    return result;
}

void test_backward_pass_ends_at_the_first_trained_layer()
{
    // Models without recurrent layers: leaving out the layers in front of the first trained
    // layer changes no number. The old way to drive partitions still works and gives the same.
    const Network mlp { "mlp", { linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) }, LossKind::CrossEntropy, TargetMode::OneHot, false };
    const Network conv { "conv", { conv2d(1, 2, 6, 6, 3, 0, 1), relu(32), maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 3), softmax(3) },
        LossKind::CrossEntropy, TargetMode::OneHot, false };
    for (const auto* net : { &mlp, &conv }) {
        for (const auto& training : { Training { RuntimeMode::LastLayerTraining, 0, OptimizerKind::Sgd }, Training { RuntimeMode::FrozenLayerTraining, 2, OptimizerKind::Adam },
                 Training { RuntimeMode::FrozenLayerTraining, 4, OptimizerKind::Momentum }, Training { RuntimeMode::FullTraining, 0, OptimizerKind::Sgd } }) {
            const std::string name = std::string(net->name) + ", mode " + std::to_string(static_cast<int>(training.mode));
            const auto built = build_model(net->spec);
            const auto config = training_config(*net, training);
            const auto single = train(*net, training);
            for (const auto& starts : { std::vector<std::uint32_t> { 0, 2, 4 }, std::vector<std::uint32_t> { 0, 1 }, std::vector<std::uint32_t> { 0, 5 } }) {
                expect_same_run(train(*net, training, starts), single, name + ", gradients where they are needed, " + split_name(starts));
                expect_same_run(train_with_all_gradients(built, config, net->targets, starts), single, name + ", gradients everywhere, " + split_name(starts));
            }
        }
    }

    // Where the pass ends is a property of the model and the mode, the same on every partition.
    {
        const auto built = build_model(mlp.spec);
        const auto last = training_config(mlp, { RuntimeMode::LastLayerTraining });
        auto nodes = make_local_partitions(built, last, { 0, 2, 4 });
        EXPECT_TRUE(!nodes[0]->runtime.needs_output_gradient() && !nodes[1]->runtime.needs_output_gradient() && nodes[2]->runtime.needs_output_gradient());
        EXPECT_TRUE(!nodes[0]->runtime.input_gradient_is_needed() && !nodes[1]->runtime.input_gradient_is_needed() && !nodes[2]->runtime.input_gradient_is_needed());
        auto prefix = training_config(mlp, { RuntimeMode::FrozenLayerTraining, 2 });
        auto prefix_nodes = make_local_partitions(built, prefix, { 0, 2, 4 });
        EXPECT_TRUE(!prefix_nodes[0]->runtime.needs_output_gradient() && prefix_nodes[1]->runtime.needs_output_gradient());
        EXPECT_TRUE(!prefix_nodes[1]->runtime.input_gradient_is_needed() && prefix_nodes[2]->runtime.input_gradient_is_needed());
        LocalPartition inference(built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig { 2, 4 });
        EXPECT_TRUE(!inference.runtime.needs_output_gradient() && !inference.runtime.input_gradient_is_needed());

        // A partition without a backward pass takes no gradient; one with a backward pass needs it.
        const auto input = exact_inputs(6, 0);
        std::vector<float> a(8), b(6);
        EXPECT_OK(nodes[0]->runtime.forward_partition(ConstSpan<float>(input), Span<float>(a), ForwardMode::Training));
        EXPECT_OK(nodes[0]->runtime.backward_partition(ConstSpan<float>(), Span<float>()));
        EXPECT_EQ(nodes[0]->runtime.stats().trained_samples, 1U);
        EXPECT_CODE(nodes[0]->runtime.backward_partition(ConstSpan<float>(), Span<float>()), ErrorCode::InvalidArgument); // the forward is used up
        EXPECT_OK(prefix_nodes[0]->runtime.forward_partition(ConstSpan<float>(input), Span<float>(a), ForwardMode::Training));
        EXPECT_OK(prefix_nodes[1]->runtime.forward_partition(ConstSpan<float>(a), Span<float>(b), ForwardMode::Training));
        EXPECT_CODE(prefix_nodes[1]->runtime.backward_partition(ConstSpan<float>(), Span<float>()), ErrorCode::BufferTooSmall);
        // Asking a partition without a backward pass for its input gradient needs the gradient at its output.
        std::vector<float> g(6, 0.0F);
        EXPECT_CODE(prefix_nodes[0]->runtime.backward_partition(ConstSpan<float>(), Span<float>(g)), ErrorCode::BufferTooSmall);
    }

    // The gradient at the model input can be asked for where the backward pass is planned
    // through all layers: in FullTraining, and in a mode whose first trained layer is the first
    // layer of the model. It does not depend on which layers are trained. A runtime whose mode
    // trains only layers further behind keeps nothing for the layers in front of them (the
    // memory follows the backward pass, training_plan.hpp) and turns the request down.
    {
        const auto built = build_model(mlp.spec);
        const auto input = exact_inputs(6, 1);
        const auto target = exact_targets(4, 1, TargetMode::OneHot);
        std::vector<std::vector<float>> gradients;
        for (const auto& training : { Training { RuntimeMode::FullTraining, 0 }, Training { RuntimeMode::FrozenLayerTraining, 0 } }) {
            LocalPartition node(built, training_config(mlp, training), edgeist::PartitionConfig {});
            EXPECT_TRUE(node.runtime.provides_input_gradient());
            std::vector<float> output(4, 0.0F);
            std::vector<float> gradient(6, 0.0F);
            EXPECT_OK(node.runtime.forward_partition(ConstSpan<float>(input), Span<float>(output), ForwardMode::Training));
            EXPECT_OK(node.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(gradient)));
            gradients.push_back(gradient);
        }
        expect_same_bits(gradients[1], gradients[0], "input gradient with a frozen prefix of no layers");
        EXPECT_TRUE(std::any_of(gradients[0].begin(), gradients[0].end(), [](float v) { return v != 0.0F; }));
        for (const auto& training : { Training { RuntimeMode::LastLayerTraining, 0 }, Training { RuntimeMode::FrozenLayerTraining, 4 } }) {
            LocalPartition node(built, training_config(mlp, training), edgeist::PartitionConfig {});
            EXPECT_TRUE(!node.runtime.provides_input_gradient());
            std::vector<float> output(4, 0.0F);
            std::vector<float> gradient(6, 0.0F);
            EXPECT_OK(node.runtime.forward_partition(ConstSpan<float>(input), Span<float>(output), ForwardMode::Training));
            expect_status(node.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(gradient)), ErrorCode::InvalidArgument,
                "no backward pass is planned through its first layers", "input gradient in front of the first trained layer");
            EXPECT_EQ(node.runtime.stats().trained_samples, 0U);
            // The sample is replayed without the request.
            EXPECT_OK(node.runtime.forward_partition(ConstSpan<float>(input), Span<float>(output), ForwardMode::Training));
            EXPECT_OK(node.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>()));
            EXPECT_EQ(node.runtime.stats().trained_samples, 1U);
        }
    }

    // A frozen recurrent layer has no cache: the gradient at an input in front of it cannot
    // be asked for. With a window and a trained recurrent layer it can.
    {
        const auto& net = network("lstm_cls");
        const auto built = build_model(net.spec);
        const auto input = exact_inputs(15, 0);
        const auto target = exact_targets(3, 0, TargetMode::OneHot);
        std::vector<float> output(3, 0.0F);
        std::vector<float> gradient(15, 0.0F);
        for (const std::uint32_t window : { 0U, 4U }) {
            LocalPartition head(built, training_config(net, { RuntimeMode::LastLayerTraining, 0, OptimizerKind::Sgd, window }), edgeist::PartitionConfig {});
            EXPECT_OK(head.runtime.forward_partition(ConstSpan<float>(input), Span<float>(output), ForwardMode::Training));
            expect_status(head.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(gradient)), ErrorCode::InvalidArgument,
                "recurrent layer that the training mode does not train", "input gradient through a frozen recurrent layer");
            // The sample is replayed without the request.
            EXPECT_OK(head.runtime.forward_partition(ConstSpan<float>(input), Span<float>(output), ForwardMode::Training));
            EXPECT_OK(head.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>()));
        }
        LocalPartition full(built, training_config(net, { RuntimeMode::FullTraining, 0, OptimizerKind::Sgd, 2 }), edgeist::PartitionConfig {});
        EXPECT_OK(full.runtime.forward_partition(ConstSpan<float>(input), Span<float>(output), ForwardMode::Training));
        EXPECT_OK(full.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(gradient)));
        // The window covers the last two of the five steps: the first nine input values get no gradient.
        for (std::size_t i = 0; i < 15; ++i) {
            EXPECT_TRUE((gradient[i] == 0.0F) == (i < 9U));
        }
    }
}

void test_training_and_state()
{
    const auto& net = network("lstm_cls");
    const auto built = build_model(net.spec);
    const auto run = [&](RecurrentStateMode mode, bool inference_between, bool reset_between, std::uint32_t window) {
        auto config = training_config(net, { window == 0U ? RuntimeMode::LastLayerTraining : RuntimeMode::FullTraining, 0, OptimizerKind::Sgd, window, 0.0F, mode });
        LocalPartition node(built, config, edgeist::PartitionConfig {});
        TrainRun result;
        std::vector<float> ignored(3, 0.0F);
        for (std::size_t s = 0; s < 6; ++s) {
            if (s % 2U == 0U) {
                EXPECT_OK(node.runtime.begin_micro_batch());
            }
            if (inference_between) {
                EXPECT_OK(node.runtime.inference(ConstSpan<float>(exact_inputs(15, s + 7U)), Span<float>(ignored)));
            }
            if (reset_between) {
                EXPECT_OK(node.runtime.reset_state());
            }
            float loss = 0.0F;
            EXPECT_OK(node.runtime.train_sample(ConstSpan<float>(exact_inputs(15, s)), ConstSpan<float>(exact_targets(3, s, TargetMode::OneHot)), &loss));
            result.losses.push_back(loss);
            if (s % 2U == 1U) {
                EXPECT_OK(node.runtime.apply_updates(2));
            }
        }
        result.final_trainable = decode_trainable(node.trainable, DataEncodingId::Float32);
        return result;
    };
    for (const std::uint32_t window : { 0U, 3U }) {
        const std::string tag = "window " + std::to_string(window);
        const auto reset = run(RecurrentStateMode::ResetPerCall, false, false, window);
        const auto keep = run(RecurrentStateMode::KeepAcrossCalls, false, false, window);
        // A training call is a call: with the state kept, the second sample already differs.
        EXPECT_TRUE(bits_of(keep.losses[0]) == bits_of(reset.losses[0]) && keep.losses[1] != reset.losses[1]);
        // ResetPerCall: nothing outside a call matters.
        expect_same_bits(run(RecurrentStateMode::ResetPerCall, true, false, window).final_trainable, reset.final_trainable, tag + ", inference between samples, reset");
        // KeepAcrossCalls: an inference call in between advances the state ...
        EXPECT_TRUE(run(RecurrentStateMode::KeepAcrossCalls, true, false, window).final_trainable != keep.final_trainable);
        // ... and reset_state() in front of every sample is ResetPerCall.
        const auto reset_by_hand = run(RecurrentStateMode::KeepAcrossCalls, true, true, window);
        expect_same_bits(reset_by_hand.losses, reset.losses, tag + ", reset_state in front of every sample: losses");
        expect_same_bits(reset_by_hand.final_trainable, reset.final_trainable, tag + ", reset_state in front of every sample: parameters");
    }
}

void test_gradient_clipping()
{
    // The factor: max_norm / (norm + 1e-6), at most 1.
    EXPECT_EQ(edgeist::ModelRuntime::gradient_clip_factor(1.0F, 0.0F), 1.0F);
    EXPECT_EQ(edgeist::ModelRuntime::gradient_clip_factor(5.0F, 16.0F), 1.0F);
    EXPECT_EQ(edgeist::ModelRuntime::gradient_clip_factor(4.25F, 1806.25F), 4.25F / (42.5F + 1.0e-6F));
    EXPECT_EQ(edgeist::ModelRuntime::gradient_clip_factor(1.0F, 1.0F), 1.0F / (1.0F + 1.0e-6F));
    EXPECT_TRUE(edgeist::ModelRuntime::gradient_clip_factor(1.0F, 1.0F) < 1.0F);
    EXPECT_EQ(edgeist::ModelRuntime::gradient_clip_factor(1.0F, std::numeric_limits<float>::infinity()), 0.0F);
    EXPECT_EQ(edgeist::ModelRuntime::gradient_clip_factor(1.0F, std::numeric_limits<float>::quiet_NaN()), 1.0F); // not repaired

    // It applies to every model: a plain MLP against the golden model, alone and in partitions.
    const Network mlp { "mlp", { linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) }, LossKind::CrossEntropy, TargetMode::OneHot, false };
    struct MlpCase {
        const char* name;
        OptimizerKind optimizer;
        float clip_norm;
        std::size_t clipped_batches;
    };
    TrainRun unclipped;
    for (const auto& c : { MlpCase { "clip_mlp_off_sgd", OptimizerKind::Sgd, 100.0F, 0 }, MlpCase { "clip_mlp_sgd", OptimizerKind::Sgd, 0.05F, 4 },
             MlpCase { "clip_mlp_adam", OptimizerKind::Adam, 0.05F, 4 }, MlpCase { "clip_mlp_mixed_sgd", OptimizerKind::Sgd, 0.62F, 3 } }) {
        const auto built = build_model(mlp.spec);
        const auto config = training_config(mlp, { RuntimeMode::FullTraining, 0, c.optimizer, 0, c.clip_norm });
        const auto single = train(built, config, mlp.targets, { 0 }, 8);
        expect_matches_python(single, run_python_case(c.name), c.name);
        EXPECT_EQ(static_cast<std::size_t>(std::count_if(single.clip_factors.begin(), single.clip_factors.end(), [](float f) { return f < 1.0F; })), c.clipped_batches);
        for (const auto& starts : { std::vector<std::uint32_t> { 0, 2, 4 }, std::vector<std::uint32_t> { 0, 4 }, std::vector<std::uint32_t> { 0, 1, 2, 3, 4, 5 } }) {
            expect_same_run(train(built, config, mlp.targets, starts, 8), single, std::string(c.name) + ", " + split_name(starts));
        }
        if (c.clip_norm == 100.0F) {
            // A clip value above every norm is no clipping, bit for bit.
            auto off = config;
            off.gradient_clip_norm = 0.0F;
            unclipped = train(built, off, mlp.targets, { 0 }, 8);
            expect_same_run(single, unclipped, "a clip value above every norm");
        } else if (c.optimizer == OptimizerKind::Sgd) {
            EXPECT_TRUE(single.final_trainable != unclipped.final_trainable);
        }
    }

    // The calls of a partitioned run are checked.
    {
        const auto built = build_model(mlp.spec);
        const auto config = training_config(mlp, { RuntimeMode::FullTraining, 0, OptimizerKind::Sgd, 0, 0.5F });
        auto nodes = make_local_partitions(built, config, { 0, 2 });
        // A partition does not know the norm of the model.
        expect_status(nodes[0]->runtime.apply_updates(1), ErrorCode::InvalidArgument, "apply_clipped_updates", "clipping on a partition");
        EXPECT_CODE(nodes[0]->runtime.apply_clipped_updates(1, 1.5F), ErrorCode::InvalidArgument);
        EXPECT_CODE(nodes[0]->runtime.apply_clipped_updates(1, -0.1F), ErrorCode::InvalidArgument);
        EXPECT_CODE(nodes[0]->runtime.apply_clipped_updates(1, std::numeric_limits<float>::quiet_NaN()), ErrorCode::InvalidArgument);
        EXPECT_CODE(nodes[0]->runtime.apply_clipped_updates(0, 1.0F), ErrorCode::InvalidArgument);
        float sum = 3.0F;
        EXPECT_CODE(nodes[0]->runtime.gradient_square_sum(0, sum), ErrorCode::InvalidArgument);
        EXPECT_OK(nodes[0]->runtime.gradient_square_sum(2, sum));
        EXPECT_EQ(sum, 3.0F); // no gradients yet: the sum continues unchanged
        EXPECT_OK(nodes[0]->runtime.apply_clipped_updates(1, 0.0F));
        LocalPartition inference(built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        EXPECT_CODE(inference.runtime.gradient_square_sum(1, sum), ErrorCode::DisabledFeature);
        EXPECT_CODE(inference.runtime.apply_clipped_updates(1, 1.0F), ErrorCode::DisabledFeature);
        edgeist::ModelRuntime fresh;
        EXPECT_CODE(fresh.gradient_square_sum(1, sum), ErrorCode::NotInitialized);
        EXPECT_CODE(fresh.apply_clipped_updates(1, 1.0F), ErrorCode::NotInitialized);
    }

    // The sum is the squares of the averaged gradients, continued from partition to partition.
    {
        const Network tiny { "tiny", { linear(2, 1) }, LossKind::MeanSquaredError, TargetMode::Regression, false };
        const auto built = build_model({ linear(2, 1).with_weights({ 0.5F, -0.25F }).with_bias({ 0.125F }) });
        LocalPartition node(built, training_config(tiny, { RuntimeMode::FullTraining, 0, OptimizerKind::Sgd, 0, 0.5F }), edgeist::PartitionConfig {});
        EXPECT_OK(node.runtime.begin_micro_batch());
        // y = 0.5 * 2 - 0.25 * 4 + 0.125 = 0.125; MSE gradient 2 * (y - t) = 2 for t = -0.875.
        const std::vector<float> x { 2.0F, 4.0F };
        const std::vector<float> t { -0.875F };
        EXPECT_OK(node.runtime.train_sample(ConstSpan<float>(x), ConstSpan<float>(t)));
        EXPECT_OK(node.runtime.train_sample(ConstSpan<float>(x), ConstSpan<float>(t)));
        float sum = 0.0F;
        EXPECT_OK(node.runtime.gradient_square_sum(2, sum)); // averaged gradient (4, 8, 2)
        EXPECT_EQ(sum, 84.0F);
        EXPECT_OK(node.runtime.gradient_square_sum(2, sum));
        EXPECT_EQ(sum, 168.0F);
        // The step: w -= 0.05 * g * 0.5 / (sqrt(84) + 1e-6).
        EXPECT_OK(node.runtime.apply_updates(2));
        const float factor = 0.5F / (std::sqrt(84.0F) + 1.0e-6F);
        const auto trained = decode_trainable(node.trainable, DataEncodingId::Float32);
        expect_same_bits(trained, { 0.5F - 0.05F * (4.0F * factor), -0.25F - 0.05F * (8.0F * factor), 0.125F - 0.05F * (2.0F * factor) }, "a clipped step");
    }
}

void test_training_in_lower_precision()
{
    // fp16 and int8 as training data type: the tensors and the gradients that the layers hand
    // on are rounded, state and gates are not. Partitions still compute what one runtime computes.
    std::size_t runs = 0;
    for (const auto& c : golden_cases()) {
        if (c.name.find("_adam") != std::string::npos && c.name.find("mixed_stack") == std::string::npos) {
            continue; // every network with SGD, one of them with Adam as well
        }
        const auto& net = network(c.network);
        const auto fp32 = train(net, c.training);
        for (const auto encoding : { DataEncodingId::Float16, DataEncodingId::Int8 }) {
            const std::string tag = c.name + " " + encoding_name(encoding);
            const auto single = train(net, c.training, { 0 }, encoding);
            for (const auto& starts : valid_splits(net.spec)) {
                expect_same_run(train(net, c.training, starts, encoding), single, tag + ", " + split_name(starts));
                ++runs;
            }
            if (encoding == DataEncodingId::Float16) {
                expect_vectors_close(single.losses, fp32.losses, 2.0e-2, tag + " losses close to fp32");
                expect_vectors_close(single.final_trainable, fp32.final_trainable, 2.0e-2, tag + " parameters close to fp32");
                EXPECT_TRUE(single.final_trainable != fp32.final_trainable);
            }
        }
    }
    EXPECT_TRUE(runs >= 60U);
    std::cout << "    " << runs << " partitioned training runs in fp16 and int8\n";
}
#endif // EDGEIST_ENABLE_TRAINING

// --- Random models against a second executor ---------------------------------------------------------
//
// Stacks of recurrent layers with an optional Linear layer behind them, executed by the
// runtime and by the second implementation above, which keeps every tensor in a vector of its
// own. Outputs are compared bit for bit in every execution type, also over several calls
// with the state kept and across a partition cut; with training compiled in, so are the
// parameters after one SGD step with a random window.

struct RandomModel {
    std::vector<LayerSpec> spec;
    std::size_t recurrent_layers { 0 };
    bool head { false };
};

auto random_model(Rng& rng) -> RandomModel
{
    RandomModel model;
    model.recurrent_layers = rng.range(1, 3);
    const std::uint32_t steps = rng.range(1, 6);
    std::uint32_t features = rng.range(1, 5);
    model.head = rng.chance(60);
    for (std::size_t i = 0; i < model.recurrent_layers; ++i) {
        const std::uint32_t hidden = rng.range(1, 5);
        const bool last = i + 1U == model.recurrent_layers;
        // Stacked layers hand on the sequence; the last one may return either.
        const bool sequences = !last || rng.chance(50);
        auto layer = rng.chance(50) ? lstm(features, hidden, steps) : gru(features, hidden, steps);
        model.spec.push_back(sequences ? layer.sequences() : layer);
        features = sequences && last ? steps * hidden : hidden;
    }
    if (model.head) {
        model.spec.push_back(linear(features, rng.range(1, 4)));
    }
    return model;
}

auto parameter_view(const std::vector<std::byte>& trainable, const edgeist::LayerInfo& layer, bool bias) -> ConstTypedTensorView
{
    const auto type = edgeist::data_encoding_to_numeric_type(layer.data_encoding);
    const std::size_t elements = bias ? layer.bias_trainable : layer.weights_trainable;
    const std::size_t offset = bias ? layer.offsets.biasTrainableOffset : layer.offsets.weightsTrainableOffset;
    return { edgeist::ConstByteSpan(trainable.data() + offset, edgeist::typed_tensor_bytes(elements, type)), type, elements, kTestParamScale };
}

// The second executor: one state per recurrent layer, kept between calls.
struct ReferenceModel {
    edgeist::ModelInfo info;
    std::vector<std::byte> trainable;
    NumericDataType type { NumericDataType::Float32 };
    float tensor_scale { 1.0F / 64.0F }; // QuantizationConfig::activation_scale
    std::vector<RefLayer> layers; // one per layer of the model; empty entries for other layers
    std::vector<RefState> states;
    // The last call: the input of every layer as the layer read it, and the runs of the recurrent layers.
    std::vector<std::vector<float>> inputs;
    std::vector<RefForward> runs;

    ReferenceModel(const BuiltModel& built, DataEncodingId encoding)
        : info(info_of(built))
        , trainable(built.trainable)
        , type(edgeist::data_encoding_to_numeric_type(encoding))
    {
        for (const auto& layer : info.layers) {
            if (edgeist::layer_is_recurrent(layer.id)) {
                layers.push_back(make_ref_layer(layer.id == edgeist::LayerId::LSTM ? RecurrentKind::Lstm : RecurrentKind::Gru, layer.input_size,
                    layer.hidden_size, layer.time_steps, layer.return_sequences, parameter_view(trainable, layer, false), parameter_view(trainable, layer, true)));
                states.push_back({ std::vector<float>(layer.hidden_size, 0.0F), std::vector<float>(layer.hidden_size, 0.0F) });
            } else {
                layers.emplace_back();
                states.emplace_back();
            }
        }
    }

    // What a tensor of the runtime holds for these values: stored in the execution type.
    [[nodiscard]] auto stored(const std::vector<float>& values) const -> std::vector<float>
    {
        return decode(encode(values, type, tensor_scale), type, tensor_scale);
    }

    void reset()
    {
        for (auto& state : states) {
            std::fill(state.h.begin(), state.h.end(), 0.0F);
            std::fill(state.c.begin(), state.c.end(), 0.0F);
        }
    }

    auto forward(const std::vector<float>& input, bool keep_state) -> std::vector<float>
    {
        if (!keep_state) {
            reset();
        }
        inputs.clear();
        runs.assign(info.layers.size(), RefForward {});
        std::vector<float> tensor = stored(input);
        for (std::size_t i = 0; i < info.layers.size(); ++i) {
            const auto& layer = info.layers[i];
            inputs.push_back(tensor);
            if (edgeist::layer_is_recurrent(layer.id)) {
                runs[i] = ref_forward(layers[i], tensor, states[i]);
                tensor = stored(runs[i].output(layers[i]));
            } else {
                // The Linear layer behind the stack is not under test here: the layer itself computes it.
                const auto x = encode(tensor, type, tensor_scale);
                std::vector<std::byte> y(edgeist::typed_tensor_bytes(layer.output.width, type));
                EXPECT_OK(edgeist::layers::LinearLayer::forward(const_view(x, type, tensor_scale), parameter_view(trainable, layer, false),
                    parameter_view(trainable, layer, true), mutable_view(y, type, tensor_scale), layer.input.width, layer.output.width));
                tensor = decode(y, type, tensor_scale);
            }
        }
        return tensor;
    }

#if EDGEIST_ENABLE_TRAINING
    // The trainable image (fp32) after one SGD step on one sample with the mean squared error,
    // following the preceding forward() call for the same input.
    auto sgd_step(const std::vector<float>& prediction, const std::vector<float>& target, std::size_t window, float learning_rate) const -> std::vector<float>
    {
        auto image = decode_trainable(trainable, DataEncodingId::Float32);
        std::vector<float> gradient(prediction.size(), 0.0F);
        EXPECT_OK(edgeist::losses::gradient(LossKind::MeanSquaredError, ConstSpan<float>(prediction), ConstSpan<float>(target), Span<float>(gradient)));
        for (std::size_t i = info.layers.size(); i-- > 0;) {
            const auto& layer = info.layers[i];
            const std::size_t weights_at = layer.offsets.weightsTrainableOffset / sizeof(float);
            const std::size_t bias_at = layer.offsets.biasTrainableOffset / sizeof(float);
            std::vector<float> grad_weights;
            std::vector<float> grad_bias;
            std::vector<float> grad_input;
            if (edgeist::layer_is_recurrent(layer.id)) {
                const auto gradients = ref_backward(layers[i], runs[i], gradient, window, true, zero_gradients(layers[i]));
                grad_weights = gradients.weights;
                grad_bias = gradients.bias;
                grad_input = gradients.input;
            } else {
                // Linear: g x^T, g, and W^T g summed over the outputs in ascending order.
                const std::size_t in = layer.input.width;
                const std::size_t out = layer.output.width;
                grad_weights.assign(in * out, 0.0F);
                grad_bias.assign(out, 0.0F);
                grad_input.assign(in, 0.0F);
                for (std::size_t o = 0; o < out; ++o) {
                    grad_bias[o] += gradient[o];
                    for (std::size_t k = 0; k < in; ++k) {
                        grad_weights[o * in + k] += gradient[o] * inputs[i][k];
                        grad_input[k] += gradient[o] * image[weights_at + o * in + k];
                    }
                }
            }
            for (std::size_t k = 0; k < grad_weights.size(); ++k) {
                image[weights_at + k] -= learning_rate * grad_weights[k];
            }
            for (std::size_t k = 0; k < grad_bias.size(); ++k) {
                image[bias_at + k] -= learning_rate * grad_bias[k];
            }
            gradient = grad_input;
        }
        return image;
    }
#endif
};

void test_random_models_against_a_second_executor()
{
    Rng rng(2026);
    std::size_t stacked = 0;
    std::size_t with_head = 0;
    std::size_t cut = 0;
    std::size_t trained = 0;
    for (std::size_t round = 0; round < 90; ++round) {
        const auto model = random_model(rng);
        const auto encoding = rng.pick(kEncodings);
        const bool keep = rng.chance(50);
        const std::string name = "random model " + std::to_string(round) + " (" + std::to_string(model.spec.size()) + " layers, " + encoding_name(encoding)
            + (keep ? ", state kept)" : ", state reset)");
        const auto built = build_model(model.spec, encoding);
        const auto config = inference_config(encoding, keep ? RecurrentStateMode::KeepAcrossCalls : RecurrentStateMode::ResetPerCall);
        ReferenceModel reference(built, encoding);
        stacked += model.recurrent_layers > 1U ? 1U : 0U;
        with_head += model.head ? 1U : 0U;

        // Three calls through one runtime, and through two partitions at a random cut.
        std::vector<std::uint32_t> starts { 0U };
        if (model.spec.size() > 1U && rng.chance(60)) {
            starts.push_back(rng.range(1, static_cast<std::uint32_t>(model.spec.size() - 1U)));
            ++cut;
        }
        auto single = make_local_partitions(built, config, { 0 });
        auto split = make_local_partitions(built, config, starts);
        for (std::size_t call = 0; call < 3; ++call) {
            const auto input = random_floats(rng, built.input_elements);
            const auto expected = reference.forward(input, keep);
            expect_same_floats(infer(single, input), expected, name + ", call " + std::to_string(call));
            expect_same_floats(infer(split, input), expected, name + ", call " + std::to_string(call) + " in partitions");
            if (keep && call == 1U && rng.chance(50)) {
                reference.reset();
                EXPECT_OK(single[0]->runtime.reset_state());
                for (auto& node : split) {
                    EXPECT_OK(node->runtime.reset_state());
                }
            }
        }

#if EDGEIST_ENABLE_TRAINING
        if (encoding != DataEncodingId::Float32) {
            continue;
        }
        // One SGD step on one sample, back-propagated through a random window.
        const std::uint32_t steps = reference.info.layers[0].time_steps;
        const std::uint32_t window = rng.chance(25) ? steps + rng.range(0, 3) : rng.range(1, steps);
        Network net { "random", model.spec, LossKind::MeanSquaredError, TargetMode::Regression, false };
        auto training = training_config(net, { RuntimeMode::FullTraining, 0, OptimizerKind::Sgd, window, 0.0F, config.recurrent_state_mode });
        training.learning_rate = 0.125F;
        const auto input = random_floats(rng, built.input_elements);
        const auto target = random_floats(rng, built.output_elements);
        LocalPartition node(built, training, edgeist::PartitionConfig {});
        ReferenceModel fresh(built, encoding);
        if (keep) {
            // A call before the training call leaves a state: the training call starts from it.
            const auto before = random_floats(rng, built.input_elements);
            std::vector<float> ignored(built.output_elements, 0.0F);
            EXPECT_OK(node.runtime.inference(ConstSpan<float>(before), Span<float>(ignored)));
            fresh.forward(before, true);
        }
        const auto prediction = fresh.forward(input, keep);
        EXPECT_OK(node.runtime.begin_micro_batch());
        EXPECT_OK(node.runtime.train_sample(ConstSpan<float>(input), ConstSpan<float>(target)));
        EXPECT_OK(node.runtime.apply_updates(1));
        expect_same_floats(decode_trainable(node.trainable, encoding), fresh.sgd_step(prediction, target, window, training.learning_rate),
            name + ", parameters after one step with a window of " + std::to_string(window));
        ++trained;
#endif
    }
    EXPECT_TRUE(stacked >= 30U && with_head >= 30U && cut >= 20U);
    std::cout << "    90 random models, " << stacked << " stacked, " << with_head << " with a Linear layer, " << cut << " cut into two partitions, " << trained
              << " trained for one step\n";
#if EDGEIST_ENABLE_TRAINING
    EXPECT_TRUE(trained >= 15U);
#else
    EXPECT_EQ(trained, 0U);
#endif
}

// --- The distributed stack ---------------------------------------------------------------------------
//
// Recurrent models on a cluster of in-process nodes that talk over the loopback transport, as
// in tests/test_distributed.cpp: every worker runs on its own thread.

using namespace edgeist::distributed;

struct Device {
    std::vector<std::byte> factory;
    std::vector<std::byte> sram;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;
    std::size_t flash_sectors;
    edgeist::SimulatedFlashDriver flash;
    edgeist::CheckpointManager checkpoints;
    LoopbackTransport transport;

    Device(const BuiltModel& built, LoopbackHub& hub, NodeIndex index)
        : factory(built.trainable)
        , sram(built.trainable)
        , scratch(1U << 20U)
        , arena(edgeist::ByteSpan(scratch.data(), scratch.size()))
        , storage(edgeist::ByteSpan(sram.data(), sram.size()))
        , flash_sectors(std::max<std::size_t>(16U, 2U * ((built.trainable.size() + 2U * edgeist::kCheckpointHeaderBytes + 255U) / 256U)))
        , flash(flash_sectors * 256U, 256U, 16U)
        , checkpoints(flash, edgeist::ConstByteSpan(factory.data(), factory.size()), edgeist::model_fingerprint(model_span(built)))
        , transport(hub, index)
    {
    }
};

struct Cluster {
    BuiltModel built;
    std::vector<edgeist::PartitionConfig> partitions;
    NodeConfig node_config;
    LoopbackHub hub;
    std::vector<std::unique_ptr<Device>> devices;
    Coordinator coordinator;
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::thread> threads;
    std::vector<Status> worker_results;

    Cluster(const BuiltModel& model, const TrainingConfig& config, const std::vector<std::uint32_t>& starts)
        : built(model)
        , partitions(make_partitions(starts))
        , hub(static_cast<NodeIndex>(starts.size()))
    {
        node_config.partitions = ConstSpan<edgeist::PartitionConfig>(partitions.data(), partitions.size());
        node_config.io_timeout_ms = 1000;
        node_config.flash_timeout_ms = 1000;
        worker_results.assign(starts.size(), Status::success());
        for (std::size_t i = 0; i < starts.size(); ++i) {
            devices.push_back(std::make_unique<Device>(built, hub, static_cast<NodeIndex>(i)));
            auto& device = *devices.back();
            const edgeist::ByteSpan image(device.sram.data(), device.sram.size());
            EXPECT_OK(device.checkpoints.init());
            EXPECT_OK(device.checkpoints.load_latest(image));
            EXPECT_OK(device.runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, device.storage, device.arena, config, partitions[i]));
            if (i == 0) {
                EXPECT_OK(coordinator.init(device.transport, device.runtime, image, node_config, device.arena, &device.checkpoints));
            } else {
                workers.push_back(std::make_unique<Worker>());
                EXPECT_OK(workers.back()->init(device.transport, device.runtime, image, node_config, device.arena, &device.checkpoints));
            }
        }
    }

    ~Cluster() { stop(); }

    void start()
    {
        for (std::size_t i = 0; i < workers.size(); ++i) {
            threads.emplace_back([this, i] { worker_results[i + 1U] = workers[i]->serve(3000); });
        }
    }

    // Ends the session if it is still open and waits for the worker threads.
    void stop()
    {
        if (coordinator.session_active()) {
            (void)coordinator.end_session();
        }
        for (auto& thread : threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        threads.clear();
    }

    // The end of a run without errors on any node.
    void finish(const std::string& name)
    {
        EXPECT_OK(coordinator.end_session());
        stop();
        for (std::size_t i = 1; i < devices.size(); ++i) {
            if (!worker_results[i].ok() || workers[i - 1U]->stats().errors_reported != 0U) {
                fail("worker served the session without errors", __FILE__, __LINE__, name + ", node " + std::to_string(i) + ": " + status_text(worker_results[i]));
            }
        }
    }
};

void test_distributed_protocol_additions()
{
    // Version 2 of the protocol: in every frame header and in the hello of the socket transports.
    EXPECT_EQ(kProtocolVersion, 2U);
    std::array<std::byte, kHelloBytes> hello {};
    encode_hello(hello.data(), 1, 3);
    EXPECT_TRUE(hello[6] == std::byte { 2 });
    NodeIndex peer = kNoNode;
    EXPECT_OK(decode_hello(hello.data(), 3, peer));
    hello[6] = std::byte { 1 }; // a node that still speaks version 1
    EXPECT_CODE(decode_hello(hello.data(), 3, peer), ErrorCode::ProtocolError);
    {
        LoopbackHub hub(2);
        LoopbackTransport a(hub, 0);
        LoopbackTransport b(hub, 1);
        EXPECT_OK(a.connect(100));
        std::array<std::byte, 64> tx {};
        std::array<std::byte, 64> rx {};
        EXPECT_OK(send_frame(a, 1, edgeist::ByteSpan(tx.data(), tx.size()), FrameHeader { MessageType::ResetState, 0, 3U, 0U }));
        EXPECT_TRUE(tx[4] == std::byte { 2 } && tx[5] == std::byte { 0x22 });
        FrameHeader received;
        EXPECT_OK(recv_frame(b, 0, edgeist::ByteSpan(rx.data(), rx.size()), 100, received));
        EXPECT_TRUE(received.type == MessageType::ResetState && received.payload_bytes == 0U);
        // A frame of the version before is not accepted. (Its CRC is right for its own bytes.)
        tx[4] = std::byte { 1 };
        edgeist::distributed::put_u32(tx.data() + 16,
            edgeist::crc32(edgeist::ConstByteSpan(tx.data() + kFrameHeaderBytes, 0U), edgeist::crc32(edgeist::ConstByteSpan(tx.data(), 16U))));
        EXPECT_OK(a.send(1, edgeist::ConstByteSpan(tx.data(), kFrameHeaderBytes)));
        expect_status(recv_frame(b, 0, edgeist::ByteSpan(rx.data(), rx.size()), 100, received), ErrorCode::ProtocolError, "protocol version", "old frame");
    }
    EXPECT_TRUE(std::string(message_type_name(MessageType::ResetState)) == "ResetState");
    EXPECT_TRUE(std::string(message_type_name(MessageType::GradientNorm)) == "GradientNorm");
    EXPECT_EQ(static_cast<int>(MessageType::ResetState), 0x22);
    EXPECT_EQ(static_cast<int>(MessageType::GradientNorm), 0x23);
    EXPECT_EQ(kUpdateBytes, 8U);
    EXPECT_EQ(kGradientNormBytes, 8U);

    // The new fields of the configuration are part of what the nodes of a session agree on.
    TrainingConfig config;
    const auto base = training_config_hash(config);
    config.recurrent_state_mode = RecurrentStateMode::KeepAcrossCalls;
    EXPECT_TRUE(training_config_hash(config) != base);
    config = {};
    config.bptt_window = 16;
    EXPECT_TRUE(training_config_hash(config) != base);
    config = {};
    config.gradient_clip_norm = 1.0F;
    EXPECT_TRUE(training_config_hash(config) != base);
    config = {};
    EXPECT_EQ(training_config_hash(config), base);
}

void test_distributed_recurrent_model()
{
    // Inference: the chain of nodes computes the bits of one runtime, whichever node holds the
    // recurrent layers. With the state kept, every node carries the state of its own layers,
    // and Coordinator::reset_state() sets it to zero on all of them.
    struct InferenceRun {
        const char* network;
        std::vector<std::uint32_t> starts;
    };
    const std::vector<InferenceRun> inference_runs {
        { "lstm_cls", { 0, 1 } }, // the LSTM alone on node 0
        { "lstm_cls", { 0 } }, // a cluster of one node
        { "mixed_stack", { 0, 1, 2, 3 } }, // one recurrent layer per node
        { "front_gru", { 0, 1, 2 } }, // the GRU alone on a worker
        { "skip_gru", { 0, 1, 3 } }, // the GRU at the start of a block on a worker
    };
    for (const auto& run : inference_runs) {
        const auto& net = network(run.network);
        for (const auto encoding : kEncodings) {
            for (const auto state_mode : { RecurrentStateMode::ResetPerCall, RecurrentStateMode::KeepAcrossCalls }) {
                const std::string name = std::string(run.network) + " " + encoding_name(encoding)
                    + (state_mode == RecurrentStateMode::KeepAcrossCalls ? " keep on " : " reset on ") + std::to_string(run.starts.size()) + " nodes";
                const auto built = build_model(net.spec, encoding);
                const auto config = inference_config(encoding, state_mode);
                LocalPartition single(built, config, edgeist::PartitionConfig {});
                Cluster cluster(built, config, run.starts);
                EXPECT_CODE(cluster.coordinator.reset_state(), ErrorCode::NotInitialized); // no session yet
                cluster.start();
                EXPECT_OK(cluster.coordinator.start_session());
                for (std::size_t call = 0; call < 6; ++call) {
                    if (call == 3U) {
                        EXPECT_OK(single.runtime.reset_state());
                        EXPECT_OK(cluster.coordinator.reset_state());
                    }
                    const auto input = exact_inputs(built.input_elements, call);
                    std::vector<float> expected(built.output_elements, 0.0F);
                    std::vector<float> actual(built.output_elements, 0.0F);
                    EXPECT_OK(single.runtime.inference(ConstSpan<float>(input), Span<float>(expected)));
                    EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(input), Span<float>(actual)));
                    expect_same_bits(actual, expected, name + ", call " + std::to_string(call));
                }
                cluster.finish(name);
            }
        }
    }

#if EDGEIST_ENABLE_TRAINING
    // Training end to end: micro batches, weight synchronisation and a commit. The result is
    // that of one device, bit for bit.
    struct TrainingRun {
        const char* golden; // case of the golden model, also run by test_training_python_golden
        std::vector<std::uint32_t> starts;
    };
    const std::vector<TrainingRun> training_runs {
        { "rnn_head_lstm_cls_last_sgd", { 0, 1 } }, // node 0 holds the frozen LSTM only: it gets no gradient
        { "rnn_head_mixed_stack_prefix_adam", { 0, 2, 3 } }, // two nodes with frozen layers only
        { "rnn_bptt_lstm_cls_sgd", { 0, 1, 2 } },
        { "rnn_bptt_mixed_stack_adam", { 0, 1, 2, 3 } },
        { "rnn_tbptt_mixed_stack_prefix_k3_sgd", { 0, 1, 3 } }, // node 0 frozen, node 1 trains through its window
        { "rnn_tbptt_front_gru_k1_sgd", { 0, 1, 2 } }, // the coordinator trains through the window of a worker
        { "rnn_tbptt_skip_gru_k2_sgd", { 0, 1, 3 } },
        { "rnn_keep_lstm_cls_sgd", { 0, 1 } },
        { "rnn_keep_gru_seq_k2_adam", { 0 } },
        { "rnn_clip_lstm_cls_sgd", { 0, 1, 2 } }, // the norm is taken over the gradients of all nodes
        { "rnn_clip_mixed_front_gru_sgd", { 0, 1, 2 } },
        { "rnn_clip_head_gru_cls_sgd", { 0, 1 } },
    };
    const auto cases = golden_cases();
    for (const auto& run : training_runs) {
        const auto found = std::find_if(cases.begin(), cases.end(), [&run](const GoldenCase& c) { return c.name == run.golden; });
        EXPECT_TRUE(found != cases.end());
        if (found == cases.end()) {
            continue;
        }
        const auto& net = network(found->network);
        const std::string name = std::string(run.golden) + " on " + std::to_string(run.starts.size()) + " nodes";
        const auto config = training_config(net, found->training);
        const auto single = train(net, found->training);
        Cluster cluster(build_model(net.spec), config, run.starts);
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        TrainRun result;
        for (std::size_t start = 0; start < kTrainingSamples; start += kTrainingBatch) {
            EXPECT_OK(cluster.coordinator.begin_micro_batch());
            for (std::size_t s = start; s < start + kTrainingBatch; ++s) {
                const auto input = exact_inputs(cluster.built.input_elements, s);
                const auto target = exact_targets(cluster.built.output_elements, s, net.targets);
                float loss = 0.0F;
                EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(input), ConstSpan<float>(target), &loss));
                result.losses.push_back(loss);
            }
            EXPECT_OK(cluster.coordinator.apply_updates(kTrainingBatch));
        }
        EXPECT_OK(cluster.coordinator.reset_state()); // the probe starts from zero, as in train()
        const auto probe = exact_inputs(cluster.built.input_elements, 0);
        result.final_output.assign(cluster.built.output_elements, 0.0F);
        EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(probe), Span<float>(result.final_output)));
        // Recurrent weights are trainable parameters like any other: synchronised and committed.
        EXPECT_OK(cluster.coordinator.commit());
        EXPECT_EQ(cluster.coordinator.generation(), 1U);
        result.final_trainable = decode_trainable(cluster.devices[0]->sram, DataEncodingId::Float32);
        expect_same_bits(result.losses, single.losses, name + " losses");
        expect_same_bits(result.final_trainable, single.final_trainable, name + " final trainable");
        expect_same_bits(result.final_output, single.final_output, name + " final output");
        for (std::size_t node = 0; node < run.starts.size(); ++node) {
            expect_same_bits(decode_trainable(cluster.devices[node]->sram, DataEncodingId::Float32), single.final_trainable,
                name + ", image of node " + std::to_string(node));
            // What a freshly booted node would load from its flash.
            edgeist::CheckpointManager fresh(cluster.devices[node]->flash,
                edgeist::ConstByteSpan(cluster.devices[node]->factory.data(), cluster.devices[node]->factory.size()),
                edgeist::model_fingerprint(model_span(cluster.built)));
            EXPECT_OK(fresh.init());
            std::vector<std::byte> image(cluster.built.trainable.size());
            EXPECT_OK(fresh.load_latest(edgeist::ByteSpan(image.data(), image.size())));
            expect_same_bits(decode_trainable(image, DataEncodingId::Float32), single.final_trainable, name + ", checkpoint of node " + std::to_string(node));
        }
        cluster.finish(name);
    }

    // Nodes whose configurations differ in a new field do not start a session.
    {
        const auto& net = network("lstm_cls");
        const auto built = build_model(net.spec);
        auto config = training_config(net, { RuntimeMode::FullTraining, 0, OptimizerKind::Sgd, 4 });
        Cluster cluster(built, config, { 0, 1 });
        config.bptt_window = 2;
        auto& worker = *cluster.devices[1];
        EXPECT_OK(worker.runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, worker.storage, worker.arena, config, cluster.partitions[1]));
        EXPECT_OK(cluster.workers[0]->init(worker.transport, worker.runtime, edgeist::ByteSpan(worker.sram.data(), worker.sram.size()), cluster.node_config,
            worker.arena, &worker.checkpoints));
        std::thread thread([&cluster] { cluster.worker_results[1] = cluster.workers[0]->serve_once(2000); });
        EXPECT_CODE(cluster.coordinator.start_session(), ErrorCode::InvalidArgument);
        thread.join();
        EXPECT_CODE(cluster.worker_results[1], ErrorCode::InvalidArgument);
    }
#endif
}

} // namespace

int main()
{
    RUN_TEST(test_kernels_python_golden);
    RUN_TEST(test_kernels_equal_a_second_implementation);
    RUN_TEST(test_kernels_check_their_arguments);
    RUN_TEST(test_inference_python_golden);
    RUN_TEST(test_inference_with_trace);
    RUN_TEST(test_inference_in_partitions);
    RUN_TEST(test_lower_precision_stays_close_to_fp32);
    RUN_TEST(test_state_modes);
    RUN_TEST(test_memory_plan);
    RUN_TEST(test_training_configurations_are_checked);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_training_python_golden);
    RUN_TEST(test_training_in_partitions);
    RUN_TEST(test_backward_pass_ends_at_the_first_trained_layer);
    RUN_TEST(test_training_and_state);
    RUN_TEST(test_gradient_clipping);
    RUN_TEST(test_training_in_lower_precision);
#endif
    RUN_TEST(test_random_models_against_a_second_executor);
    RUN_TEST(test_distributed_protocol_additions);
    RUN_TEST(test_distributed_recurrent_model);
    return testsupport::finish("Edgeist recurrent");
}
