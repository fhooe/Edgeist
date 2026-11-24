#include "edgeist/runtime/layers/conv2d_layer.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "edgeist/runtime/parallel.hpp"
#include "typed_access.hpp"

// Conv2d: output channel `oc` of group `g` is, for every output position (oy, ox),
//
//   bias[oc] + sum over icg, ky, kx of  x[g * cin_g + icg][oy * stride + ky * dilation - pad][...] * w[oc][icg][ky][kx]
//
// where positions outside the input contribute nothing. The sum is formed in exactly this
// order (icg outermost, kx innermost, starting from the bias): float addition is not
// associative, and every path below must give the bits of the single generic loop that this
// file used to consist of (tests/reference_layers.hpp, tests/test_conv_groups.cpp).
//
// What the paths do differently is only where they find the operands:
//
//   - the tensors are validated once and then read through raw pointers (typed_access.hpp);
//   - the bias is read once per output channel;
//   - the valid kernel range of an output row and column is computed once instead of
//     testing every tap (Axis, taps_at);
//   - depthwise (one input channel per group) has no loop over input channels, pointwise
//     (1x1 kernel, no padding) none over the kernel and no ranges at all;
//   - pointwise forms eight neighbouring elements of a row at once (run_tile()), each with
//     its own sum in the order above: the weight of a tap is read once for all eight and the
//     inputs of a channel lie next to each other, where one element alone reads one value per
//     channel plane (in MobileNets the 1x1 convolutions are most of the work); depthwise does
//     the same for the elements of a row that see the whole width of the kernel.
//
// Every path exists once per execution type (Fp32, Fp16, Int8); a combination of tensor
// types takes the generic path with a codec that looks at the type per element.
//
// The forward pass is shared out to the cores of a board that has more than one, one output
// channel per item (parallel.hpp). The backward pass stays in one thread: the input gradient
// receives the contributions of all output channels of a group, in channel order.
//
// int8 (doc/quantisation.md): an input element stands for (q - zero_point) * scale, a weight
// for q * scale with one scale for the layer or one per output channel. The taps of an output
// element are accumulated as integers, sum of (x_q - zero_point) * w_q; a padded position is
// the real number 0 and has no tap. conv_int8_output() turns the sum into the output value.

namespace edgeist::layers {

namespace {
    using detail::AnyCodec;
    using detail::Fp16Codec;
    using detail::Fp32Codec;
    using detail::Int8Codec;
    using detail::Int8Rescale;

    [[nodiscard]] auto validate_conv_params(const Conv2DParams& p) noexcept -> Status
    {
        if (p.groups == 0U || p.channels_in % p.groups != 0U || p.channels_out % p.groups != 0U) {
            return make_status(ErrorCode::ShapeMismatch, "conv2d groups do not divide channel counts");
        }
        if (p.kernel_h == 0U || p.kernel_w == 0U || p.stride_h == 0U || p.stride_w == 0U || p.dilation_h == 0U || p.dilation_w == 0U) {
            return make_status(ErrorCode::ShapeMismatch, "conv2d kernel/stride/dilation must be non-zero");
        }
        return Status::success();
    }

    // --- Geometry -----------------------------------------------------------------------------

    // One spatial direction. Output index o reads the input positions
    // o * stride + k * dilation - pad for the kernel indices k = 0 .. kernel - 1; those that
    // are not in [0, input) are skipped. All of this is computed in 64 bits, so it is exact
    // for every parameter value. (The loop this replaces computed the positions in `int`,
    // which is the same as long as they stay below 2^31.)
    struct Axis {
        std::uint32_t input { 0 };
        std::uint32_t output { 0 };
        std::uint32_t kernel { 1 };
        std::uint32_t stride { 1 };
        std::uint32_t dilation { 1 };
        std::uint32_t pad { 0 };
        // Outputs in [interior_begin, interior_end) see the whole kernel inside the input.
        std::uint32_t interior_begin { 0 };
        std::uint32_t interior_end { 0 };
    };

    // The kernel indices [first, first + count) of one output index that lie inside the
    // input, and the input position of the first of them (meaningless when count is 0).
    struct Taps {
        std::uint32_t first { 0 };
        std::uint32_t count { 0 };
        std::size_t position { 0 };
    };

    [[nodiscard]] auto make_axis(std::uint32_t input, std::uint32_t output, std::uint32_t kernel, std::uint32_t stride, std::uint32_t dilation,
        std::uint32_t pad) noexcept -> Axis
    {
        Axis axis { input, output, kernel, stride, dilation, pad, 0U, 0U };
        // o is interior when o * stride >= pad and o * stride + (kernel - 1) * dilation < pad + input.
        const std::uint64_t reach = static_cast<std::uint64_t>(kernel - 1U) * dilation;
        const std::uint64_t limit = static_cast<std::uint64_t>(pad) + input;
        const std::uint64_t begin = (static_cast<std::uint64_t>(pad) + stride - 1U) / stride;
        const std::uint64_t end = limit > reach ? (limit - reach - 1U) / stride + 1U : 0U;
        axis.interior_end = static_cast<std::uint32_t>(std::min<std::uint64_t>(end, output));
        axis.interior_begin = static_cast<std::uint32_t>(std::min<std::uint64_t>(begin, axis.interior_end));
        return axis;
    }

    // Outputs at the border: walk along the kernel, a handful of steps.
    [[nodiscard]] auto border_taps(const Axis& axis, std::uint32_t o) noexcept -> Taps
    {
        const std::uint64_t limit = static_cast<std::uint64_t>(axis.pad) + axis.input;
        std::uint64_t position = static_cast<std::uint64_t>(o) * axis.stride; // of kernel index k, before the padding is subtracted
        Taps taps;
        if (position >= limit) {
            return taps;
        }
        std::uint32_t k = 0;
        while (k < axis.kernel && position < axis.pad) {
            position += axis.dilation;
            ++k;
        }
        if (k == axis.kernel || position >= limit) {
            return taps;
        }
        taps.first = k;
        taps.position = static_cast<std::size_t>(position - axis.pad);
        while (k < axis.kernel && position < limit) {
            position += axis.dilation;
            ++k;
        }
        taps.count = k - taps.first;
        return taps;
    }

    [[nodiscard]] EDGEIST_LAYER_INLINE auto taps_at(const Axis& axis, std::uint32_t o) noexcept -> Taps
    {
        if (o >= axis.interior_begin && o < axis.interior_end) {
            return Taps { 0U, axis.kernel, static_cast<std::size_t>(static_cast<std::uint64_t>(o) * axis.stride - axis.pad) };
        }
        return border_taps(axis, o);
    }

    struct Geometry {
        Axis y {};
        Axis x {};
        std::uint32_t groups { 1 };
        std::uint32_t in_per_group { 1 };
        std::uint32_t out_per_group { 1 };
        std::size_t in_plane { 0 }; // elements of one input channel
        std::size_t out_plane { 0 }; // elements of one output channel
        std::size_t kernel_plane { 0 }; // elements of one kernel slice (one output channel, one input channel)
    };

    // `p` has passed validate_conv_params().
    [[nodiscard]] auto make_geometry(const Conv2DParams& p) noexcept -> Geometry
    {
        Geometry g;
        g.y = make_axis(p.input_h, p.output_h, p.kernel_h, p.stride_h, p.dilation_h, p.pad_h);
        g.x = make_axis(p.input_w, p.output_w, p.kernel_w, p.stride_w, p.dilation_w, p.pad_w);
        g.groups = p.groups;
        g.in_per_group = p.channels_in / p.groups;
        g.out_per_group = p.channels_out / p.groups;
        g.in_plane = static_cast<std::size_t>(p.input_h) * p.input_w;
        g.out_plane = static_cast<std::size_t>(p.output_h) * p.output_w;
        g.kernel_plane = static_cast<std::size_t>(p.kernel_h) * p.kernel_w;
        return g;
    }

    // True when output index o of a 1x1 kernel without padding reads an input position for
    // every o: (output - 1) * stride < input.
    [[nodiscard]] auto every_position_inside(std::uint32_t input, std::uint32_t output, std::uint32_t stride) noexcept -> bool
    {
        return output == 0U || static_cast<std::uint64_t>(output - 1U) * stride < input;
    }

    // `p` has passed validate_conv_params(). Without input channels there is nothing to
    // read, and the generic loop is the one that never forms an address in the input.
    [[nodiscard]] auto select_path(const Conv2DParams& p) noexcept -> Conv2DPath
    {
        if (p.channels_in == 0U) {
            return Conv2DPath::Generic;
        }
        if (p.kernel_h == 1U && p.kernel_w == 1U && p.pad_h == 0U && p.pad_w == 0U && every_position_inside(p.input_h, p.output_h, p.stride_h)
            && every_position_inside(p.input_w, p.output_w, p.stride_w)) {
            return Conv2DPath::Pointwise;
        }
        if (p.channels_in == p.groups) {
            return Conv2DPath::Depthwise;
        }
        return Conv2DPath::Generic;
    }

    // --- Forward: what one execution type does with a run of taps ---------------------------------
    //
    // A forward kernel has
    //
    //   start(bias)                          the accumulator of an output element
    //   taps(acc, x, x_step, w, count)       acc += x[i * x_step] * w[i] for i = 0 .. count - 1, in this order
    //   run(acc, x, x_step, w, count)        the same sum, written for long runs
    //   finish(out, oc, bias, acc)           stores the output element
    //
    // `x`, `w` and `out` are byte pointers to elements; x_step counts input elements. taps()
    // is for a row of a kernel (a few elements, three in the usual case), run() for the input
    // channels of a pointwise convolution (four elements per loop pass; the firmware is
    // built for size, where the compiler does not unroll a loop itself).

    // Float accumulation, for fp32 and fp16 tensors and for mixed types: the accumulator
    // starts at the bias, and the fused activation is applied to the float sum before the store.
    template <typename X, typename W, typename Out>
    struct FloatForward {
        using Accumulator = float;

        X x;
        W w;
        Out out;
        ActivationKind activation { ActivationKind::None };
        WeightScales scales {}; // one per output channel, or empty

        [[nodiscard]] auto x_bytes() const noexcept -> std::size_t { return x.bytes(); }
        [[nodiscard]] auto w_bytes() const noexcept -> std::size_t { return w.bytes(); }
        [[nodiscard]] auto out_bytes() const noexcept -> std::size_t { return out.bytes(); }

        // The kernel for the output elements of one channel: its weights have their own scale.
        [[nodiscard]] EDGEIST_LAYER_INLINE auto for_channel(std::uint32_t out_channel) const noexcept -> FloatForward
        {
            FloatForward kernel = *this;
            if (!scales.empty()) {
                kernel.w = w.with_scale(scales.at(out_channel));
            }
            return kernel;
        }

        [[nodiscard]] EDGEIST_LAYER_INLINE static auto start(float bias) noexcept -> float { return bias; }

        [[nodiscard]] EDGEIST_LAYER_INLINE auto taps(float acc, const std::byte* xp, std::size_t x_step, const std::byte* wp, std::size_t count) const noexcept
            -> float
        {
            const std::size_t xs = x_step * x.bytes();
            const std::size_t ws = w.bytes();
            if (count == 3U) { // a row of a 3x3 kernel: no loop
                acc += x.load(xp) * w.load(wp);
                acc += x.load(xp + xs) * w.load(wp + ws);
                acc += x.load(xp + 2U * xs) * w.load(wp + 2U * ws);
                return acc;
            }
            for (std::size_t i = 0; i < count; ++i) {
                acc += x.load(xp + i * xs) * w.load(wp + i * ws);
            }
            return acc;
        }

        [[nodiscard]] EDGEIST_LAYER_INLINE auto run(float acc, const std::byte* xp, std::size_t x_step, const std::byte* wp, std::size_t count) const noexcept
            -> float
        {
            const std::size_t xs = x_step * x.bytes();
            const std::size_t ws = w.bytes();
            std::size_t i = 0;
            for (; i + 4U <= count; i += 4U) { // one addition after the other, as in taps()
                acc += x.load(xp + i * xs) * w.load(wp + i * ws);
                acc += x.load(xp + (i + 1U) * xs) * w.load(wp + (i + 1U) * ws);
                acc += x.load(xp + (i + 2U) * xs) * w.load(wp + (i + 2U) * ws);
                acc += x.load(xp + (i + 3U) * xs) * w.load(wp + (i + 3U) * ws);
            }
            for (; i < count; ++i) {
                acc += x.load(xp + i * xs) * w.load(wp + i * ws);
            }
            return acc;
        }

        // run() for kTile output elements at once: element t reads the inputs at
        // xp + t * pixel_step (in elements), every element sums its taps in the order of run(),
        // one addition after the other. The tile reads each weight once and the inputs of one
        // channel next to each other, and its sums do not wait for each other.
        template <std::size_t kTile>
        EDGEIST_LAYER_INLINE auto run_tile(float* acc, const std::byte* xp, std::size_t x_step, std::size_t pixel_step, const std::byte* wp,
            std::size_t count) const noexcept -> void
        {
            const std::size_t xs = x_step * x.bytes();
            const std::size_t ps = pixel_step * x.bytes();
            const std::size_t ws = w.bytes();
            // The sums in locals: they live in registers, where the byte copies of the codecs would
            // otherwise make the compiler store and reload acc[] around every load (a byte copy may
            // alias anything).
            float sum[kTile];
            for (std::size_t t = 0; t < kTile; ++t) {
                sum[t] = acc[t];
            }
            for (std::size_t i = 0; i < count; ++i) {
                const float weight = w.load(wp + i * ws);
                const std::byte* row = xp + i * xs;
                for (std::size_t t = 0; t < kTile; ++t) {
                    sum[t] += x.load(row + t * ps) * weight;
                }
            }
            for (std::size_t t = 0; t < kTile; ++t) {
                acc[t] = sum[t];
            }
        }

        // run_tile() of this kernel's output channel and of the next one (`second`, the kernel of
        // that channel), which read the same inputs: each input is loaded once for both. Every sum
        // keeps its order, so the bits are those of two run_tile() calls.
        template <std::size_t kTile>
        EDGEIST_LAYER_INLINE auto run_tile_pair(const FloatForward& second, float* acc0, float* acc1, const std::byte* xp, std::size_t x_step,
            std::size_t pixel_step, const std::byte* wp0, const std::byte* wp1, std::size_t count) const noexcept -> void
        {
            const std::size_t xs = x_step * x.bytes();
            const std::size_t ps = pixel_step * x.bytes();
            const std::size_t ws = w.bytes();
            float sum0[kTile];
            float sum1[kTile];
            for (std::size_t t = 0; t < kTile; ++t) {
                sum0[t] = acc0[t];
                sum1[t] = acc1[t];
            }
            for (std::size_t i = 0; i < count; ++i) {
                const float weight0 = w.load(wp0 + i * ws);
                const float weight1 = second.w.load(wp1 + i * ws);
                const std::byte* row = xp + i * xs;
                for (std::size_t t = 0; t < kTile; ++t) {
                    const float value = x.load(row + t * ps);
                    sum0[t] += value * weight0;
                    sum1[t] += value * weight1;
                }
            }
            for (std::size_t t = 0; t < kTile; ++t) {
                acc0[t] = sum0[t];
                acc1[t] = sum1[t];
            }
        }

        EDGEIST_LAYER_INLINE auto finish(std::byte* at, std::uint32_t /*out_channel*/, float /*bias*/, float acc) const noexcept -> void
        {
            out.store(at, activation != ActivationKind::None ? activations::value(activation, acc) : acc);
        }
    };

    // The only place where the integer accumulator of an int8 convolution becomes an output
    // value: acc_q is the sum of (x_q - input zero point) * w_q over the taps of one output
    // element of channel `out_channel`, bias_value the bias of that channel as a real number.
    // The float value is acc_q * input scale * weight scale of the channel + bias; the fused
    // activation is applied to it, and quantize_int8() rounds it to the output scale and adds
    // the output zero point.
    template <typename Accumulator>
    [[nodiscard]] EDGEIST_LAYER_INLINE auto conv_int8_output(const Int8Rescale& rescale, std::uint32_t out_channel, float bias_value,
        Accumulator acc_q) noexcept -> std::int8_t
    {
        float acc = bias_value;
        acc += static_cast<float>(acc_q) * rescale.input_scale * rescale.weight_scale_of(out_channel);
        if (rescale.activation != ActivationKind::None) {
            acc = activations::value(rescale.activation, acc);
        }
        return quantize_int8(acc, rescale.output_scale, rescale.output_zero_point);
    }

    // Integer accumulation for int8 input, weights and output. `Sum` is the type of the
    // accumulator: int32, or int64 for a layer whose taps could overflow 32 bits
    // (int8_sum_fits_int32).
    template <typename Sum>
    struct Int8Forward {
        using Accumulator = Sum;

        Int8Rescale rescale;

        [[nodiscard]] static constexpr auto x_bytes() noexcept -> std::size_t { return 1U; }
        [[nodiscard]] static constexpr auto w_bytes() noexcept -> std::size_t { return 1U; }
        [[nodiscard]] static constexpr auto out_bytes() noexcept -> std::size_t { return 1U; }

        // The weight scale of a channel is looked up in conv_int8_output().
        [[nodiscard]] EDGEIST_LAYER_INLINE auto for_channel(std::uint32_t /*out_channel*/) const noexcept -> const Int8Forward& { return *this; }

        [[nodiscard]] EDGEIST_LAYER_INLINE static auto start(float /*bias*/) noexcept -> Sum { return 0; }

        // One tap: (x_q - input zero point) * w_q. taps() and run() are the only places where
        // int8 inputs and weights are multiplied.
        [[nodiscard]] EDGEIST_LAYER_INLINE auto tap(std::int8_t x, std::int8_t w) const noexcept -> std::int32_t
        {
            return (static_cast<std::int32_t>(x) - rescale.input_zero_point) * static_cast<std::int32_t>(w);
        }

        [[nodiscard]] EDGEIST_LAYER_INLINE auto taps(Sum acc, const std::byte* xp, std::size_t x_step, const std::byte* wp, std::size_t count) const noexcept
            -> Sum
        {
            const auto* x8 = reinterpret_cast<const std::int8_t*>(xp);
            const auto* w8 = reinterpret_cast<const std::int8_t*>(wp);
            if (count == 3U) {
                acc += tap(x8[0], w8[0]);
                acc += tap(x8[x_step], w8[1]);
                acc += tap(x8[2U * x_step], w8[2]);
                return acc;
            }
            for (std::size_t i = 0; i < count; ++i) {
                acc += tap(x8[i * x_step], w8[i]);
            }
            return acc;
        }

        [[nodiscard]] EDGEIST_LAYER_INLINE auto run(Sum acc, const std::byte* xp, std::size_t x_step, const std::byte* wp, std::size_t count) const noexcept
            -> Sum
        {
            const auto* x8 = reinterpret_cast<const std::int8_t*>(xp);
            const auto* w8 = reinterpret_cast<const std::int8_t*>(wp);
            std::size_t i = 0;
            for (; i + 4U <= count; i += 4U) {
                acc += tap(x8[i * x_step], w8[i]);
                acc += tap(x8[(i + 1U) * x_step], w8[i + 1U]);
                acc += tap(x8[(i + 2U) * x_step], w8[i + 2U]);
                acc += tap(x8[(i + 3U) * x_step], w8[i + 3U]);
            }
            for (; i < count; ++i) {
                acc += tap(x8[i * x_step], w8[i]);
            }
            return acc;
        }

        // run() for kTile output elements at once (see FloatForward::run_tile; integer sums do
        // not depend on their order anyway).
        template <std::size_t kTile>
        EDGEIST_LAYER_INLINE auto run_tile(Sum* acc, const std::byte* xp, std::size_t x_step, std::size_t pixel_step, const std::byte* wp,
            std::size_t count) const noexcept -> void
        {
            const auto* x8 = reinterpret_cast<const std::int8_t*>(xp);
            const auto* w8 = reinterpret_cast<const std::int8_t*>(wp);
            Sum sum[kTile]; // in registers (see FloatForward::run_tile)
            for (std::size_t t = 0; t < kTile; ++t) {
                sum[t] = acc[t];
            }
            for (std::size_t i = 0; i < count; ++i) {
                const std::int8_t weight = w8[i];
                const std::int8_t* row = x8 + i * x_step;
                for (std::size_t t = 0; t < kTile; ++t) {
                    sum[t] += tap(row[t * pixel_step], weight);
                }
            }
            for (std::size_t t = 0; t < kTile; ++t) {
                acc[t] = sum[t];
            }
        }

        // run_tile() of two output channels that read the same inputs (see FloatForward); the
        // weight scale of each channel is applied in finish(), so `second` is this kernel.
        template <std::size_t kTile>
        EDGEIST_LAYER_INLINE auto run_tile_pair(const Int8Forward& /*second*/, Sum* acc0, Sum* acc1, const std::byte* xp, std::size_t x_step,
            std::size_t pixel_step, const std::byte* wp0, const std::byte* wp1, std::size_t count) const noexcept -> void
        {
            const auto* x8 = reinterpret_cast<const std::int8_t*>(xp);
            const auto* w0 = reinterpret_cast<const std::int8_t*>(wp0);
            const auto* w1 = reinterpret_cast<const std::int8_t*>(wp1);
            Sum sum0[kTile];
            Sum sum1[kTile];
            for (std::size_t t = 0; t < kTile; ++t) {
                sum0[t] = acc0[t];
                sum1[t] = acc1[t];
            }
            for (std::size_t i = 0; i < count; ++i) {
                const std::int8_t* row = x8 + i * x_step;
                for (std::size_t t = 0; t < kTile; ++t) {
                    sum0[t] += tap(row[t * pixel_step], w0[i]);
                    sum1[t] += tap(row[t * pixel_step], w1[i]);
                }
            }
            for (std::size_t t = 0; t < kTile; ++t) {
                acc0[t] = sum0[t];
                acc1[t] = sum1[t];
            }
        }

        EDGEIST_LAYER_INLINE auto finish(std::byte* at, std::uint32_t out_channel, float bias, Sum acc) const noexcept -> void
        {
            *reinterpret_cast<std::int8_t*>(at) = conv_int8_output(rescale, out_channel, bias, acc);
        }
    };

    // True when the int32 accumulator of an int8 convolution cannot overflow, whatever the
    // tensors hold. A tap is (x_q - zero_point) * w_q with x_q and w_q in [-128, 127], so its
    // magnitude is at most max(128 + zero_point, 127 - zero_point) * 128: 16384 with the zero
    // point 0 and 32640 with a zero point at the end of the range. An output element has
    // (channels_in / groups) * kernel_h * kernel_w taps: up to 131071 fit with the zero point 0
    // and up to 65793 with any zero point. A layer beyond that accumulates in int64.
    [[nodiscard]] auto int8_sum_fits_int32(const Conv2DParams& p, std::int32_t input_zero_point) noexcept -> bool
    {
        const std::uint64_t taps = static_cast<std::uint64_t>(p.channels_in / p.groups) * p.kernel_h * p.kernel_w;
        const std::int64_t reach = std::max<std::int64_t>(128 + static_cast<std::int64_t>(input_zero_point), 127 - static_cast<std::int64_t>(input_zero_point));
        const std::uint64_t worst_tap = static_cast<std::uint64_t>(reach) * 128U;
        return taps <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) / worst_tap;
    }

    // --- Forward: the three loop nests ---------------------------------------------------------------
    //
    // All of them walk the output channels [oc_first, oc_last) in storage order (channel, row,
    // column) and read the bias of a channel once (detail::load_element: the bias may have any
    // type). run_forward() hands the channels to the cores of the board (parallel.hpp): a channel
    // is formed by one thread, its sums in the order above, so the result is the same bits.

    template <typename LayerKernel>
    auto forward_generic(const LayerKernel& layer_kernel, const Geometry& g, const std::byte* x, const std::byte* w, ConstTypedTensorView bias,
        std::byte* output, std::uint32_t oc_first, std::uint32_t oc_last) noexcept -> void
    {
        const std::size_t xb = layer_kernel.x_bytes();
        const std::size_t wb = layer_kernel.w_bytes();
        const std::size_t x_row_step = static_cast<std::size_t>(g.y.dilation) * g.x.input * xb;
        const std::size_t w_row_step = static_cast<std::size_t>(g.x.kernel) * wb;
        std::byte* out = output + static_cast<std::size_t>(oc_first) * g.out_plane * layer_kernel.out_bytes();
        for (std::uint32_t oc = oc_first; oc < oc_last; ++oc) {
            const std::byte* x_group = x + static_cast<std::size_t>(oc / g.out_per_group) * g.in_per_group * g.in_plane * xb;
            const auto& kernel = layer_kernel.for_channel(oc);
            const float bias_value = detail::load_element(bias, oc);
            const std::byte* w_oc = w + static_cast<std::size_t>(oc) * g.in_per_group * g.kernel_plane * wb;
            for (std::uint32_t oy = 0; oy < g.y.output; ++oy) {
                const Taps ty = taps_at(g.y, oy);
                for (std::uint32_t ox = 0; ox < g.x.output; ++ox) {
                    const Taps tx = taps_at(g.x, ox);
                    auto acc = kernel.start(bias_value);
                    if (ty.count != 0U && tx.count != 0U) {
                        for (std::uint32_t icg = 0; icg < g.in_per_group; ++icg) {
                            const std::byte* x_at = x_group + ((static_cast<std::size_t>(icg) * g.y.input + ty.position) * g.x.input + tx.position) * xb;
                            const std::byte* w_at = w_oc + ((static_cast<std::size_t>(icg) * g.y.kernel + ty.first) * g.x.kernel + tx.first) * wb;
                            for (std::uint32_t row = 0; row < ty.count; ++row) {
                                acc = kernel.taps(acc, x_at + row * x_row_step, g.x.dilation, w_at + row * w_row_step, tx.count);
                            }
                        }
                    }
                    kernel.finish(out, oc, bias_value, acc);
                    out += kernel.out_bytes();
                }
            }
        }
    }

    // One input channel per group: channel `c` feeds the out_per_group output channels
    // c * out_per_group .. (the channel multiplier), each with its own kernel slice.
    // Interior elements of a row that the depthwise path forms at once (see kPointwiseTile).
    constexpr std::uint32_t kDepthwiseTile = 8U;

    template <typename LayerKernel>
    auto forward_depthwise(const LayerKernel& layer_kernel, const Geometry& g, const std::byte* x, const std::byte* w, ConstTypedTensorView bias,
        std::byte* output, std::uint32_t oc_first, std::uint32_t oc_last) noexcept -> void
    {
        const std::size_t xb = layer_kernel.x_bytes();
        const std::size_t wb = layer_kernel.w_bytes();
        const std::size_t x_row_step = static_cast<std::size_t>(g.y.dilation) * g.x.input * xb;
        const std::size_t w_row_step = static_cast<std::size_t>(g.x.kernel) * wb;
        std::byte* out = output + static_cast<std::size_t>(oc_first) * g.out_plane * layer_kernel.out_bytes();
        for (std::uint32_t oc = oc_first; oc < oc_last; ++oc) {
            const std::byte* x_plane = x + static_cast<std::size_t>(oc / g.out_per_group) * g.in_plane * xb;
            const auto& kernel = layer_kernel.for_channel(oc);
            const float bias_value = detail::load_element(bias, oc);
            const std::byte* w_oc = w + static_cast<std::size_t>(oc) * g.kernel_plane * wb;
            for (std::uint32_t oy = 0; oy < g.y.output; ++oy) {
                const Taps ty = taps_at(g.y, oy);
                const auto one = [&](std::uint32_t ox) noexcept {
                    const Taps tx = taps_at(g.x, ox);
                    auto acc = kernel.start(bias_value);
                    if (ty.count != 0U && tx.count != 0U) {
                        const std::byte* x_at = x_plane + (ty.position * g.x.input + tx.position) * xb;
                        const std::byte* w_at = w_oc + (static_cast<std::size_t>(ty.first) * g.x.kernel + tx.first) * wb;
                        for (std::uint32_t row = 0; row < ty.count; ++row) {
                            acc = kernel.taps(acc, x_at + row * x_row_step, g.x.dilation, w_at + row * w_row_step, tx.count);
                        }
                    }
                    kernel.finish(out, oc, bias_value, acc);
                    out += kernel.out_bytes();
                };
                // The border columns one by one; the interior ones, which see the whole width of the
                // kernel, kDepthwiseTile at once: each element sums its taps row by row in the order
                // of taps() (run_tile() along a kernel row), so the bits are those of one().
                std::uint32_t ox = 0;
                for (; ox < g.x.interior_begin; ++ox) {
                    one(ox);
                }
                if (ty.count != 0U) {
                    const std::byte* w_at = w_oc + static_cast<std::size_t>(ty.first) * g.x.kernel * wb;
                    for (; ox + kDepthwiseTile <= g.x.interior_end; ox += kDepthwiseTile) {
                        const Taps tx = taps_at(g.x, ox);
                        const std::byte* x_at = x_plane + (ty.position * g.x.input + tx.position) * xb;
                        typename LayerKernel::Accumulator acc[kDepthwiseTile];
                        for (auto& a : acc) {
                            a = kernel.start(bias_value);
                        }
                        for (std::uint32_t row = 0; row < ty.count; ++row) {
                            kernel.template run_tile<kDepthwiseTile>(acc, x_at + row * x_row_step, g.x.dilation, g.x.stride, w_at + row * w_row_step, g.x.kernel);
                        }
                        for (const auto a : acc) {
                            kernel.finish(out, oc, bias_value, a);
                            out += kernel.out_bytes();
                        }
                    }
                }
                for (; ox < g.x.output; ++ox) {
                    one(ox);
                }
            }
        }
    }

    // Output elements of a row that the pointwise path forms at once: eight independent sums
    // hide the latency of the floating-point adder of a simple core (the ARM1176 of the
    // Raspberry Pi Zero: 8 cycles) and read one cache line of each input channel.
    constexpr std::uint32_t kPointwiseTile = 8U;

    // 1x1 kernel, no padding, every output position inside the input (select_path): one run
    // of taps over the input channels of the group, which lie one channel plane apart, for
    // kPointwiseTile elements of a row and two output channels at once (run_tile_pair()).
    template <typename LayerKernel>
    auto forward_pointwise(const LayerKernel& layer_kernel, const Geometry& g, const std::byte* x, const std::byte* w, ConstTypedTensorView bias,
        std::byte* output, std::uint32_t oc_first, std::uint32_t oc_last) noexcept -> void
    {
        const std::size_t xb = layer_kernel.x_bytes();
        const std::size_t wb = layer_kernel.w_bytes();
        const std::size_t ob = layer_kernel.out_bytes();
        const std::size_t x_row_step = static_cast<std::size_t>(g.y.stride) * g.x.input * xb;
        const std::size_t x_column_step = static_cast<std::size_t>(g.x.stride) * xb;
        const std::size_t w_channel = static_cast<std::size_t>(g.in_per_group) * wb;
        std::uint32_t oc = oc_first;
        while (oc < oc_last) {
            const std::byte* x_group = x + static_cast<std::size_t>(oc / g.out_per_group) * g.in_per_group * g.in_plane * xb;
            // Two channels of the same group at once where there are two (run_tile_pair()): they read
            // the same inputs, which then come from memory once for both.
            const bool pair = oc + 1U < oc_last && (oc + 1U) / g.out_per_group == oc / g.out_per_group;
            const auto& k0 = layer_kernel.for_channel(oc);
            const auto& k1 = layer_kernel.for_channel(pair ? oc + 1U : oc);
            const float bias0 = detail::load_element(bias, oc);
            const float bias1 = pair ? detail::load_element(bias, oc + 1U) : 0.0F;
            const std::byte* w0 = w + static_cast<std::size_t>(oc) * w_channel;
            const std::byte* w1 = w0 + w_channel;
            std::byte* out0 = output + static_cast<std::size_t>(oc) * g.out_plane * ob;
            std::byte* out1 = out0 + g.out_plane * ob;
            for (std::uint32_t oy = 0; oy < g.y.output; ++oy) {
                const std::byte* x_row = x_group + oy * x_row_step;
                std::uint32_t ox = 0;
                // Tiles of kPointwiseTile elements of the row, then the rest one by one: the
                // same sums, in the same order (run_tile()).
                for (; ox + kPointwiseTile <= g.x.output; ox += kPointwiseTile) {
                    typename LayerKernel::Accumulator acc0[kPointwiseTile];
                    typename LayerKernel::Accumulator acc1[kPointwiseTile];
                    for (std::uint32_t t = 0; t < kPointwiseTile; ++t) {
                        acc0[t] = k0.start(bias0);
                        acc1[t] = k1.start(bias1);
                    }
                    if (pair) {
                        k0.template run_tile_pair<kPointwiseTile>(k1, acc0, acc1, x_row + ox * x_column_step, g.in_plane, g.x.stride, w0, w1, g.in_per_group);
                    } else {
                        k0.template run_tile<kPointwiseTile>(acc0, x_row + ox * x_column_step, g.in_plane, g.x.stride, w0, g.in_per_group);
                    }
                    for (std::uint32_t t = 0; t < kPointwiseTile; ++t) {
                        k0.finish(out0, oc, bias0, acc0[t]);
                        out0 += ob;
                        if (pair) {
                            k1.finish(out1, oc + 1U, bias1, acc1[t]);
                            out1 += ob;
                        }
                    }
                }
                for (; ox < g.x.output; ++ox) {
                    k0.finish(out0, oc, bias0, k0.run(k0.start(bias0), x_row + ox * x_column_step, g.in_plane, w0, g.in_per_group));
                    out0 += ob;
                    if (pair) {
                        k1.finish(out1, oc + 1U, bias1, k1.run(k1.start(bias1), x_row + ox * x_column_step, g.in_plane, w1, g.in_per_group));
                        out1 += ob;
                    }
                }
            }
            oc += pair ? 2U : 1U;
        }
    }

    // The work of one output channel for parallel_for(): its elements times the taps of one
    // (an upper bound at the border), saturated.
    [[nodiscard]] auto channel_work(const Geometry& g) noexcept -> std::size_t
    {
        const std::uint64_t work = static_cast<std::uint64_t>(g.out_plane) * g.in_per_group * g.kernel_plane;
        return work > std::numeric_limits<std::size_t>::max() ? std::numeric_limits<std::size_t>::max() : static_cast<std::size_t>(work);
    }

    template <typename Kernel>
    auto run_forward(const Kernel& kernel, Conv2DPath path, const Geometry& g, ConstTypedTensorView input, ConstTypedTensorView weights,
        ConstTypedTensorView bias, MutableTypedTensorView output) noexcept -> void
    {
        const std::byte* x = input.bytes.data();
        const std::byte* w = weights.bytes.data();
        std::byte* out = output.bytes.data();
        parallel_for(static_cast<std::size_t>(g.groups) * g.out_per_group, channel_work(g), [&](std::size_t first, std::size_t last) noexcept {
            const auto oc_first = static_cast<std::uint32_t>(first);
            const auto oc_last = static_cast<std::uint32_t>(last);
            switch (path) {
            case Conv2DPath::Depthwise:
                forward_depthwise(kernel, g, x, w, bias, out, oc_first, oc_last);
                return;
            case Conv2DPath::Pointwise:
                forward_pointwise(kernel, g, x, w, bias, out, oc_first, oc_last);
                return;
            case Conv2DPath::Generic:
                break;
            }
            forward_generic(kernel, g, x, w, bias, out, oc_first, oc_last);
        });
    }

    template <typename Codec>
    [[nodiscard]] auto float_forward(ConstTypedTensorView input, ConstTypedTensorView weights, MutableTypedTensorView output,
        ActivationKind activation, WeightScales scales) noexcept -> FloatForward<Codec, Codec, Codec>
    {
        return { detail::codec_of<Codec>(input), detail::codec_of<Codec>(weights), detail::codec_of<Codec>(output), activation, scales };
    }

    // --- Backward -----------------------------------------------------------------------------------
    //
    // For every output element with gradient `go`, in storage order, and for every tap of it in
    // the order of the forward sum: grad_weights[tap] += go * x[tap] (when parameter gradients
    // are computed) and grad_input[position of the tap] += go * w[tap]. An element of
    // grad_input or grad_weights therefore receives its contributions in the same order on
    // every path. The inputs and weights are read as float values: an int8 input as
    // (q - zero_point) * scale, an int8 weight as q * scale of its output channel.
    //
    // The gradients of the weights and of the bias are computed independently of each other
    // (ParameterGradients): a block that is not trained gets none, and its span is not touched.

    template <typename X, typename W>
    struct BackwardKernel {
        X x;
        W w;
        bool weight_gradients { true };
        bool bias_gradients { true };
        WeightScales scales {}; // one per output channel, or empty

        [[nodiscard]] auto x_bytes() const noexcept -> std::size_t { return x.bytes(); }
        [[nodiscard]] auto w_bytes() const noexcept -> std::size_t { return w.bytes(); }

        // The kernel for the output elements of one channel: its weights have their own scale.
        [[nodiscard]] EDGEIST_LAYER_INLINE auto for_channel(std::uint32_t out_channel) const noexcept -> BackwardKernel
        {
            BackwardKernel kernel = *this;
            if (!scales.empty()) {
                kernel.w = w.with_scale(scales.at(out_channel));
            }
            return kernel;
        }

        // For i = 0 .. count - 1: gw[i] += go * x[i * x_step] and gi[i * x_step] += go * w[i].
        // gw is not used without weight gradients.
        EDGEIST_LAYER_INLINE auto taps(float go, const std::byte* xp, std::size_t x_step, const std::byte* wp, float* gi, float* gw,
            std::size_t count) const noexcept -> void
        {
            const std::size_t xs = x_step * x.bytes();
            const std::size_t ws = w.bytes();
            if (weight_gradients) {
                for (std::size_t i = 0; i < count; ++i) {
                    const float wv = w.load(wp + i * ws);
                    const float xv = x.load(xp + i * xs);
                    gw[i] += go * xv;
                    gi[i * x_step] += go * wv;
                }
                return;
            }
            for (std::size_t i = 0; i < count; ++i) {
                gi[i * x_step] += go * w.load(wp + i * ws);
            }
        }
    };

    struct BackwardSpans {
        const float* grad_output { nullptr };
        float* grad_input { nullptr };
        float* grad_weights { nullptr }; // only with weight gradients
        float* grad_bias { nullptr }; // only with bias gradients
    };

    template <typename LayerKernel>
    auto backward_generic(const LayerKernel& layer_kernel, const Geometry& g, const std::byte* x, const std::byte* w, const BackwardSpans& s) noexcept
        -> void
    {
        const std::size_t xb = layer_kernel.x_bytes();
        const std::size_t wb = layer_kernel.w_bytes();
        const std::size_t x_row_step = static_cast<std::size_t>(g.y.dilation) * g.x.input;
        const float* grad_output = s.grad_output;
        for (std::uint32_t group = 0; group < g.groups; ++group) {
            const std::size_t x_group = static_cast<std::size_t>(group) * g.in_per_group * g.in_plane;
            for (std::uint32_t ocg = 0; ocg < g.out_per_group; ++ocg) {
                const std::uint32_t oc = group * g.out_per_group + ocg;
                const auto kernel = layer_kernel.for_channel(oc);
                const std::size_t w_oc = static_cast<std::size_t>(oc) * g.in_per_group * g.kernel_plane;
                for (std::uint32_t oy = 0; oy < g.y.output; ++oy) {
                    const Taps ty = taps_at(g.y, oy);
                    for (std::uint32_t ox = 0; ox < g.x.output; ++ox) {
                        const Taps tx = taps_at(g.x, ox);
                        const float go = *grad_output++;
                        if (kernel.bias_gradients) {
                            s.grad_bias[oc] += go;
                        }
                        if (ty.count == 0U || tx.count == 0U) {
                            continue;
                        }
                        for (std::uint32_t icg = 0; icg < g.in_per_group; ++icg) {
                            const std::size_t x_at = x_group + (static_cast<std::size_t>(icg) * g.y.input + ty.position) * g.x.input + tx.position;
                            const std::size_t w_at = w_oc + (static_cast<std::size_t>(icg) * g.y.kernel + ty.first) * g.x.kernel + tx.first;
                            for (std::uint32_t row = 0; row < ty.count; ++row) {
                                const std::size_t xi = x_at + row * x_row_step;
                                const std::size_t wi = w_at + static_cast<std::size_t>(row) * g.x.kernel;
                                kernel.taps(go, x + xi * xb, g.x.dilation, w + wi * wb, s.grad_input + xi,
                                    kernel.weight_gradients ? s.grad_weights + wi : nullptr, tx.count);
                            }
                        }
                    }
                }
            }
        }
    }

    template <typename LayerKernel>
    auto backward_depthwise(const LayerKernel& layer_kernel, const Geometry& g, const std::byte* x, const std::byte* w, const BackwardSpans& s) noexcept
        -> void
    {
        const std::size_t xb = layer_kernel.x_bytes();
        const std::size_t wb = layer_kernel.w_bytes();
        const std::size_t x_row_step = static_cast<std::size_t>(g.y.dilation) * g.x.input;
        const float* grad_output = s.grad_output;
        for (std::uint32_t c = 0; c < g.groups; ++c) {
            const std::size_t x_plane = static_cast<std::size_t>(c) * g.in_plane;
            for (std::uint32_t m = 0; m < g.out_per_group; ++m) {
                const std::uint32_t oc = c * g.out_per_group + m;
                const auto kernel = layer_kernel.for_channel(oc);
                const std::size_t w_oc = static_cast<std::size_t>(oc) * g.kernel_plane;
                for (std::uint32_t oy = 0; oy < g.y.output; ++oy) {
                    const Taps ty = taps_at(g.y, oy);
                    for (std::uint32_t ox = 0; ox < g.x.output; ++ox) {
                        const Taps tx = taps_at(g.x, ox);
                        const float go = *grad_output++;
                        if (kernel.bias_gradients) {
                            s.grad_bias[oc] += go;
                        }
                        if (ty.count == 0U || tx.count == 0U) {
                            continue;
                        }
                        const std::size_t x_at = x_plane + ty.position * g.x.input + tx.position;
                        const std::size_t w_at = w_oc + static_cast<std::size_t>(ty.first) * g.x.kernel + tx.first;
                        for (std::uint32_t row = 0; row < ty.count; ++row) {
                            const std::size_t xi = x_at + row * x_row_step;
                            const std::size_t wi = w_at + static_cast<std::size_t>(row) * g.x.kernel;
                            kernel.taps(go, x + xi * xb, g.x.dilation, w + wi * wb, s.grad_input + xi,
                                kernel.weight_gradients ? s.grad_weights + wi : nullptr, tx.count);
                        }
                    }
                }
            }
        }
    }

    template <typename LayerKernel>
    auto backward_pointwise(const LayerKernel& layer_kernel, const Geometry& g, const std::byte* x, const std::byte* w, const BackwardSpans& s) noexcept
        -> void
    {
        const std::size_t xb = layer_kernel.x_bytes();
        const std::size_t wb = layer_kernel.w_bytes();
        const std::size_t x_row_step = static_cast<std::size_t>(g.y.stride) * g.x.input;
        const float* grad_output = s.grad_output;
        for (std::uint32_t group = 0; group < g.groups; ++group) {
            const std::size_t x_group = static_cast<std::size_t>(group) * g.in_per_group * g.in_plane;
            for (std::uint32_t ocg = 0; ocg < g.out_per_group; ++ocg) {
                const std::uint32_t oc = group * g.out_per_group + ocg;
                const auto kernel = layer_kernel.for_channel(oc);
                const std::size_t wi = static_cast<std::size_t>(oc) * g.in_per_group;
                for (std::uint32_t oy = 0; oy < g.y.output; ++oy) {
                    const std::size_t x_row = x_group + oy * x_row_step;
                    for (std::uint32_t ox = 0; ox < g.x.output; ++ox) {
                        const float go = *grad_output++;
                        if (kernel.bias_gradients) {
                            s.grad_bias[oc] += go;
                        }
                        const std::size_t xi = x_row + static_cast<std::size_t>(ox) * g.x.stride;
                        kernel.taps(go, x + xi * xb, g.in_plane, w + wi * wb, s.grad_input + xi,
                            kernel.weight_gradients ? s.grad_weights + wi : nullptr, g.in_per_group);
                    }
                }
            }
        }
    }

    template <typename Kernel>
    auto run_backward(const Kernel& kernel, Conv2DPath path, const Geometry& g, ConstTypedTensorView input, ConstTypedTensorView weights,
        const BackwardSpans& spans) noexcept -> void
    {
        switch (path) {
        case Conv2DPath::Depthwise:
            backward_depthwise(kernel, g, input.bytes.data(), weights.bytes.data(), spans);
            return;
        case Conv2DPath::Pointwise:
            backward_pointwise(kernel, g, input.bytes.data(), weights.bytes.data(), spans);
            return;
        case Conv2DPath::Generic:
            break;
        }
        backward_generic(kernel, g, input.bytes.data(), weights.bytes.data(), spans);
    }

    template <typename Codec>
    [[nodiscard]] auto backward_kernel(ConstTypedTensorView input, ConstTypedTensorView weights, ParameterGradients gradients,
        WeightScales scales) noexcept -> BackwardKernel<Codec, Codec>
    {
        return { detail::codec_of<Codec>(input), detail::codec_of<Codec>(weights), gradients.weights, gradients.bias, scales };
    }

    // One scale for the whole layer is the scale of the weight tensor; what is left in
    // `scales` afterwards is one scale per output channel, or nothing.
    auto fold_layer_scale(ConstTypedTensorView& weights, WeightScales& scales) noexcept -> void
    {
        if (scales.count == 1U) {
            weights.scale = scales.at(0U);
            scales = {};
        }
    }
} // namespace

auto Conv2DLayer::path(const Conv2DParams& params) noexcept -> Conv2DPath
{
    return validate_conv_params(params).ok() ? select_path(params) : Conv2DPath::Generic;
}

auto Conv2DLayer::forward(ConstTypedTensorView input, ConstTypedTensorView weights, ConstTypedTensorView bias,
    MutableTypedTensorView output, const Conv2DParams& p, WeightScales scales) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(validate_conv_params(p));
    const auto input_needed = static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w;
    const auto output_needed = static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w;
    const auto channels_per_group = p.channels_in / p.groups;
    const auto weights_needed = static_cast<std::size_t>(p.channels_out) * channels_per_group * p.kernel_h * p.kernel_w;
    input.elements = input_needed;
    output.elements = output_needed;
    weights.elements = weights_needed;
    bias.elements = p.channels_out;
    EDGEIST_RETURN_IF_ERROR(validate_weight_scales(scales, p.channels_out, weights.type));
    fold_layer_scale(weights, scales);
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(input, "conv2d input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(weights, "conv2d weight tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(bias, "conv2d bias tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(output, "conv2d output tensor invalid"));
    ActivationKind known = ActivationKind::None;
    if (!known_activation_kind(static_cast<std::uint8_t>(p.activation), known)) {
        return make_status(ErrorCode::InvalidArgument, "conv2d fused activation is not an ActivationKind");
    }

    // From here on nothing can fail: the views hold the element counts the loops address.
    const Geometry geometry = make_geometry(p);
    const Conv2DPath path = select_path(p);
    if (input.type == weights.type && input.type == output.type) {
        switch (input.type) {
        case NumericDataType::Float32:
            run_forward(float_forward<Fp32Codec>(input, weights, output, p.activation, scales), path, geometry, input, weights, bias, output);
            return Status::success();
        case NumericDataType::Float16:
            run_forward(float_forward<Fp16Codec>(input, weights, output, p.activation, scales), path, geometry, input, weights, bias, output);
            return Status::success();
        case NumericDataType::Int8: {
            const Int8Rescale rescale { input.scale, weights.scale, output.scale, p.activation, input.zero_point, output.zero_point, scales };
            if (int8_sum_fits_int32(p, input.zero_point)) {
                run_forward(Int8Forward<std::int32_t> { rescale }, path, geometry, input, weights, bias, output);
            } else {
                // More taps per output element than an int32 sum can hold in the worst case.
                run_forward(Int8Forward<std::int64_t> { rescale }, Conv2DPath::Generic, geometry, input, weights, bias, output);
            }
            return Status::success();
        }
        }
    }
    // Tensors of different types: float accumulation of the decoded values, as for fp32 and fp16.
    run_forward(float_forward<AnyCodec>(input, weights, output, p.activation, scales), Conv2DPath::Generic, geometry, input, weights, bias, output);
    return Status::success();
}

auto Conv2DLayer::backward(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView weights,
    Span<float> grad_input, Span<float> grad_weights, Span<float> grad_bias,
    const Conv2DParams& p, bool accumulate, bool compute_parameter_gradients) noexcept -> Status
{
    return backward(input, grad_output, weights, grad_input, grad_weights, grad_bias, p, accumulate,
        compute_parameter_gradients ? ParameterGradients::all() : ParameterGradients::none(), WeightScales {});
}

auto Conv2DLayer::backward(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView weights,
    Span<float> grad_input, Span<float> grad_weights, Span<float> grad_bias,
    const Conv2DParams& p, bool accumulate, ParameterGradients gradients, WeightScales scales) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(validate_conv_params(p));
    const auto input_needed = static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w;
    const auto output_needed = static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w;
    const auto channels_per_group = p.channels_in / p.groups;
    const auto weights_needed = static_cast<std::size_t>(p.channels_out) * channels_per_group * p.kernel_h * p.kernel_w;
    input.elements = input_needed;
    weights.elements = weights_needed;
    EDGEIST_RETURN_IF_ERROR(validate_weight_scales(scales, p.channels_out, weights.type));
    fold_layer_scale(weights, scales);
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(input, "conv2d backward input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(weights, "conv2d backward weight tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(require_span_size(grad_output.size(), output_needed, "conv2d backward grad_output too small"));
    EDGEIST_RETURN_IF_ERROR(require_span_size(grad_input.size(), input_needed, "conv2d backward grad_input too small"));
    if (gradients.weights) {
        EDGEIST_RETURN_IF_ERROR(require_span_size(grad_weights.size(), weights_needed, "conv2d backward grad_weights too small"));
    }
    if (gradients.bias) {
        EDGEIST_RETURN_IF_ERROR(require_span_size(grad_bias.size(), p.channels_out, "conv2d backward grad_bias too small"));
    }

    std::fill(grad_input.begin(), grad_input.begin() + input_needed, 0.0F);
    if (gradients.weights && !accumulate) {
        std::fill(grad_weights.begin(), grad_weights.begin() + weights_needed, 0.0F);
    }
    if (gradients.bias && !accumulate) {
        std::fill(grad_bias.begin(), grad_bias.begin() + p.channels_out, 0.0F);
    }

    const Geometry geometry = make_geometry(p);
    const Conv2DPath path = select_path(p);
    const BackwardSpans spans { grad_output.data(), grad_input.data(), gradients.weights ? grad_weights.data() : nullptr,
        gradients.bias ? grad_bias.data() : nullptr };
    if (input.type == weights.type) {
        switch (input.type) {
        case NumericDataType::Float32:
            run_backward(backward_kernel<Fp32Codec>(input, weights, gradients, scales), path, geometry, input, weights, spans);
            return Status::success();
        case NumericDataType::Float16:
            run_backward(backward_kernel<Fp16Codec>(input, weights, gradients, scales), path, geometry, input, weights, spans);
            return Status::success();
        case NumericDataType::Int8:
            run_backward(backward_kernel<Int8Codec>(input, weights, gradients, scales), path, geometry, input, weights, spans);
            return Status::success();
        }
    }
    backward_generic(BackwardKernel<AnyCodec, AnyCodec> { detail::codec_of<AnyCodec>(input), detail::codec_of<AnyCodec>(weights), gradients.weights,
                         gradients.bias, scales },
        geometry, input.bytes.data(), weights.bytes.data(), spans);
    return Status::success();
}

} // namespace edgeist::layers
