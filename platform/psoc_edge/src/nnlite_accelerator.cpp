#include "edgeist/platform/psoc_edge/nnlite_accelerator.hpp"

#include <cstdint>

#include "cy_device_headers.h"
#include "cy_nnlite.h"
#include "cy_sysclk.h"
#include "edgeist/platform/psoc_edge/psoc_edge_port.h"

// NNLite through Infineon's PDL (cy_nnlite.c): the register sequence of Infineon's own kernels for
// it (cy_nn_kernel.c of the device support library: __Cy_NNLite_FullyConnected,
// __Cy_NNLite_Convolution, __Cy_NNLite_DepthwiseConvolution), without their RTOS layer, DMA queue
// and interrupt: one layer at a time, polled. What the registers get is planned in nnlite_plan.cpp.

namespace edgeist::platform::psoc_edge {

namespace {
    // The chip has one NPU: the driver's state of it, and the accelerator object that holds it.
    cy_nnlite_context_t g_context {};
    const NnliteAccelerator* g_owner = nullptr;

    constexpr std::uint32_t kBusErrors = NNLITE_INTR_ERRORS_MASK; // a streamer got an error response from the bus
    constexpr std::uint32_t kFinished = MXNNLITE_2_0_INTR_INTR_DONE_Msk | kBusErrors;
    constexpr std::uint32_t kAccumulatorSaturated = MXNNLITE_2_0_INTR_INTR_ACCUMULATION_SATURATION_Msk;
    constexpr std::uint32_t kScalingSaturated = MXNNLITE_2_0_INTR_INTR_INPUT_PRESCALE_SATURATION_Msk | MXNNLITE_2_0_INTR_INTR_OUTPUT_PRESCALE_SATURATION_Msk
        | MXNNLITE_2_0_INTR_INTR_OUTPUT_POSTSCALE_SATURATION_Msk;

    [[nodiscard]] auto inside(std::uintptr_t begin, std::size_t bytes, std::uintptr_t region, std::size_t region_bytes) noexcept -> bool
    {
        return bytes != 0U && begin >= region && bytes <= region_bytes && begin - region <= region_bytes - bytes;
    }

    // Memory that both bus masters of the NPU decode: the SoCMEM and the system SRAM (the driver
    // turns their addresses into the ones of the master that reads weights, bias and multipliers).
    [[nodiscard]] auto reachable(ByteSpan memory) noexcept -> bool
    {
        const auto begin = reinterpret_cast<std::uintptr_t>(memory.data());
        return inside(begin, memory.size(), CY_SOCMEM_RAM_BASE, CY_SOCMEM_RAM_SIZE) || inside(begin, memory.size(), CY_SRAM_BASE, CY_SRAM_SIZE);
    }

    // The data cache of the Cortex-M55 around a transfer of the NPU. `bytes` is a multiple of the
    // cache line and `address` on a line (nnlite::regions_of()).
    auto write_cache_to_memory(void* address, std::size_t bytes) noexcept -> void
    {
#if defined(__DCACHE_PRESENT) && (__DCACHE_PRESENT == 1U)
        SCB_CleanDCache_by_Addr(static_cast<volatile void*>(address), static_cast<std::int32_t>(bytes));
#else
        (void)address;
        (void)bytes;
#endif
    }

    auto forget_cached(void* address, std::size_t bytes) noexcept -> void
    {
#if defined(__DCACHE_PRESENT) && (__DCACHE_PRESENT == 1U)
        SCB_InvalidateDCache_by_Addr(static_cast<volatile void*>(address), static_cast<std::int32_t>(bytes));
#else
        (void)address;
        (void)bytes;
#endif
    }

    class Busy final {
    public:
        explicit Busy(bool& flag) noexcept
            : flag_(flag)
        {
            flag_ = true;
        }
        ~Busy() { flag_ = false; }
        Busy(const Busy&) = delete;
        auto operator=(const Busy&) -> Busy& = delete;

    private:
        bool& flag_;
    };
} // namespace

NnliteAccelerator::NnliteAccelerator(NnliteConfig config) noexcept
    : workspace_(config.workspace)
    , poll_limit_(config.poll_limit)
{
}

NnliteAccelerator::~NnliteAccelerator()
{
    deinit();
}

auto NnliteAccelerator::init() noexcept -> Status
{
    if (initialised_) {
        return Status::success();
    }
    if (workspace_.data() == nullptr || workspace_.size() < nnlite::kCacheLine
        || reinterpret_cast<std::uintptr_t>(workspace_.data()) % nnlite::kCacheLine != 0U) {
        return make_status(ErrorCode::InvalidArgument, "the NNLite workspace must start on a cache line (32 bytes) and hold at least one");
    }
    if (!reachable(workspace_)) {
        return make_status(ErrorCode::StorageError,
            "the NNLite workspace must lie in the SoCMEM (or the system SRAM): NNLite reads and writes it as a bus master and reaches neither the DTCM of "
            "the Cortex-M55 nor a memory behind the SMIF");
    }
    if (g_owner != nullptr && g_owner != this) {
        return make_status(ErrorCode::NotInitialized, "another NnliteAccelerator holds the NPU: the chip has one");
    }
    if (board_npu_ready() == 0) {
        return make_status(ErrorCode::NotInitialized,
            "the secure side has not handed NNLite to this firmware (its registers and its two bus masters): on the PSOC Edge E84 AI Kit flash the "
            "starter of this version");
    }
    // Out of reset and clocked (CLK_HF0, the clock of the Cortex-M33).
    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_MXNNLITE_PERI_NR, CY_MMIO_MXNNLITE_GROUP_NR, CY_MMIO_MXNNLITE_SLAVE_NR, CY_MMIO_MXNNLITE_CLK_HF_NR);
    g_context = cy_nnlite_context_t {};
    if (Cy_NNLite_Init(MXNNLITE_2_0, &g_context) != CY_NNLITE_SUCCESS) {
        Cy_SysClk_PeriGroupSlaveDeinit(CY_MMIO_MXNNLITE_PERI_NR, CY_MMIO_MXNNLITE_GROUP_NR, CY_MMIO_MXNNLITE_SLAVE_NR);
        return make_status(ErrorCode::NotInitialized, "the NNLite driver did not initialise");
    }
    // Whatever was configured before is reset; the NPU is polled, so it raises no interrupt and no trigger.
    (void)Cy_NNLite_Stop(MXNNLITE_2_0, &g_context);
    (void)Cy_NNLite_SetInterruptMask(MXNNLITE_2_0, 0U);
    (void)Cy_NNLite_DatawireTriggerEnable(MXNNLITE_2_0, false);
    (void)Cy_NNLite_InterruptClear(MXNNLITE_2_0, NNLITE_INTR_MASK);
    g_owner = this;
    counters_ = NnliteCounters {};
    initialised_ = true;
    usable_ = true;
    return Status::success();
}

auto NnliteAccelerator::deinit() noexcept -> void
{
    if (!initialised_ || busy_) {
        return;
    }
    (void)Cy_NNLite_Stop(MXNNLITE_2_0, &g_context);
    (void)Cy_NNLite_DeInit(MXNNLITE_2_0, &g_context);
    Cy_SysClk_PeriGroupSlaveDeinit(CY_MMIO_MXNNLITE_PERI_NR, CY_MMIO_MXNNLITE_GROUP_NR, CY_MMIO_MXNNLITE_SLAVE_NR);
    g_owner = nullptr;
    initialised_ = false;
    usable_ = false;
}

auto NnliteAccelerator::is_available() const noexcept -> bool
{
    return initialised_ && usable_;
}

auto NnliteAccelerator::fits(const nnlite::LayerPlan& plan) const noexcept -> bool
{
    return nnlite::regions_of(plan).total <= workspace_.size();
}

auto NnliteAccelerator::supports_linear(const LinearOperation& operation) const noexcept -> bool
{
    nnlite::LayerPlan plan;
    const auto refusal = nnlite::plan_linear(operation, plan);
    if (refusal != nnlite::Refusal::None) {
        counters_.last_refusal = refusal;
        return false;
    }
    if (!fits(plan)) {
        counters_.workspace_too_small = true;
        return false;
    }
    return is_available();
}

auto NnliteAccelerator::supports_conv2d(const Conv2dOperation& operation) const noexcept -> bool
{
    nnlite::LayerPlan plan;
    const auto refusal = nnlite::plan_conv2d(operation, plan);
    if (refusal != nnlite::Refusal::None) {
        counters_.last_refusal = refusal;
        return false;
    }
    if (!fits(plan)) {
        counters_.workspace_too_small = true;
        return false;
    }
    return is_available();
}

auto NnliteAccelerator::linear(const LinearOperation& operation) noexcept -> Status
{
    nnlite::LayerPlan plan;
    if (nnlite::plan_linear(operation, plan) != nnlite::Refusal::None) {
        return make_status(ErrorCode::UnsupportedLayer, "NNLite does not compute this Linear layer");
    }
    return compute(operation, plan);
}

auto NnliteAccelerator::conv2d(const Conv2dOperation& operation) noexcept -> Status
{
    nnlite::LayerPlan plan;
    if (nnlite::plan_conv2d(operation, plan) != nnlite::Refusal::None) {
        return make_status(ErrorCode::UnsupportedLayer, "NNLite does not compute this Conv2d layer");
    }
    return compute(operation, plan);
}

template <typename Operation>
auto NnliteAccelerator::compute(const Operation& operation, const nnlite::LayerPlan& plan) noexcept -> Status
{
    if (!is_available()) {
        return make_status(ErrorCode::NotInitialized, "NNLite is not available");
    }
    if (busy_) {
        return make_status(ErrorCode::InvalidArgument, "NNLite is computing another layer");
    }
    const Busy busy(busy_);
    const auto regions = nnlite::regions_of(plan);
    if (regions.total > workspace_.size()) {
        ++counters_.failures;
        return make_status(ErrorCode::BufferTooSmall, "the NNLite workspace is too small for this layer (nnlite::workspace_bytes(model))");
    }
    std::byte* const base = workspace_.data();
    // The tensors in the layouts of the NPU, in memory it reaches; then out of the cache into that memory.
    nnlite::stage_input(operation, plan, reinterpret_cast<std::int8_t*>(base + regions.input));
    nnlite::stage_weights(operation, plan, reinterpret_cast<std::int8_t*>(base + regions.weights));
    if (!nnlite::stage_parameters(operation, plan, reinterpret_cast<std::int32_t*>(base + regions.bias), reinterpret_cast<float*>(base + regions.multipliers))) {
        ++counters_.failures;
        return make_status(ErrorCode::NumericError, "a bias or scale of the layer cannot be given to NNLite");
    }
    write_cache_to_memory(base, regions.parameters_end);
    EDGEIST_RETURN_IF_ERROR(run(plan, regions));
    // What the NPU wrote is in the memory, not in the cache.
    forget_cached(base + regions.output, regions.output_bytes);
    nnlite::store_output(operation, plan, reinterpret_cast<const std::int8_t*>(base + regions.output));
    return Status::success();
}

auto NnliteAccelerator::run(const nnlite::LayerPlan& plan, const nnlite::Regions& regions) noexcept -> Status
{
    NNLITE_Type* const npu = MXNNLITE_2_0;
    std::byte* const base = workspace_.data();
    // A layer that failed leaves the NPU and its driver reset; a failure of the hardware itself
    // takes the accelerator out of service.
    const auto failed = [&](ErrorCode code, const char* message, bool hardware) noexcept -> Status {
        (void)Cy_NNLite_Stop(npu, &g_context);
        (void)Cy_NNLite_InterruptClear(npu, NNLITE_INTR_MASK);
        ++counters_.failures;
        if (hardware) {
            usable_ = false;
        }
        return make_status(code, message);
    };

    // Every layer starts from a reset NPU (the abort command), idle before it is configured. Seen
    // during the bring-up, with the bias still behind the weights (nnlite_plan.hpp): without the
    // reset more layers were wrong, a convolution at its first position, a Linear layer in every
    // output. Whether the buffers in their present order still need it was not measured again.
    (void)Cy_NNLite_Stop(npu, &g_context);
    std::uint32_t polls = 0;
    while ((npu->STATUS & MXNNLITE_2_0_STATUS_BUSY_STATUS_Msk) != 0U && polls < poll_limit_) {
        ++polls;
    }
    if (polls >= poll_limit_) {
        return failed(ErrorCode::Timeout, "NNLite did not become idle after a reset: the NPU is taken out of service", true);
    }
    if (Cy_NNLite_ActivationStreamerCfg(npu, &g_context, plan.filter_width, plan.filter_height, plan.repeats, plan.input_width, plan.input_height,
            plan.input_channels, plan.pad_value, static_cast<std::uint8_t>(plan.pad_width), static_cast<std::uint8_t>(plan.pad_height),
            static_cast<std::uint8_t>(plan.stride_width), static_cast<std::uint8_t>(plan.stride_height), plan.input_offset)
        != CY_NNLITE_SUCCESS) {
        return failed(ErrorCode::InvalidArgument, "NNLite did not take the shape of the layer (activation streamer)", false);
    }
    if (Cy_NNLite_WeightStreamerCfg(npu, &g_context, plan.weights_per_fetch, 0) != CY_NNLITE_SUCCESS) {
        return failed(ErrorCode::InvalidArgument, "NNLite did not take the shape of the layer (weight streamer)", false);
    }
    // Multiply and accumulate with a bias, one multiplier per output channel, 8-bit activations,
    // weights and outputs; the fused activation is the clamp of the output streamer.
    (void)Cy_NNLite_PipelineConfig(npu, CY_NNLITE_MUL, plan.fetch == nnlite::Fetch::DepthwiseStriped ? CY_NNLITE_DWACT_WGT : CY_NNLITE_ACT_WGT, false, true,
        false, CY_NNLITE_OUTSCALE_PER_AXIS, CY_NNLITE_RESCALE_NONE, CY_NNLITE_ACTIVATION_NONE, CY_NNLITE_ACTIVATION_8BIT, CY_NNLITE_ACTIVATION_8BIT,
        CY_NNLITE_OUTPUT_8BIT);
    (void)Cy_NNLite_SetInterpolationParam(npu, 0U, 1.0F); // no scaling behind the activation stage
    (void)Cy_NNLite_SetInterpolationParam(npu, 1U, 1.0F);
    (void)Cy_NNLite_SetInterruptMask(npu, 0U);
    (void)Cy_NNLite_DatawireTriggerEnable(npu, false);
    const cy_nnlite_clipping_t clipping { plan.clip_min, plan.clip_max };
    if (Cy_NNLite_OutputStreamerCfg(npu, &g_context, clipping, plan.output_offset, plan.output_width, plan.output_height, plan.output_channels_register)
        != CY_NNLITE_SUCCESS) {
        return failed(ErrorCode::InvalidArgument, "NNLite did not take the shape of the layer (output streamer)", false);
    }
    (void)Cy_NNLite_SetPrePostScaling(npu, 0.0F, reinterpret_cast<const float*>(base + regions.multipliers));
    (void)Cy_NNLite_StreamerBaseAddrSet(npu, CY_NNLITE_ACTIVATION_STREAMER, base + regions.input);
    (void)Cy_NNLite_StreamerBaseAddrSet(npu, CY_NNLITE_WEIGHT_STREAMER, base + regions.weights);
    (void)Cy_NNLite_StreamerBaseAddrSet(npu, CY_NNLITE_BIAS_STREAMER, base + regions.bias);
    (void)Cy_NNLite_StreamerBaseAddrSet(npu, CY_NNLITE_OUT_STREAMER, base + regions.output);
    (void)Cy_NNLite_InterruptClear(npu, NNLITE_INTR_MASK);

    if (Cy_NNLite_Start(npu, &g_context) != CY_NNLITE_SUCCESS) {
        return failed(ErrorCode::NotInitialized, "NNLite did not start the layer", false);
    }
    // Done when the NPU says so (or reports a bus error) and is no longer busy.
    polls = 0;
    while (((npu->INTR & kFinished) == 0U || (npu->STATUS & MXNNLITE_2_0_STATUS_BUSY_STATUS_Msk) != 0U) && polls < poll_limit_) {
        ++polls;
    }
    const std::uint32_t causes = npu->INTR;
    counters_.last_interrupt_status = causes;
    if (polls >= poll_limit_) {
        return failed(ErrorCode::Timeout, "an NNLite layer did not finish: the NPU is taken out of service", true);
    }
    (void)Cy_NNLite_WaitForCompletion(npu, &g_context); // not busy any more: clears the causes, the driver is ready for the next layer
    if ((causes & kBusErrors) != 0U) {
        return failed(ErrorCode::StorageError, "a bus master of NNLite got an error from the bus: it does not reach the workspace; the NPU is taken out of service",
            true);
    }
    if ((causes & kAccumulatorSaturated) != 0U) {
        return failed(ErrorCode::NumericError, "the accumulator of NNLite saturated in this layer", false);
    }
    if ((causes & kScalingSaturated) != 0U) {
        ++counters_.scaling_saturations;
    }
    ++counters_.layers;
    return Status::success();
}

} // namespace edgeist::platform::psoc_edge
