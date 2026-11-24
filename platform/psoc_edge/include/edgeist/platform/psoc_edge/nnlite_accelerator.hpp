#pragma once

// NNLite, the small neural processing unit of the PSOC Edge E84, as an accelerator of Edgeist's
// inference (edgeist/runtime/inference_accelerator.hpp): int8 Linear layers and int8 Conv2d layers
// with one group or depthwise, without dilation, with a fused ReLU or ReLU6 at most. The plan of a
// layer and what is refused are in nnlite_plan.hpp; this class drives the hardware through
// Infineon's PDL (cy_nnlite). Page: doc/hardware_acceleration.md.
//
// Results are not the bits of the software kernels: an output element of a layer is at most one
// quantisation step away from the software's for the same input, and through a model the
// differences add up. Use it with AccelerationPolicy::PreferHardware or RequireHardware where that
// is acceptable; comparisons that require identical bits run with the default policy.
//
//   alignas(32) static std::byte workspace[...];          // in the SoCMEM; size: nnlite::workspace_bytes(model)
//   NnliteAccelerator npu({ ByteSpan(workspace) });
//   EDGEIST_RETURN_IF_ERROR(npu.init());
//   config.acceleration_policy = AccelerationPolicy::PreferHardware;
//   config.inference_accelerator = &npu;
//
// The workspace. NNLite reads activations, weights, bias and multipliers and writes its output as
// a bus master of the chip, and only memory that its two bus masters reach will do: the SoCMEM (or
// the system SRAM), not the DTCM of the Cortex-M55 (its stack) and not a memory behind the SMIF.
// The backend copies the tensors of a layer into the workspace in the NPU's layouts, cleans the
// data cache over them, runs the layer, invalidates the cache over the output and copies it back.
// The workspace must start on a cache line (32 bytes) and hold the largest layer; a layer that
// does not fit is not supported and runs in software. Where the buffers of a layer lie in the
// workspace is fixed by nnlite::regions_of(): the NPU depends on their order (nnlite_plan.hpp).
//
// The chip. The secure side has to hand the NPU over: its registers open to the firmware, and its
// two bus masters in a protection context for which the memory of the workspace is open.
// board_npu_ready() (psoc_edge_port.h) says whether it did; init() fails without it. init()
// switches the NPU on (its clock is CLK_HF0, the clock of the Cortex-M33), deinit() off.
//
// One layer at a time: a call returns when the NPU is done (every layer starts from a reset NPU;
// it is polled, and a layer that does not finish within `poll_limit` polls is aborted). After a
// failure that says the hardware cannot be used (a bus error of one of its masters, a layer that
// does not finish) the accelerator reports itself as not available, so that the runtime does not
// wait for it again layer after layer.

#include <cstddef>
#include <cstdint>

#include "edgeist/platform/psoc_edge/nnlite_plan.hpp"
#include "edgeist/runtime/inference_accelerator.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist::platform::psoc_edge {

struct NnliteConfig {
    // Memory that NNLite reaches as a bus master, starting on a cache line (32 bytes).
    ByteSpan workspace {};
    // Status polls after which a layer counts as hung (some seconds at 400 MHz).
    std::uint32_t poll_limit { 100'000'000U };
};

// What the accelerator did since init().
struct NnliteCounters {
    std::uint32_t layers { 0 }; // layers computed by the NPU
    std::uint32_t failures { 0 }; // calls that returned an error
    // Layers after which the NPU reported that its scaling stage saturated. The value is clamped
    // to the output range in that case, as in software; counted to learn when it happens.
    std::uint32_t scaling_saturations { 0 };
    std::uint32_t last_interrupt_status { 0 }; // the NPU's interrupt causes after the last layer (MXNNLITE INTR)
    nnlite::Refusal last_refusal { nnlite::Refusal::None }; // why the last layer that was not supported was not planned
    bool workspace_too_small { false }; // a layer was planned and did not fit into the workspace
};

class NnliteAccelerator final : public InferenceAccelerator {
public:
    explicit NnliteAccelerator(NnliteConfig config) noexcept;
    ~NnliteAccelerator() override;

    // Switches the NPU on. Errors: InvalidArgument (no workspace, or not on a cache line),
    // StorageError (the workspace is not in memory the NPU reaches), NotInitialized (the secure
    // side did not hand the NPU over, or another NnliteAccelerator has it).
    [[nodiscard]] auto init() noexcept -> Status;
    // Switches the NPU off. Not while a layer runs.
    auto deinit() noexcept -> void;

    [[nodiscard]] auto is_available() const noexcept -> bool override;
    [[nodiscard]] auto supports_linear(const LinearOperation& operation) const noexcept -> bool override;
    [[nodiscard]] auto linear(const LinearOperation& operation) noexcept -> Status override;
    [[nodiscard]] auto supports_conv2d(const Conv2dOperation& operation) const noexcept -> bool override;
    [[nodiscard]] auto conv2d(const Conv2dOperation& operation) noexcept -> Status override;

    [[nodiscard]] auto counters() const noexcept -> const NnliteCounters& { return counters_; }

private:
    template <typename Operation>
    [[nodiscard]] auto compute(const Operation& operation, const nnlite::LayerPlan& plan) noexcept -> Status;
    [[nodiscard]] auto fits(const nnlite::LayerPlan& plan) const noexcept -> bool;
    // Runs one planned layer on staged buffers in the workspace.
    [[nodiscard]] auto run(const nnlite::LayerPlan& plan, const nnlite::Regions& regions) noexcept -> Status;

    ByteSpan workspace_ {};
    std::uint32_t poll_limit_ { 0 };
    bool initialised_ { false };
    bool usable_ { false }; // false after a failure that says the hardware cannot be used
    bool busy_ { false };
    mutable NnliteCounters counters_ {};
};

} // namespace edgeist::platform::psoc_edge
