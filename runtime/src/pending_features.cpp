#include "edgeist/runtime/pending_features.hpp"

namespace edgeist::pending {

auto require_executable_model(const ModelInfo& info) noexcept -> Status
{
    // Every feature of layout 3 is executed: Mul layers since the squeeze-and-excitation
    // blocks of MobileNetV3. A feature that the format defines before the runtime executes
    // it gets its reject_* function here again.
    (void)info;
    return Status::success();
}

} // namespace edgeist::pending
