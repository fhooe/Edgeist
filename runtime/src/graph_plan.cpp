#include "edgeist/runtime/graph_plan.hpp"

#include <algorithm>

namespace edgeist {

namespace {

    // A layer whose backward pass needs the values of its inputs: every layer but Add, whose
    // gradient does not depend on them (Mul needs both inputs, one for the other's gradient).
    [[nodiscard]] constexpr auto layer_saves_inputs(LayerId id) noexcept -> bool
    {
        return id != LayerId::Add;
    }

    // True when a layer from `first_layer` on reads a tensor with a number below `floor`.
    [[nodiscard]] auto reads_tensor_below(const ModelInfo& info, std::size_t first_layer, std::size_t floor) noexcept -> bool
    {
        for (std::size_t c = first_layer; c < info.layers.size(); ++c) {
            const auto& layer = info.layers[c];
            for (std::size_t k = 0; k < layer.input_count(); ++k) {
                if (input_tensor(layer, k) < floor) {
                    return true;
                }
            }
        }
        return false;
    }

    // Visits the valid inner cuts from the last to the first. One pass: while the boundary
    // moves towards the front, `oldest` is the oldest tensor that a layer behind it reads.
    template <typename Visit>
    auto for_each_valid_cut_backwards(const ModelInfo& info, Visit&& visit) noexcept -> void
    {
        std::size_t oldest = kNoTensorIndex;
        for (std::size_t boundary = info.layers.size(); boundary-- > 1U;) {
            const auto& layer = info.layers[boundary];
            for (std::size_t k = 0; k < layer.input_count(); ++k) {
                oldest = std::min(oldest, input_tensor(layer, k));
            }
            // Tensor `boundary` is the output of layer boundary - 1: the one tensor that crosses.
            if (oldest >= boundary) {
                visit(boundary);
            }
        }
    }

    struct HoldSlot {
        std::size_t tensor { kNoTensorIndex }; // occupant; kNoTensorIndex: free
        std::size_t last_reader { kNoTensorIndex };
        bool read_by_saving_layer { false }; // a reader other than Add keeps a copy for its backward pass
    };

} // namespace

auto require_supported_graph(const ModelInfo& info) noexcept -> Status
{
    const auto layer_count = info.layers.size();
    // First the tables as such, so that an inconsistent ModelInfo is reported as that.
    for (std::size_t i = 0; i < layer_count; ++i) {
        const auto& layer = info.layers[i];
        for (std::size_t k = 0; k < layer.input_count(); ++k) {
            const auto predecessor = layer.predecessors[k];
            const bool model_input = predecessor == kPredecessorModelInput;
            if (model_input ? i != 0U : predecessor >= i) {
                return make_status(ErrorCode::InvalidModel, "a layer must read earlier layers, and only the first layer reads the model input");
            }
        }
    }
    // Every layer but the last has a reader; the output of the last layer is the model
    // output. Nearly always the next layer is a reader, so the search ends at once.
    for (std::size_t i = 0; i + 1U < layer_count; ++i) {
        const auto tensor = output_tensor(i);
        bool read = false;
        for (std::size_t c = i + 1U; c < layer_count && !read; ++c) {
            read = layer_reads_tensor(info.layers[c], tensor);
        }
        if (!read) {
            return make_status(ErrorCode::UnsupportedLayer,
                "the output of a layer is not read by any later layer: every layer but the last needs a reader (check the predecessor tables)");
        }
    }
    return Status::success();
}

auto is_valid_partition_cut(const ModelInfo& info, std::size_t boundary) noexcept -> bool
{
    const auto layer_count = info.layers.size();
    if (boundary == 0U || boundary >= layer_count) {
        return boundary == 0U || boundary == layer_count;
    }
    return !reads_tensor_below(info, boundary, boundary);
}

auto valid_partition_cuts(const ModelInfo& info, Span<std::uint32_t> cuts, std::size_t& count) noexcept -> Status
{
    count = 0;
    for_each_valid_cut_backwards(info, [&count](std::size_t) noexcept { ++count; });
    if (cuts.size() < count || (cuts.data() == nullptr && count != 0U)) {
        return make_status(ErrorCode::BufferTooSmall, "span is too small for the valid partition cuts of the model");
    }
    std::size_t next = count;
    for_each_valid_cut_backwards(info, [&cuts, &next](std::size_t boundary) noexcept { cuts[--next] = static_cast<std::uint32_t>(boundary); });
    return Status::success();
}

auto plan_graph(const ModelInfo& info, const PartitionRange& range, bool training, Span<TensorPlan> tensors, GraphPlan& plan) noexcept -> Status
{
    return plan_graph(info, range, training ? BackwardPlan::all(range) : BackwardPlan::none(range), tensors, plan);
}

auto plan_graph(const ModelInfo& info, const PartitionRange& range, const BackwardPlan& backward, Span<TensorPlan> tensors, GraphPlan& plan) noexcept
    -> Status
{
    plan = {};
    const auto layer_count = info.layers.size();
    if (range.first >= range.last || range.last > layer_count) {
        return make_status(ErrorCode::InvalidArgument, "graph plan needs a non-empty layer range inside the model");
    }
    if (backward.first_layer < range.first || backward.first_layer > range.last || backward.runs != (backward.first_layer < range.last)
        || backward.input_gradient != (backward.runs && backward.first_layer == range.first)) {
        return make_status(ErrorCode::InvalidArgument, "the plan of the backward pass does not belong to the layer range");
    }
    const bool record = !tensors.empty();
    if (record && (tensors.data() == nullptr || tensors.size() < layer_count + 1U)) {
        return make_status(ErrorCode::BufferTooSmall, "graph plan needs one entry per tensor of the model");
    }
    for (std::size_t t = 0; t < tensors.size(); ++t) {
        tensors[t] = {};
    }

    std::array<HoldSlot, kMaxHoldSlots> slots {};
    const auto slot_of = [&slots, &plan](std::size_t tensor) noexcept -> std::size_t {
        for (std::size_t s = 0; s < plan.hold_slot_count; ++s) {
            if (slots[s].tensor == tensor) {
                return s;
            }
        }
        return kNoTensorIndex;
    };
    const auto elements_of = [&info, &range](std::size_t tensor, std::size_t& elements) noexcept -> Status {
        return tensor == range.first ? info.layers[range.first].input_elements(elements) : info.layers[tensor - 1U].output_elements(elements);
    };

    // The tensor is complete: every reader has been visited. Decides whether it is saved,
    // records it and gives its hold slot back.
    const auto close_tensor = [&](std::size_t tensor) noexcept -> Status {
        TensorPlan entry;
        EDGEIST_RETURN_IF_ERROR(elements_of(tensor, entry.elements));
        // A reader other than Add that the backward pass runs through keeps a copy of its input
        // (a Mul of both: each input's gradient is the output gradient times the other input).
        bool read_by_saving_layer = false;
        entry.hold_slot = slot_of(tensor);
        if (entry.hold_slot != kNoTensorIndex) {
            entry.last_reader = slots[entry.hold_slot].last_reader;
            read_by_saving_layer = slots[entry.hold_slot].read_by_saving_layer;
            slots[entry.hold_slot] = {};
            // The gradients of the readers are summed in a slot only if somebody reads the sum.
            entry.gradient_held = backward.gradient_is_read(tensor);
            if (entry.gradient_held) {
                plan.gradient_slot_elements[entry.hold_slot] = std::max(plan.gradient_slot_elements[entry.hold_slot], entry.elements);
            }
        } else if (tensor < range.last) {
            // Not held: the layer directly behind the producer is the only reader.
            const auto& next = info.layers[tensor];
            if (!layer_reads_tensor(next, tensor)) {
                return make_status(ErrorCode::UnsupportedLayer, "the output of a layer is not read by any layer of its partition");
            }
            entry.last_reader = tensor;
            read_by_saving_layer = layer_saves_inputs(next.id) && backward.runs_through(tensor);
        }
        // The derivative of a fused activation is computed from the output of its layer.
        const bool fused_output = tensor > range.first && tensor < range.last && info.layers[tensor - 1U].activation != ActivationKind::None
            && backward.runs_through(tensor - 1U);
        entry.saved = read_by_saving_layer || fused_output;
        if (entry.saved && !checked_add(plan.saved_elements, entry.elements, plan.saved_elements)) {
            return make_status(ErrorCode::OutOfBounds, "saved activation element count overflow");
        }
        if (record) {
            tensors[tensor] = entry;
        }
        return Status::success();
    };

    // Backwards over the layers: the first reader met is the last reader of a tensor, and
    // a slot is free again once the sweep has passed the producer of its tensor.
    for (std::size_t c = range.last; c-- > range.first;) {
        const auto& layer = info.layers[c];
        for (std::size_t k = 0; k < layer.input_count(); ++k) {
            const auto tensor = input_tensor(layer, k);
            if (tensor < range.first || tensor > c) {
                return make_status(ErrorCode::InvalidArgument, "a layer reads a tensor from outside its partition");
            }
            auto slot = slot_of(tensor);
            if (slot == kNoTensorIndex && c > tensor) {
                // Layer `tensor` is the one directly behind the producer; this reader is further
                // behind, so the tensor has to be held. Take the smallest free slot that is large
                // enough, else enlarge the largest free one, else open a new one.
                std::size_t elements = 0;
                EDGEIST_RETURN_IF_ERROR(elements_of(tensor, elements));
                for (std::size_t s = 0; s < plan.hold_slot_count; ++s) {
                    if (slots[s].tensor != kNoTensorIndex) {
                        continue;
                    }
                    const auto size = plan.hold_slot_elements[s];
                    const bool fits = size >= elements;
                    if (slot == kNoTensorIndex) {
                        slot = s;
                        continue;
                    }
                    const auto best = plan.hold_slot_elements[slot];
                    const bool best_fits = best >= elements;
                    if (fits ? (!best_fits || size < best) : (!best_fits && size > best)) {
                        slot = s;
                    }
                }
                if (slot == kNoTensorIndex) {
                    if (plan.hold_slot_count == kMaxHoldSlots) {
                        return make_status(ErrorCode::UnsupportedLayer,
                            "the graph needs more tensors at the same time than the runtime can hold (kMaxHoldSlots skip connections that overlap)");
                    }
                    slot = plan.hold_slot_count++;
                }
                plan.hold_slot_elements[slot] = std::max(plan.hold_slot_elements[slot], elements);
                slots[slot] = HoldSlot { tensor, c, false };
            }
            if (slot != kNoTensorIndex && layer_saves_inputs(layer.id) && backward.runs_through(c)) {
                slots[slot].read_by_saving_layer = true;
            }
        }
        // The output of layer c keeps its slot while the inputs of layer c are placed: the
        // layer reads them while it writes its output.
        EDGEIST_RETURN_IF_ERROR(close_tensor(output_tensor(c)));
    }
    EDGEIST_RETURN_IF_ERROR(close_tensor(range.first));

    for (std::size_t s = 0; s < plan.hold_slot_count; ++s) {
        if (!checked_add(plan.hold_elements, plan.hold_slot_elements[s], plan.hold_elements)
            || !checked_add(plan.gradient_hold_elements, plan.gradient_slot_elements[s], plan.gradient_hold_elements)) {
            return make_status(ErrorCode::OutOfBounds, "held activation element count overflow");
        }
    }
    return Status::success();
}

} // namespace edgeist
