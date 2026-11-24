// parallel_for() and its executors (edgeist/runtime/parallel.hpp, parallel_split.hpp): which
// loops are split, that the chunks cover every item exactly once, the protocol of the two-thread
// executor under load and when the helper wakes up late, a parallel_for() inside a body, and that
// the users of parallel_for() -- the matrix kernels, Linear, Conv2d and the optimizers -- give the
// same bits with and without an executor.
#include "random_tensors.hpp"
#include "test_executor.hpp"
#include "test_support.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <set>
#include <thread>
#include <vector>

namespace {

using namespace testsupport;
using edgeist::ConstSpan;
using edgeist::ParallelExecutor;
using edgeist::Span;
namespace kernels = edgeist::layers::kernels;

// Installs an executor for the lifetime of the object.
class Installed {
public:
    explicit Installed(ParallelExecutor* executor) noexcept { edgeist::set_parallel_executor(executor); }
    Installed(const Installed&) = delete;
    auto operator=(const Installed&) -> Installed& = delete;
    ~Installed() { edgeist::set_parallel_executor(nullptr); }
};

// The ranges a parallel_for() handed to its body, and how often each item was in one.
struct Coverage {
    explicit Coverage(std::size_t count)
        : hits(count)
    {
    }
    std::vector<std::atomic<int>> hits;
    std::atomic<int> calls { 0 };

    auto body() noexcept
    {
        return [this](std::size_t begin, std::size_t end) noexcept {
            calls.fetch_add(1, std::memory_order_relaxed);
            for (std::size_t i = begin; i < end && i < hits.size(); ++i) {
                hits[i].fetch_add(1, std::memory_order_relaxed);
            }
        };
    }
    [[nodiscard]] auto each_once() const -> bool
    {
        for (const auto& hit : hits) {
            if (hit.load() != 1) {
                return false;
            }
        }
        return true;
    }
};

void test_without_an_executor_the_body_runs_once()
{
    EXPECT_TRUE(edgeist::parallel_executor() == nullptr);
    for (const std::size_t count : { std::size_t { 0 }, std::size_t { 1 }, std::size_t { 1000 } }) {
        std::vector<std::pair<std::size_t, std::size_t>> calls;
        edgeist::parallel_for(count, 1000000U, [&](std::size_t begin, std::size_t end) noexcept { calls.emplace_back(begin, end); });
        EXPECT_EQ(calls.size(), std::size_t { 1 });
        EXPECT_EQ(calls.front().first, std::size_t { 0 });
        EXPECT_EQ(calls.front().second, count);
    }
}

void test_which_loops_are_split()
{
    using edgeist::detail::items_per_chunk;
    using edgeist::detail::worth_splitting;
    constexpr auto kMax = std::numeric_limits<std::size_t>::max();
    EXPECT_TRUE(!worth_splitting(0U, 100U, 0U));
    EXPECT_TRUE(!worth_splitting(1U, 1000000U, 0U)); // one item: nothing to share
    EXPECT_TRUE(worth_splitting(2U, 0U, 0U));
    EXPECT_TRUE(!worth_splitting(2U, 0U, 1U));
    EXPECT_TRUE(!worth_splitting(9U, 100U, 1000U));
    EXPECT_TRUE(worth_splitting(10U, 100U, 1000U));
    EXPECT_TRUE(worth_splitting(kMax / 2U, 3U, kMax)); // the product overflows: certainly enough work
    EXPECT_EQ(items_per_chunk(0U, 256U), std::size_t { 1 });
    EXPECT_EQ(items_per_chunk(784U, 256U), std::size_t { 1 });
    EXPECT_EQ(items_per_chunk(10U, 256U), std::size_t { 25 });
    EXPECT_EQ(items_per_chunk(3U, 1U), std::size_t { 1 });

    ReversedExecutor executor(1000U, 256U);
    const Installed installed(&executor);
    Coverage small(9);
    edgeist::parallel_for(9U, 100U, small.body()); // 900 < 1000: in one piece
    EXPECT_EQ(executor.runs.load(), std::size_t { 0 });
    EXPECT_EQ(small.calls.load(), 1);
    Coverage large(100);
    edgeist::parallel_for(100U, 10U, large.body()); // 1000: split, 25 items per chunk
    EXPECT_EQ(executor.runs.load(), std::size_t { 1 });
    EXPECT_EQ(large.calls.load(), 4);
    EXPECT_TRUE(large.each_once());
}

void test_chunks_cover_every_item_once()
{
    for (const std::size_t chunk_work : { std::size_t { 1 }, std::size_t { 7 }, std::size_t { 64 } }) {
        ReversedExecutor reversed(0U, chunk_work);
        ThreadExecutor threads(0U, chunk_work);
        for (ParallelExecutor* executor : { static_cast<ParallelExecutor*>(&reversed), static_cast<ParallelExecutor*>(&threads) }) {
            const Installed installed(executor);
            for (const std::size_t count : { 2U, 3U, 17U, 64U, 65U, 1000U }) {
                for (const std::size_t item_work : { 1U, 3U, 100U }) {
                    Coverage coverage(count);
                    edgeist::parallel_for(count, item_work, coverage.body());
                    EXPECT_TRUE(coverage.each_once());
                }
            }
        }
    }
}

// Many short runs: the helper wakes up in time, too late (the caller has taken every chunk and
// closed the run) or for an old signal while a new run is posted.
void test_two_threads_under_load()
{
    ThreadExecutor executor;
    const Installed installed(&executor);
    Rng rng(11);
    bool all_once = true;
    for (int run = 0; run < 20000; ++run) {
        const std::size_t count = rng.range(0, 96);
        Coverage coverage(count);
        edgeist::parallel_for(count, 1U, coverage.body());
        all_once = all_once && coverage.each_once();
    }
    EXPECT_TRUE(all_once);
}

// The helper takes part: the caller's first chunk waits (at most two seconds) until another
// thread has worked on an item.
void test_the_helper_takes_part()
{
    ThreadExecutor executor;
    const Installed installed(&executor);
    const auto caller = std::this_thread::get_id();
    std::atomic<bool> helper_worked { false };
    std::vector<std::atomic<int>> hits(64);
    edgeist::parallel_for(hits.size(), 1U, [&](std::size_t begin, std::size_t end) noexcept {
        if (std::this_thread::get_id() != caller) {
            helper_worked.store(true);
        } else if (begin == 0U) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!helper_worked.load() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        for (std::size_t i = begin; i < end; ++i) {
            hits[i].fetch_add(1);
        }
    });
    EXPECT_TRUE(helper_worked.load());
    EXPECT_TRUE(executor.joined_runs() >= 1U);
    for (const auto& hit : hits) {
        EXPECT_EQ(hit.load(), 1);
    }
}

// A parallel_for() inside a body (an executor is busy then) runs in one piece in that thread.
void test_parallel_for_inside_a_body()
{
    ReversedExecutor reversed;
    ThreadExecutor threads;
    for (ParallelExecutor* executor : { static_cast<ParallelExecutor*>(&reversed), static_cast<ParallelExecutor*>(&threads) }) {
        const Installed installed(executor);
        constexpr std::size_t kOuter = 12;
        constexpr std::size_t kInner = 9;
        std::vector<std::atomic<int>> hits(kOuter * kInner);
        edgeist::parallel_for(kOuter, 1U, [&](std::size_t begin, std::size_t end) noexcept {
            for (std::size_t o = begin; o < end; ++o) {
                edgeist::parallel_for(kInner, 1U, [&](std::size_t inner_begin, std::size_t inner_end) noexcept {
                    for (std::size_t i = inner_begin; i < inner_end; ++i) {
                        hits[o * kInner + i].fetch_add(1);
                    }
                });
            }
        });
        for (const auto& hit : hits) {
            EXPECT_EQ(hit.load(), 1);
        }
    }
}

// --- The users of parallel_for(): the same bits with and without an executor ---------------------

// Runs `compute` without an executor and with each of the two, and compares the bits.
template <typename Compute>
void expect_same_bits_on_every_executor(const std::string& what, Compute compute)
{
    const std::vector<float> alone = compute();
    ReversedExecutor reversed;
    ThreadExecutor threads;
    for (ParallelExecutor* executor : { static_cast<ParallelExecutor*>(&reversed), static_cast<ParallelExecutor*>(&threads) }) {
        const Installed installed(executor);
        expect_same_floats(compute(), alone, what + (executor == &reversed ? ", reversed" : ", two threads"));
    }
}

auto floats_of(const Tensor& tensor) -> std::vector<float>
{
    std::vector<float> values(tensor.elements);
    for (std::size_t i = 0; i < tensor.elements; ++i) {
        EXPECT_OK(edgeist::read_typed_value(tensor.view(), i, values[i]));
    }
    return values;
}

void test_matrix_kernels_give_the_same_bits()
{
    Rng rng(5);
    constexpr std::size_t kRows = 37;
    constexpr std::size_t kCols = 53;
    for (const auto weight_type : { NumericDataType::Float32, NumericDataType::Float16, NumericDataType::Int8 }) {
        const Tensor weights(rng, weight_type, kRows * kCols);
        const Tensor bias(rng, NumericDataType::Float32, kRows);
        const Tensor typed_x(rng, weight_type, kCols);
        const auto x = random_floats(rng, kCols);
        const auto g = random_floats(rng, kRows);
        const auto start = random_floats(rng, kCols);
        const std::string type = type_name(weight_type);
        expect_same_bits_on_every_executor("matvec " + type, [&] {
            std::vector<float> y(kRows);
            EXPECT_OK(kernels::matvec(weights.view(), bias.view(), ConstSpan<float>(x), Span<float>(y), kRows, kCols));
            return y;
        });
        expect_same_bits_on_every_executor("matvec typed vector " + type, [&] {
            std::vector<float> y(kRows);
            EXPECT_OK(kernels::matvec(weights.view(), bias.view(), typed_x.view(), Span<float>(y), kRows, kCols));
            return y;
        });
        expect_same_bits_on_every_executor("matvec_transposed " + type, [&] {
            std::vector<float> out = start;
            EXPECT_OK(kernels::matvec_transposed(weights.view(), ConstSpan<float>(g), Span<float>(out), kRows, kCols, true));
            return out;
        });
        expect_same_bits_on_every_executor("rank1_accumulate " + type, [&] {
            std::vector<float> gradient(kRows * kCols, 0.25F);
            EXPECT_OK(kernels::rank1_accumulate(ConstSpan<float>(g), typed_x.view(), Span<float>(gradient), kRows, kCols));
            return gradient;
        });
    }
}

void test_linear_int8_gives_the_same_bits()
{
    Rng rng(6);
    constexpr std::uint32_t kIn = 61;
    constexpr std::uint32_t kOut = 29;
    const Tensor input(rng, NumericDataType::Int8, kIn);
    const Tensor weights(rng, NumericDataType::Int8, static_cast<std::size_t>(kIn) * kOut);
    const Tensor bias(rng, NumericDataType::Float32, kOut);
    expect_same_bits_on_every_executor("Linear int8", [&] {
        Tensor output(rng, NumericDataType::Int8, kOut);
        output.scale = 0.05F;
        EXPECT_OK(edgeist::layers::LinearLayer::forward(input.view(), weights.view(), bias.view(), output.mutable_view(), kIn, kOut,
            edgeist::ActivationKind::ReLU));
        return floats_of(output);
    });
}

void test_conv2d_forward_gives_the_same_bits()
{
    struct Case {
        const char* name;
        edgeist::layers::Conv2DParams p;
    };
    // channels_in, channels_out, input_h, input_w, output_h, output_w, kernel_h, kernel_w, pad_h,
    // pad_w, stride_h, stride_w, dilation_h, dilation_w, groups, activation
    const Case cases[] = {
        { "generic, two groups", { 4, 6, 9, 7, 5, 4, 3, 3, 1, 1, 2, 2, 1, 1, 2, edgeist::ActivationKind::ReLU6 } },
        { "depthwise, multiplier 2", { 5, 10, 8, 8, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 5, edgeist::ActivationKind::None } },
        { "pointwise", { 6, 7, 5, 5, 5, 5, 1, 1, 0, 0, 1, 1, 1, 1, 1, edgeist::ActivationKind::Sigmoid } },
    };
    Rng rng(7);
    for (const Case& c : cases) {
        const auto& p = c.p;
        const std::size_t in_elements = static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w;
        const std::size_t out_elements = static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w;
        const std::size_t w_elements = static_cast<std::size_t>(p.channels_out) * (p.channels_in / p.groups) * p.kernel_h * p.kernel_w;
        for (const auto type : { NumericDataType::Float32, NumericDataType::Float16, NumericDataType::Int8 }) {
            const Tensor input(rng, type, in_elements);
            const Tensor weights(rng, type, w_elements);
            const Tensor bias(rng, NumericDataType::Float32, p.channels_out);
            const auto output_type = rng.chance(25) ? NumericDataType::Float32 : type; // sometimes mixed: the generic float path
            expect_same_bits_on_every_executor(std::string("Conv2d ") + c.name + ", " + type_name(type) + " to " + type_name(output_type), [&] {
                Tensor output(rng, output_type, out_elements);
                if (output_type == NumericDataType::Int8) {
                    output.scale = 0.03F;
                }
                EXPECT_OK(edgeist::layers::Conv2DLayer::forward(input.view(), weights.view(), bias.view(), output.mutable_view(), p));
                return floats_of(output);
            });
        }
    }
}

void test_optimizers_give_the_same_bits()
{
    Rng rng(8);
    const auto start = random_floats(rng, 1500);
    const auto gradients = random_floats(rng, 1500);
    expect_same_bits_on_every_executor("SGD", [&] {
        auto parameters = start;
        EXPECT_OK(edgeist::apply_sgd(Span<float>(parameters), ConstSpan<float>(gradients), 0.05F, 0.5F));
        return parameters;
    });
    expect_same_bits_on_every_executor("Momentum", [&] {
        auto parameters = start;
        std::vector<float> velocity(start.size(), 0.125F);
        EXPECT_OK(edgeist::apply_momentum(Span<float>(parameters), ConstSpan<float>(gradients), Span<float>(velocity), 0.05F, 0.9F, 1.0F));
        parameters.insert(parameters.end(), velocity.begin(), velocity.end());
        return parameters;
    });
    expect_same_bits_on_every_executor("Adam", [&] {
        auto parameters = start;
        std::vector<float> m(start.size(), 0.01F);
        std::vector<float> v(start.size(), 0.02F);
        EXPECT_OK(edgeist::apply_adam(Span<float>(parameters), ConstSpan<float>(gradients), Span<float>(m), Span<float>(v), 0.001F, 0.9F, 0.999F,
            1e-8F, 3U, 1.0F));
        parameters.insert(parameters.end(), m.begin(), m.end());
        parameters.insert(parameters.end(), v.begin(), v.end());
        return parameters;
    });
}

} // namespace

int main()
{
    RUN_TEST(test_without_an_executor_the_body_runs_once);
    RUN_TEST(test_which_loops_are_split);
    RUN_TEST(test_chunks_cover_every_item_once);
    RUN_TEST(test_two_threads_under_load);
    RUN_TEST(test_the_helper_takes_part);
    RUN_TEST(test_parallel_for_inside_a_body);
    RUN_TEST(test_matrix_kernels_give_the_same_bits);
    RUN_TEST(test_linear_int8_gives_the_same_bits);
    RUN_TEST(test_conv2d_forward_gives_the_same_bits);
    RUN_TEST(test_optimizers_give_the_same_bits);
    return testsupport::finish("Edgeist parallel_for");
}
