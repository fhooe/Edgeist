// Every float32 argument of the runtime's elementary functions (edgeist/runtime/math.hpp)
// against the float64 functions of the C library: the largest error in ulps and the share of
// results that are not the correctly rounded float. Not a test (it takes a minute or two on
// eight cores); doc/testing.md, section 7, has the results.
//
//   cmake --build build/host-release --target edgeist_math_exhaustive
//   build/host-release/tests/edgeist_math_exhaustive [exp|log|log1p|tanh]
#include "edgeist/runtime/float_bits.hpp"
#include "edgeist/runtime/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace {

auto ulp_at(double v) -> double
{
    v = std::fabs(v);
    if (v < 0x1p-126) {
        return 0x1p-149;
    }
    int exponent = 0;
    (void)std::frexp(v, &exponent);
    return std::ldexp(1.0, exponent - 24);
}

struct Result {
    double worst = 0.0;
    float worst_x = 0.0F;
    std::uint64_t count = 0;
    std::uint64_t misrounded = 0;
};

void run(const char* name, std::uint32_t first, std::uint32_t last, const std::function<float(float)>& ours,
    const std::function<double(double)>& reference)
{
    const unsigned threads = std::max(1U, std::thread::hardware_concurrency());
    std::vector<Result> parts(threads);
    std::vector<std::thread> pool;
    const std::uint64_t total = static_cast<std::uint64_t>(last) - first + 1U;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            Result& r = parts[t];
            for (std::uint64_t i = first + total * t / threads; i < first + total * (t + 1U) / threads; ++i) {
                const float x = edgeist::bits_to_float(static_cast<std::uint32_t>(i));
                const double exact = reference(static_cast<double>(x));
                if (!std::isfinite(exact)) {
                    continue;
                }
                const float y = ours(x);
                const double error = std::fabs(static_cast<double>(y) - exact) / ulp_at(exact);
                ++r.count;
                if (error > r.worst) {
                    r.worst = error;
                    r.worst_x = x;
                }
                r.misrounded += y != static_cast<float>(exact) ? 1U : 0U;
            }
        });
    }
    for (auto& thread : pool) {
        thread.join();
    }
    Result all;
    for (const auto& part : parts) {
        if (part.worst > all.worst) {
            all.worst = part.worst;
            all.worst_x = part.worst_x;
        }
        all.count += part.count;
        all.misrounded += part.misrounded;
    }
    std::printf("%-24s %11llu arguments  at most %.4f ulp (at %a)  not correctly rounded %.3f %%\n", name,
        static_cast<unsigned long long>(all.count), all.worst, static_cast<double>(all.worst_x),
        100.0 * static_cast<double>(all.misrounded) / static_cast<double>(all.count));
}

} // namespace

int main(int argc, char** argv)
{
    namespace em = edgeist::math;
    const std::string which = argc > 1 ? argv[1] : "all";
    const auto all = which == "all";
    if (all || which == "exp") {
        run("exp [0, 88.72]", 0x00000000U, 0x42B17217U, em::exp, [](double x) { return std::exp(x); });
        run("exp [-87.34, -0]", 0x80000000U, 0xC2AEAC4FU, em::exp, [](double x) { return std::exp(x); });
        run("exp subnormal results", 0xC2AEAC50U, 0xC2CFF1B4U, em::exp, [](double x) { return std::exp(x); });
    }
    if (all || which == "log") {
        run("log x > 0", 0x00000001U, 0x7F7FFFFFU, em::log, [](double x) { return std::log(x); });
    }
    if (all || which == "log1p") {
        run("log1p (-1, 0]", 0x80000000U, 0xBF7FFFFFU, em::log1p, [](double x) { return std::log1p(x); });
        run("log1p x > 0", 0x00000001U, 0x7F7FFFFFU, em::log1p, [](double x) { return std::log1p(x); });
    }
    if (all || which == "tanh") {
        run("tanh [0, 0.55)", 0x00000000U, 0x3F0CCCCCU, em::tanh, [](double x) { return std::tanh(x); });
        run("tanh [0.55, 9.01)", 0x3F0CCCCDU, 0x41102CB3U, em::tanh, [](double x) { return std::tanh(x); });
        run("tanh [9.01, max]", 0x41102CB4U, 0x7F7FFFFFU, em::tanh, [](double x) { return std::tanh(x); });
    }
    return 0;
}
