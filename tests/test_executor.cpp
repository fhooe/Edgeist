// Linked into the test programs of the kernels, layers and training (tests/CMakeLists.txt,
// edgeist_add_parallel_runs): installs an executor of parallel_for() for the whole program when
// the environment asks for one, before main() runs.
//
//   EDGEIST_TEST_EXECUTOR=reversed   one thread, the chunks of every loop in reverse order
//   EDGEIST_TEST_EXECUTOR=threads    a second thread, as the second core of an ESP32
//   unset or none                    no executor: every loop in one piece, as on one core
//
// CTest runs each of these programs once in each way; they compare their results with fixed
// references bit for bit, so the split must not change a single bit (edgeist/runtime/parallel.hpp).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "test_executor.hpp"

namespace {

struct ExecutorFromEnvironment {
    ExecutorFromEnvironment()
    {
        const char* which = std::getenv("EDGEIST_TEST_EXECUTOR");
        if (which == nullptr || *which == '\0' || std::strcmp(which, "none") == 0) {
            return;
        }
        if (std::strcmp(which, "reversed") == 0) {
            executor = std::make_unique<testsupport::ReversedExecutor>();
        } else if (std::strcmp(which, "threads") == 0) {
            executor = std::make_unique<testsupport::ThreadExecutor>();
        } else {
            std::fprintf(stderr, "EDGEIST_TEST_EXECUTOR=%s: expected none, reversed or threads\n", which);
            std::exit(2);
        }
        edgeist::set_parallel_executor(executor.get());
        std::fprintf(stderr, "parallel_for: %s executor\n", which);
    }
    ExecutorFromEnvironment(const ExecutorFromEnvironment&) = delete;
    auto operator=(const ExecutorFromEnvironment&) -> ExecutorFromEnvironment& = delete;

    ~ExecutorFromEnvironment()
    {
        edgeist::set_parallel_executor(nullptr);
    }

    std::unique_ptr<edgeist::ParallelExecutor> executor;
};

const ExecutorFromEnvironment g_executor_from_environment;

} // namespace
