#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace adc014 {
struct ParallelResult {
    double sum;
    std::vector<std::size_t> completion_order;
    // Largest number of finished partitions waiting to be folded in. This is
    // the same quantity the uncancelable parallel path reports.
    std::size_t peak_pending = 0;
};
struct ViewTask { std::size_t begin; std::size_t length; };
using Reducer = double (*)(std::span<const float>);
std::vector<float> workload(std::size_t count);
double reference(std::span<const float> data);
double scalar_tail(std::span<const float> data);
double masked_tail(std::span<const float> data);
double segmented_tail(std::span<const float> data);
double vector_prefix(std::span<const float> data, std::size_t& consumed);
void guard_check();
ParallelResult parallel_unordered(std::span<const float> data,
                                  std::span<const std::size_t> ends);
// Deterministic timing fixture for the numerical-order regression test.
ParallelResult parallel_test_schedule(std::span<const float> data,
                                      std::span<const std::size_t> ends,
                                      std::span<const int> pause_us);
std::vector<double> window_reference(std::span<const float> data,
                                     std::size_t width, std::size_t stride);
std::vector<double> reduce_many(std::span<const float> data,
                                std::span<const ViewTask> views);

// A cancelled partition must not contribute a value: partial work is discarded
// and the result is flagged incomplete instead of being published as a full
// reduction. Copies share the cancellation state, so a copy can be handed to
// another thread at any time.
class ParallelTask {
public:
    ParallelTask();
    ~ParallelTask();
    ParallelTask(const ParallelTask&);
    ParallelTask& operator=(const ParallelTask&);
    ParallelTask(ParallelTask&&) noexcept;
    ParallelTask& operator=(ParallelTask&&) noexcept;

    // Requests cancellation. Safe to call repeatedly and from any thread.
    // Partitions that already finished are retained but the result is marked
    // incomplete; they are never presented as the complete reduction.
    void cancel();
    bool cancelled() const;

    struct State;

private:
    explicit ParallelTask(std::shared_ptr<State> state);
    std::shared_ptr<State> state_;
    friend struct ParallelTaskAccess;
};

// Starts one worker unit per partition and folds them in completion order.
// Returns std::nullopt when the task was cancelled; no partial result is
// published, and the result never depends on values delivered after cancel().
// "end_us" (when given) is filled with the time from launch to the moment the
// call returned, i.e. cancel completion latency for the cancellation tests.
std::optional<ParallelResult> parallel_cancelable(
    ParallelTask& task, std::span<const float> data,
    std::span<const std::size_t> ends,
    std::span<const int> pause_us = {}, std::uint64_t* end_us = nullptr);

// Waits for a task launched by another thread (if any) to settle, so tests can
// retry with the same input without racing late work units.
void wait_settled(const ParallelTask& task);

// Waits until a launch has begun; lets a test cancel deterministically after
// workers exist but before any partition can finish.
void wait_started(const ParallelTask& task);
}
