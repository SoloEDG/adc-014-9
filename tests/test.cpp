#include "reduce.hpp"
#include <cassert>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
double reference_of(std::span<const float> input) {
    return adc014::reference(input);
}

// The cancelable path must agree with the full reference for the same input,
// including empty interior/trailing partitions.
void check_cancelable_matches_reference() {
    for (std::size_t count = 0; count <= 65; ++count) {
        const auto values = adc014::workload(count + 3);
        for (std::size_t offset = 0; offset < 4; ++offset) {
            const std::span<const float> input(values.data() + offset, count);
            const double expected = reference_of(input);
            // A trailing empty partition, an empty interior partition, and a
            // mix that also ends empty.
            const std::vector<std::size_t> ends{0, count / 2, count / 2, count, count};
            adc014::ParallelTask task;
            std::uint64_t elapsed_us = 0;
            const auto result =
                adc014::parallel_cancelable(task, input, ends, {}, &elapsed_us);
            assert(result.has_value());
            assert(result->completion_order.size() == ends.size());
            assert(std::abs(result->sum - expected) <=
                   1e-4 + 1e-5 * std::abs(expected));
            assert(result->peak_pending <= 1);
            // A completed (non-cancelled) launch is settled immediately.
            adc014::wait_settled(task);
        }
    }
    // Degenerate: one empty partition covering the whole input.
    const std::vector<float> empty;
    adc014::ParallelTask task;
    const std::vector<std::size_t> single_empty{0};
    const auto result = adc014::parallel_cancelable(task, empty, single_empty);
    assert(result.has_value() && result->sum == 0.0);
    assert(result->completion_order == std::vector<std::size_t>{0});
    // Validation still rejects malformed partitions.
    bool rejected = false;
    try {
        adc014::parallel_cancelable(task, empty, std::vector<std::size_t>{1});
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    rejected = false;
    try {
        adc014::parallel_cancelable(task, empty, std::vector<std::size_t>{0},
                                    std::vector<int>{0, 0});
    } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}

// Cancel after every worker has started but before any of them can finish.
// The launch must return promptly without publishing a partial result, and a
// retry with the same input must match the full reference exactly.
void check_cancel_then_immediate_retry() {
    const auto values = adc014::workload(4099);
    const double expected = reference_of(values);
    const std::vector<std::size_t> ends{1024, 2048, 3072, values.size()};
    // Workers sleep well past the cancellation point; nothing may be folded.
    const std::vector<int> delays{400000, 400000, 400000, 400000};

    adc014::ParallelTask task;
    std::optional<adc014::ParallelResult> cancelled_result;
    std::uint64_t cancel_us = 0;
    const auto started = std::chrono::steady_clock::now();
    std::thread runner([&] {
        cancelled_result = adc014::parallel_cancelable(task, values, ends, delays);
    });
    adc014::wait_started(task);
    task.cancel();
    runner.join();
    cancel_us = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started)
            .count());
    assert(task.cancelled());
    assert(!cancelled_result.has_value());
    // Cancellation returns long before the slowest partition could finish
    // (the existing path would wait ~400 ms for all of them).
    assert(cancel_us < 200000);

    // Late work units from the cancelled launch must not leak into the retry.
    adc014::wait_settled(task);
    adc014::ParallelTask retry_task;
    std::uint64_t retry_end_us = 0;
    const auto retried =
        adc014::parallel_cancelable(retry_task, values, ends, {}, &retry_end_us);
    assert(retried.has_value());
    assert(retried->completion_order.size() == ends.size());
    assert(std::abs(retried->sum - expected) <= 1e-4 + 1e-5 * std::abs(expected));
    const auto seen = retried->sum;
    // The already-returned result must not be mutated by anything later.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(retried->sum == seen);
}

// Two launches of the same task: the first is cancelled, the second must be
// independent of it (same input, same reference) and must not absorb late
// results from the superseded launch.
void check_superseded_launch_cannot_write() {
    const auto values = adc014::workload(2048);
    const double expected = reference_of(values);
    const std::vector<std::size_t> ends{512, 1024, 1536, 2048};
    adc014::ParallelTask task;

    std::optional<adc014::ParallelResult> first;
    std::thread runner([&] {
        first = adc014::parallel_cancelable(
            task, values, ends, std::vector<int>{100000, 100000, 0, 0});
    });
    adc014::wait_started(task);
    task.cancel();
    runner.join();
    assert(!first.has_value());

    const auto second =
        adc014::parallel_cancelable(task, values, ends, {}, nullptr);
    assert(second.has_value());
    assert(second->completion_order.size() == ends.size());
    assert(std::abs(second->sum - expected) <= 1e-4 + 1e-5 * std::abs(expected));
    // Let any late first-run worker run; it must not touch the second result.
    adc014::wait_settled(task);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    assert(std::abs(second->sum - expected) <= 1e-4 + 1e-5 * std::abs(expected));
}

// A partition that finishes before cancellation may be retained internally,
// but it must never be surfaced as the complete result.
void check_cancelled_never_publishes_partial() {
    const std::vector<float> values{1, 2, 3, 4};
    adc014::ParallelTask task;
    std::optional<adc014::ParallelResult> result;
    const std::vector<std::size_t> ends{1, 2, 4};
    // First partition finishes immediately, the rest are slow.
    std::thread runner([&] {
        result = adc014::parallel_cancelable(
            task, values, ends, std::vector<int>{0, 300000, 300000});
    });
    adc014::wait_started(task);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    task.cancel();
    runner.join();
    assert(!result.has_value());
    adc014::wait_settled(task);
}

// Peak pending results on the cancelable path must not exceed the existing
// parallel path for the same completion pattern.
void check_pending_peak_bound() {
    const auto values = adc014::workload(4096);
    std::vector<std::size_t> ends;
    std::vector<int> delays;
    for (std::size_t part = 1; part <= 8; ++part) {
        ends.push_back(part * 512);
        // Reverse-ish completion: later partitions finish first.
        delays.push_back(static_cast<int>((9 - part) * 5000));
    }
    adc014::ParallelTask task;
    const auto cancelable = adc014::parallel_cancelable(task, values, ends, delays);
    assert(cancelable.has_value());
    const auto existing = adc014::parallel_test_schedule(values, ends, delays);
    auto sorted_order = cancelable->completion_order;
    std::sort(sorted_order.begin(), sorted_order.end());
    std::vector<std::size_t> expected_order(ends.size());
    for (std::size_t i = 0; i < ends.size(); ++i) expected_order[i] = i;
    assert(sorted_order == expected_order);
    assert(cancelable->peak_pending <= existing.peak_pending);
    assert(cancelable->peak_pending <= 1);
    assert(existing.peak_pending >= 1);
}
}  // namespace

int main() {
    for (std::size_t count = 0; count <= 257; ++count) {
        auto values = adc014::workload(count + 3);
        for (std::size_t offset = 0; offset < 4; ++offset) {
            const std::span<const float> input(values.data() + offset, count);
            const double expected = adc014::reference(input);
            const double tolerance = 1e-4 + 1e-5 * std::abs(expected);
            for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
                assert(std::abs(reducer(input) - expected) <= tolerance);
        }
    }
    adc014::guard_check();
    std::vector<float> overflow(12, 0);
    overflow[0] = 2e38f; overflow[4] = 2e38f; overflow[8] = -2e38f;
    std::vector<float> cancellation(12, 0);
    cancellation[0] = 1e8f; cancellation[4] = 1; cancellation[8] = -1e8f;
    for (const auto& values : {overflow, cancellation}) {
        const double expected = adc014::reference(values);
        for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
            assert(std::abs(reducer(values) - expected) <= 1e-4 + 1e-5 * std::abs(expected));
    }
    const std::vector<float> unstable{2e38f, -2e38f, 1.0f};
    const std::vector<std::size_t> ends{1, 2, 3};
    const std::vector<int> ordered_delays{0, 50000, 100000};
    const std::vector<int> reordered_delays{0, 100000, 50000};
    const auto ordered = adc014::parallel_test_schedule(unstable, ends, ordered_delays);
    const auto reordered = adc014::parallel_test_schedule(unstable, ends, reordered_delays);
    assert((ordered.completion_order == std::vector<std::size_t>{0, 1, 2}));
    assert((reordered.completion_order == std::vector<std::size_t>{0, 2, 1}));
    assert(ordered.sum == 1.0 && reordered.sum == 0.0);
    const auto windows = adc014::window_reference(unstable, 2, 1);
    assert(windows.size() == 3);
    assert(windows[0] == adc014::reference(std::span<const float>(unstable).subspan(0, 2)));
    assert(windows[1] == adc014::reference(std::span<const float>(unstable).subspan(1, 2)));
    assert(windows[2] == 1.0);
    const std::vector<adc014::ViewTask> views{{0, 2}, {1, 2}, {3, 0}};
    const auto batch_values = adc014::reduce_many(unstable, views);
    assert(batch_values.size() == 3);
    assert(batch_values[0] == windows[0] && batch_values[1] == windows[1]);
    assert(batch_values[2] == 0.0);
    bool rejected = false;
    try { adc014::parallel_test_schedule(unstable, std::vector<std::size_t>{2, 2},
                                     std::vector<int>{0, 0}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    check_cancelable_matches_reference();
    check_cancel_then_immediate_retry();
    check_superseded_launch_cannot_write();
    check_cancelled_never_publishes_partial();
    check_pending_peak_bound();
    std::cout << "length/alignment matrix and guard-page checks passed\n";
    std::cout << "cancelable parallel reduction checks passed\n";
}
