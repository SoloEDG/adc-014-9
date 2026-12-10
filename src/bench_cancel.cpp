#include "reduce.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
std::uint64_t micros_since(std::chrono::steady_clock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
}
}  // namespace

int main() {
    for (std::size_t count : {4097u, 1u << 20}) {
        const auto values = adc014::workload(count);
        const std::vector<std::size_t> ends{count / 4, count / 2, count * 3 / 4, count};
        const double expected = adc014::reference(values);
        double best_ms = 1e9;
        double max_error = 0;
        std::size_t peak = 0;
        for (int run = 0; run < 9; ++run) {
            const auto start = std::chrono::steady_clock::now();
            const auto result = adc014::parallel_unordered(values, ends);
            const auto stop = std::chrono::steady_clock::now();
            const double error = std::abs(result.sum - expected);
            if (error > 1e-4 + 1e-5 * std::abs(expected))
                throw std::runtime_error("parallel reduction outside tolerance");
            max_error = std::max(max_error, error);
            peak = std::max(peak, result.peak_pending);
            if (run) best_ms = std::min(best_ms,
                std::chrono::duration<double, std::milli>(stop - start).count());
        }
        std::cout << "n=" << count << " workers=4 best_ms=" << best_ms
                  << " max_abs_error=" << max_error << " peak_pending=" << peak << "\n";

        // Each partition pauses 50 ms; the existing entry point waits for all
        // of them, the cancelable one returns as soon as cancel() lands.
        const std::vector<int> pauses{50000, 50000, 50000, 50000};
        const auto wait_start = std::chrono::steady_clock::now();
        const auto waited = adc014::parallel_test_schedule(values, ends, pauses);
        const auto wait_us = micros_since(wait_start);

        adc014::ParallelTask task;
        std::optional<adc014::ParallelResult> cancelled;
        std::uint64_t cancel_us = 0;
        const auto launch_start = std::chrono::steady_clock::now();
        std::thread runner([&] {
            cancelled = adc014::parallel_cancelable(task, values, ends, pauses, &cancel_us);
        });
        adc014::wait_started(task);
        // Let one partition land so cancellation must discard retained work.
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        task.cancel();
        runner.join();
        const auto wall_us = micros_since(launch_start);
        if (cancelled.has_value())
            throw std::runtime_error("cancelled reduction published a result");
        std::cout << "n=" << count << " cancel_us=" << cancel_us
                  << " wall_us=" << wall_us << " all_partitions_us=" << wait_us
                  << " retained_partial=discarded\n";

        adc014::wait_settled(task);

        // Cancelled-then-retried input must match the full reference, and the
        // retry's peak pending results must not exceed the existing path.
        adc014::ParallelTask retry;
        const auto retried = adc014::parallel_cancelable(retry, values, ends);
        if (!retried ||
            std::abs(retried->sum - expected) > 1e-4 + 1e-5 * std::abs(expected))
            throw std::runtime_error("retry after cancel differs from reference");
        if (retried->peak_pending > waited.peak_pending)
            throw std::runtime_error("retry peak pending exceeds existing path");
        std::cout << "n=" << count << " retry error=" << std::abs(retried->sum - expected)
                  << " retry_peak_pending=" << retried->peak_pending
                  << " existing_peak_pending=" << waited.peak_pending << "\n";
    }
}
