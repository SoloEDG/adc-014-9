#include "reduce.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>

namespace adc014 {
namespace {
// A worker may hold at most this many finished-but-not-yet-folded values in
// the cancelable path. The uncancelable path always has at least one such
// value in flight, so the cancelable peak can never exceed the existing path.
constexpr std::size_t kMaxPending = 1;

// One launch of the cancelable entry point. Workers only ever publish into the
// run they were started for; a later retry creates a fresh run, so a work unit
// from a cancelled run can never append to the new task.
struct Run {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::pair<std::size_t, double>> ready;
    std::size_t settled_workers = 0;
    std::size_t peak_pending = 0;
    bool cancelled = false;
    bool closed = false;
};
}  // namespace

struct ParallelTask::State {
    std::mutex mutex;
    std::condition_variable changed;
    std::shared_ptr<Run> current;
    std::size_t outstanding_workers = 0;
    std::size_t active_launches = 0;
    std::size_t launches_completed = 0;
    std::size_t owners = 0;
    bool cancelled = false;
};

struct ParallelTaskAccess {
    static std::shared_ptr<ParallelTask::State>& get(ParallelTask& task) {
        return task.state_;
    }
    static const std::shared_ptr<ParallelTask::State>& get(const ParallelTask& task) {
        return task.state_;
    }
};

namespace {
void wait_for_idle(ParallelTask::State& state) {
    std::unique_lock<std::mutex> lock(state.mutex);
    state.changed.wait(lock, [&] {
        return state.outstanding_workers == 0 && state.active_launches == 0;
    });
}

void cancel_run(const std::shared_ptr<Run>& run) {
    if (!run) return;
    {
        std::lock_guard<std::mutex> lock(run->mutex);
        run->cancelled = true;
        run->closed = true;
    }
    run->changed.notify_all();
}

void release_owner(const std::shared_ptr<ParallelTask::State>& state) {
    if (!state) return;
    std::shared_ptr<Run> current;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (--state->owners != 0) return;
        current = state->current;
    }
    cancel_run(current);
    wait_for_idle(*state);
}
}  // namespace

ParallelTask::ParallelTask() : state_(std::make_shared<State>()) {
    state_->owners = 1;
}

ParallelTask::~ParallelTask() {
    release_owner(state_);
}

ParallelTask::ParallelTask(const ParallelTask& other) : state_(other.state_) {
    if (state_) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        ++state_->owners;
    }
}

ParallelTask& ParallelTask::operator=(const ParallelTask& other) {
    if (this == &other) return *this;
    release_owner(state_);
    state_ = other.state_;
    if (state_) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        ++state_->owners;
    }
    return *this;
}

ParallelTask::ParallelTask(ParallelTask&& other) noexcept
    : state_(std::move(other.state_)) {}

ParallelTask& ParallelTask::operator=(ParallelTask&& other) noexcept {
    if (this == &other) return *this;
    release_owner(state_);
    state_ = std::move(other.state_);
    return *this;
}

void ParallelTask::cancel() {
    if (!state_) return;
    std::shared_ptr<Run> current;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->cancelled = true;
        current = state_->current;
    }
    cancel_run(current);
}

bool ParallelTask::cancelled() const {
    if (!state_) return false;
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->cancelled;
}

void wait_settled(const ParallelTask& task) {
    const auto& state = ParallelTaskAccess::get(task);
    if (!state) return;
    std::unique_lock<std::mutex> lock(state->mutex);
    // A launch counts as settled only after its folding finishes, even though
    // its workers are joined before the loop exits.
    const auto done = state->launches_completed;
    state->changed.wait(lock, [&] {
        return state->outstanding_workers == 0 &&
               state->active_launches == 0 &&
               state->launches_completed == done;
    });
}

void wait_started(const ParallelTask& task) {
    const auto& state = ParallelTaskAccess::get(task);
    if (!state) return;
    std::unique_lock<std::mutex> lock(state->mutex);
    const auto pending = state->launches_completed + state->active_launches;
    state->changed.wait(lock, [&] {
        return state->active_launches > 0 ||
               state->launches_completed > pending;
    });
}

ParallelResult parallel_test_schedule(std::span<const float> data,
                                      std::span<const std::size_t> ends,
                                      std::span<const int> pause_us) {
    if (ends.empty() || ends.size() != pause_us.size() || ends.back() != data.size())
        throw std::invalid_argument("invalid partitions");
    std::size_t start = 0;
    for (std::size_t part = 0; part < ends.size(); ++part) {
        if (ends[part] < start || pause_us[part] < 0)
            throw std::invalid_argument("invalid partition or delay");
        start = ends[part];
    }

    std::mutex mutex;
    std::condition_variable ready;
    std::queue<std::pair<std::size_t, double>> completed;
    std::size_t peak_pending = 0;
    std::vector<std::jthread> workers;
    workers.reserve(ends.size());
    start = 0;
    for (std::size_t part = 0; part < ends.size(); ++part) {
        const auto view = data.subspan(start, ends[part] - start);
        const int delay = pause_us[part];
        workers.emplace_back([&, view, delay, part] {
            const double value = scalar_tail(view);
            std::this_thread::sleep_for(std::chrono::microseconds(delay));
            {
                std::lock_guard<std::mutex> lock(mutex);
                completed.emplace(part, value);
                peak_pending = std::max(peak_pending, completed.size());
            }
            ready.notify_one();
        });
        start = ends[part];
    }
    ParallelResult result{0, {}, 0};
    for (std::size_t i = 0; i < ends.size(); ++i) {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait(lock, [&] { return !completed.empty(); });
        const auto [part, value] = completed.front();
        completed.pop();
        lock.unlock();
        result.sum += value;
        result.completion_order.push_back(part);
    }
    result.peak_pending = peak_pending;
    return result;
}

ParallelResult parallel_unordered(std::span<const float> data,
                                  std::span<const std::size_t> ends) {
    const std::vector<int> no_delay(ends.size(), 0);
    return parallel_test_schedule(data, ends, no_delay);
}

std::optional<ParallelResult> parallel_cancelable(
    ParallelTask& task, std::span<const float> data,
    std::span<const std::size_t> ends, std::span<const int> pause_us,
    std::uint64_t* end_us) {
    if (!ParallelTaskAccess::get(task)) throw std::invalid_argument("task has no state");
    if (ends.empty() || ends.back() != data.size())
        throw std::invalid_argument("invalid partitions");
    if (!pause_us.empty() && pause_us.size() != ends.size())
        throw std::invalid_argument("invalid partition or delay");
    std::size_t start = 0;
    for (std::size_t part = 0; part < ends.size(); ++part) {
        if (ends[part] < start || (!pause_us.empty() && pause_us[part] < 0))
            throw std::invalid_argument("invalid partition or delay");
        start = ends[part];
    }

    auto state = ParallelTaskAccess::get(task);
    auto run = std::make_shared<Run>();
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        // A retry supersedes any run that is still in flight. The old run gets
        // its own cancel flag; it can only write into its own buffer.
        const auto previous = state->current;
        if (previous && previous != run) {
            {
                std::lock_guard<std::mutex> guard(previous->mutex);
                previous->cancelled = true;
                previous->closed = true;
            }
            previous->changed.notify_all();
        }
        state->current = run;
        state->cancelled = false;  // a new launch is a fresh retry
        ++state->active_launches;
        state->outstanding_workers += ends.size();
    }
    state->changed.notify_all();

    const auto started = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(ends.size());
    start = 0;
    try {
        for (std::size_t part = 0; part < ends.size(); ++part) {
            const auto view = data.subspan(start, ends[part] - start);
            const int delay = pause_us.empty() ? 0 : pause_us[part];
            workers.emplace_back([run, state, view, delay, part] {
                const double value = scalar_tail(view);
                bool stop = false;
                if (delay > 0) {
                    // The pause is part of the test fixture, not real work, so
                    // cancellation cuts it short; an uninterrupted run still
                    // measures exactly `delay`.
                    std::unique_lock<std::mutex> lock(run->mutex);
                    run->changed.wait_for(lock, std::chrono::microseconds(delay),
                                          [&] { return run->cancelled || run->closed; });
                    stop = run->cancelled || run->closed;
                }
                if (!stop) {
                    std::unique_lock<std::mutex> lock(run->mutex);
                    run->changed.wait(lock, [&] {
                        return run->cancelled || run->closed ||
                               run->ready.size() < kMaxPending;
                    });
                    if (!run->cancelled && !run->closed) {
                        run->ready.emplace_back(part, value);
                        run->peak_pending = std::max(run->peak_pending, run->ready.size());
                    }
                    ++run->settled_workers;
                }
                run->changed.notify_all();
                {
                    std::lock_guard<std::mutex> lock(state->mutex);
                    --state->outstanding_workers;
                }
                state->changed.notify_all();
            });
            start = ends[part];
        }
    } catch (...) {
        cancel_run(run);
        for (auto& worker : workers) worker.join();
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->outstanding_workers -= ends.size() - workers.size();
            --state->active_launches;
        }
        state->changed.notify_all();
        throw;
    }

    ParallelResult result{0, {}, 0};
    std::size_t folded = 0;
    bool cancelled = false;
    while (folded < ends.size()) {
        std::unique_lock<std::mutex> lock(run->mutex);
        run->changed.wait(lock, [&] {
            return run->cancelled || !run->ready.empty() ||
                   run->settled_workers == ends.size();
        });
        if (run->cancelled) {
            cancelled = true;
            break;
        }
        while (!run->ready.empty()) {
            const auto [part, value] = run->ready.front();
            run->ready.pop_front();
            result.sum += value;
            result.completion_order.push_back(part);
            ++folded;
        }
        if (run->settled_workers == ends.size()) break;
        // Our peak is capped at one; wake publishers now that the slot is free.
        run->changed.notify_all();
    }

    bool was_cancelled = cancelled;
    {
        std::lock_guard<std::mutex> lock(run->mutex);
        if (run->cancelled) was_cancelled = true;
        run->closed = true;
        result.peak_pending = run->peak_pending;
    }
    run->changed.notify_all();
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->current == run) state->current.reset();
        --state->active_launches;
        ++state->launches_completed;
    }
    state->changed.notify_all();
    // Join before returning: no worker may outlive the caller's input buffer,
    // and the result we hand back can never be touched by late work units.
    for (auto& worker : workers) worker.join();
    if (end_us) {
        *end_us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - started)
                .count());
    }
    if (was_cancelled) return std::nullopt;
    return result;
}
}  // namespace adc014
