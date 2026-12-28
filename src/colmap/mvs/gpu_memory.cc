// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/gpu_memory.h"

#include "colmap/util/logging.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>

namespace colmap {
namespace mvs {
namespace {

// Part of the free device memory that problems may use. The rest is for the
// padding of the textures and the local memory of the kernels.
constexpr double kUsableMemoryRatio = 0.9;

constexpr int kMaxFastDevices = 64;

struct DeviceState {
  size_t num_reserved_bytes = 0;
  int num_problems = 0;
  uint64_t next_ticket = 0;
  std::deque<uint64_t> waiting_tickets;
};

struct DeviceStates {
  std::mutex mutex;
  std::condition_variable released;
  std::map<int, DeviceState> states;
  std::array<std::atomic<size_t>, kMaxFastDevices> fast_allocated_bytes{};
  std::mutex extra_alloc_mutex;
  std::map<int, size_t> extra_allocated_bytes;
};

DeviceStates& GetDeviceStates() {
  // Intentionally leaked so thread_local GpuMemoryPool destructors running at
  // process exit can still update per-device allocation counters safely.
  static auto* device_states = new DeviceStates();
  return *device_states;
}

void AddAllocatedBytes(const int gpu_index, const size_t num_bytes) {
  DeviceStates& devices = GetDeviceStates();
  if (gpu_index >= 0 && gpu_index < kMaxFastDevices) {
    devices.fast_allocated_bytes[gpu_index].fetch_add(
        num_bytes, std::memory_order_relaxed);
    return;
  }
  std::lock_guard<std::mutex> lock(devices.extra_alloc_mutex);
  devices.extra_allocated_bytes[gpu_index] += num_bytes;
}

void SubAllocatedBytes(const int gpu_index, const size_t num_bytes) {
  DeviceStates& devices = GetDeviceStates();
  if (gpu_index >= 0 && gpu_index < kMaxFastDevices) {
    auto& counter = devices.fast_allocated_bytes[gpu_index];
    size_t current = counter.load(std::memory_order_relaxed);
    while (true) {
      const size_t next = current >= num_bytes ? current - num_bytes : 0;
      if (counter.compare_exchange_weak(
              current, next, std::memory_order_relaxed)) {
        return;
      }
    }
  }
  std::lock_guard<std::mutex> lock(devices.extra_alloc_mutex);
  size_t& allocated = devices.extra_allocated_bytes[gpu_index];
  allocated = allocated >= num_bytes ? allocated - num_bytes : 0;
}

size_t GetAllocatedBytes(const int gpu_index) {
  DeviceStates& devices = GetDeviceStates();
  if (gpu_index >= 0 && gpu_index < kMaxFastDevices) {
    return devices.fast_allocated_bytes[gpu_index].load(
        std::memory_order_relaxed);
  }
  std::lock_guard<std::mutex> lock(devices.extra_alloc_mutex);
  const auto it = devices.extra_allocated_bytes.find(gpu_index);
  return it != devices.extra_allocated_bytes.end() ? it->second : 0;
}

}  // namespace

GpuMemoryPool& GpuMemoryPool::Get() {
  static thread_local GpuMemoryPool pool;
  return pool;
}

GpuMemoryPool::~GpuMemoryPool() { Clear(); }

void* GpuMemoryPool::Allocate(const size_t num_bytes) {
  if (num_bytes == 0) {
    return nullptr;
  }

  int gpu_index = 0;
  CUDA_SAFE_CALL(cudaGetDevice(&gpu_index));

  // Match exact size on the same device: GpuMat::GetNumBytes() is symmetric
  // under 90-degree rotation, so rotated buffers have identical byte sizes.
  // Allowing larger blocks to satisfy smaller requests lets smaller arrays
  // steal larger blocks and orphan blocks outside the reservation budget.
  auto match = unused_.end();
  for (auto it = unused_.begin(); it != unused_.end(); ++it) {
    if (it->gpu_index == gpu_index && it->num_bytes == num_bytes) {
      match = it;
      break;
    }
  }

  Block block{nullptr, num_bytes, gpu_index};
  if (match != unused_.end()) {
    block = *match;
    unused_.erase(match);
  } else {
    CUDA_SAFE_CALL(TryAllocate([&block]() {
      return cudaMalloc(&block.ptr, block.num_bytes);
    }));
    AddAllocatedBytes(gpu_index, block.num_bytes);
  }
  used_[block.ptr] = {block.num_bytes, block.gpu_index};
  return block.ptr;
}

void GpuMemoryPool::Free(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
  const auto it = used_.find(ptr);
  if (it != used_.end()) {
    const UsedBlock info = it->second;
    used_.erase(it);
    if (keep_) {
      unused_.push_back({ptr, info.num_bytes, info.gpu_index});
      return;
    }
    // Errors during destruction would be invisible to callers anyway;
    // explicitly discard the return value so HIP's [[nodiscard]] cudaFree does
    // not warn.
    (void)cudaFree(ptr);
    SubAllocatedBytes(info.gpu_index, info.num_bytes);
    return;
  }
  (void)cudaFree(ptr);
}

void GpuMemoryPool::SetKeep(const bool keep) {
  keep_ = keep;
  if (!keep_) {
    Clear();
  }
}

void GpuMemoryPool::Clear() {
  for (const Block& block : unused_) {
    (void)cudaFree(block.ptr);
    SubAllocatedBytes(block.gpu_index, block.num_bytes);
  }
  unused_.clear();
}

GpuMemoryReservation::GpuMemoryReservation(const int gpu_index,
                                           const size_t num_bytes)
    : gpu_index_(gpu_index), num_bytes_(num_bytes) {
  DeviceStates& devices = GetDeviceStates();
  std::unique_lock<std::mutex> lock(devices.mutex);
  DeviceState& state = devices.states[gpu_index_];

  auto check_fits = [&]() {
    size_t num_free_bytes = 0;
    size_t num_total_bytes = 0;
    CUDA_SAFE_CALL(cudaMemGetInfo(&num_free_bytes, &num_total_bytes));
    const size_t num_usable_free_bytes =
        static_cast<size_t>(kUsableMemoryRatio * num_free_bytes);
    // Recompute total usable memory dynamically so memory freed by other
    // processes becomes available without waiting for all workers to drain.
    const size_t num_available_bytes = std::min(
        num_total_bytes, num_free_bytes + GetAllocatedBytes(gpu_index_));
    const size_t num_usable_total_bytes =
        static_cast<size_t>(kUsableMemoryRatio * num_available_bytes);
    // The first condition covers problems that have not allocated everything
    // yet, the second one other programs that use the same device.
    return state.num_reserved_bytes + num_bytes_ <= num_usable_total_bytes &&
           num_bytes_ <= num_usable_free_bytes;
  };

  struct TicketGuard {
    std::deque<uint64_t>& queue;
    std::condition_variable& cv;
    uint64_t ticket = 0;
    bool active = false;
    ~TicketGuard() {
      if (active) {
        queue.erase(std::remove(queue.begin(), queue.end(), ticket),
                    queue.end());
        cv.notify_all();
      }
    }
  } guard{state.waiting_tickets, devices.released};

  bool fits = false;
  bool queued = false;
  uint64_t ticket = 0;
  while (true) {
    const bool is_turn = !queued ? state.waiting_tickets.empty()
                                 : (!state.waiting_tickets.empty() &&
                                    state.waiting_tickets.front() == ticket);
    if (is_turn) {
      fits = check_fits();
      if (fits || state.num_problems == 0) {
        break;
      }
    }
    if (!queued) {
      queued = true;
      ticket = state.next_ticket++;
      state.waiting_tickets.push_back(ticket);
      guard.ticket = ticket;
      guard.active = true;
      LOG(INFO) << "Waiting for " << (num_bytes_ >> 20)
                << " MB of GPU memory, in use by " << state.num_problems
                << " other problem(s)";
    }
    devices.released.wait(lock);
  }

  if (queued) {
    state.waiting_tickets.pop_front();
    guard.active = false;
  }
  state.num_reserved_bytes += num_bytes_;
  state.num_problems += 1;
  const bool notify_next = !state.waiting_tickets.empty();
  lock.unlock();
  if (notify_next) {
    devices.released.notify_all();
  }
  GpuMemoryPool::Get().SetKeep(fits);
}

GpuMemoryReservation::~GpuMemoryReservation() {
  GpuMemoryPool::Get().SetKeep(false);
  DeviceStates& devices = GetDeviceStates();
  {
    std::lock_guard<std::mutex> lock(devices.mutex);
    DeviceState& state = devices.states[gpu_index_];
    state.num_reserved_bytes -= num_bytes_;
    state.num_problems -= 1;
  }
  devices.released.notify_all();
}

}  // namespace mvs
}  // namespace colmap
