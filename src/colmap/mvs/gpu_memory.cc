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
#include <utility>
#include <vector>

namespace colmap {
namespace mvs {
namespace {

// Part of the free device memory that problems may use. The rest is for the
// padding of the textures and the local memory of the kernels.
constexpr double kUsableMemoryRatio = 0.9;

constexpr int kMaxFastDevices = 64;

// The blocks of one finished problem.
using BlockSet = std::vector<GpuMemoryBlock>;

size_t GetNumBytes(const BlockSet& blocks) {
  size_t num_bytes = 0;
  for (const GpuMemoryBlock& block : blocks) {
    num_bytes += block.num_bytes;
  }
  return num_bytes;
}

struct DeviceState {
  size_t num_reserved_bytes = 0;
  int num_problems = 0;
  // Blocks that no problem uses, oldest first. They stay together, so that a
  // similar problem finds a block for each of its arrays.
  std::vector<BlockSet> idle_block_sets;
  uint64_t next_ticket = 0;
  std::deque<uint64_t> waiting_tickets;
};

struct DeviceStates {
  std::mutex mutex;
  std::condition_variable released;
  std::map<int, DeviceState> states;
  int num_retention_scopes = 0;
  std::array<std::atomic<size_t>, kMaxFastDevices> fast_allocated_bytes{};
  std::mutex extra_alloc_mutex;
  std::map<int, size_t> extra_allocated_bytes;
};

DeviceStates& GetDeviceStates() {
  // Intentionally leaked so thread_local GpuMemoryPool destructors running at
  // process exit can still unregister and update allocation counters safely.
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

void FreeBlocks(const BlockSet& blocks) {
  if (blocks.empty()) {
    return;
  }
  int prev_gpu_index = 0;
  (void)cudaGetDevice(&prev_gpu_index);
  int gpu_index = prev_gpu_index;
  for (const GpuMemoryBlock& block : blocks) {
    if (block.gpu_index != gpu_index) {
      gpu_index = block.gpu_index;
      (void)cudaSetDevice(gpu_index);
    }
    // Errors during destruction would be invisible to callers anyway;
    // explicitly discard the return value so HIP's [[nodiscard]] cudaFree does
    // not warn.
    (void)cudaFree(block.ptr);
    SubAllocatedBytes(block.gpu_index, block.num_bytes);
  }
  if (gpu_index != prev_gpu_index) {
    (void)cudaSetDevice(prev_gpu_index);
  }
}

}  // namespace

GpuMemoryPool::ScopedRetention::ScopedRetention() {
  DeviceStates& devices = GetDeviceStates();
  std::lock_guard<std::mutex> lock(devices.mutex);
  devices.num_retention_scopes += 1;
}

GpuMemoryPool::ScopedRetention::~ScopedRetention() {
  DeviceStates& devices = GetDeviceStates();
  std::lock_guard<std::mutex> lock(devices.mutex);
  devices.num_retention_scopes -= 1;
  if (devices.num_retention_scopes > 0) {
    return;
  }
  for (auto& [_, state] : devices.states) {
    for (const BlockSet& blocks : state.idle_block_sets) {
      FreeBlocks(blocks);
    }
    state.idle_block_sets.clear();
  }
}

GpuMemoryPool& GpuMemoryPool::Get() {
  static thread_local GpuMemoryPool pool;
  return pool;
}

GpuMemoryPool::~GpuMemoryPool() { Clear(); }

void* GpuMemoryPool::Allocate(const size_t num_bytes) {
  if (num_bytes == 0) {
    return nullptr;
  }

  GpuMemoryBlock block{nullptr, num_bytes, 0};
  CUDA_SAFE_CALL(cudaGetDevice(&block.gpu_index));

  // Match exact size on the same device: GpuMat::GetNumBytes() is symmetric
  // under 90-degree rotation, so rotated buffers have identical byte sizes.
  // Allowing larger blocks to satisfy smaller requests lets smaller arrays
  // steal larger blocks and orphan blocks outside the reservation budget.
  const auto it = std::find_if(
      unused_.begin(), unused_.end(), [&block](const GpuMemoryBlock& unused) {
        return unused.gpu_index == block.gpu_index &&
               unused.num_bytes == block.num_bytes;
      });
  if (it != unused_.end()) {
    block = *it;
    unused_.erase(it);
    unused_bytes_ -= block.num_bytes;
  } else {
    if (budget_bytes_ > 0 &&
        used_bytes_ + unused_bytes_ + num_bytes > budget_bytes_) {
      // Stale blocks from a previous differently-sized image no longer fit
      // within this problem's reservation budget; drop them before cudaMalloc.
      Clear();
    }
    CUDA_SAFE_CALL(TryAllocate(
        [&block]() { return cudaMalloc(&block.ptr, block.num_bytes); }));
    AddAllocatedBytes(block.gpu_index, block.num_bytes);
  }
  used_[block.ptr] = block;
  used_bytes_ += block.num_bytes;
  return block.ptr;
}

void GpuMemoryPool::Free(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
  const auto it = used_.find(ptr);
  if (it == used_.end()) {
    (void)cudaFree(ptr);
    return;
  }
  const GpuMemoryBlock block = it->second;
  used_.erase(it);
  used_bytes_ -= block.num_bytes;
  if (keep_) {
    unused_.push_back(block);
    unused_bytes_ += block.num_bytes;
  } else {
    FreeBlocks({block});
  }
}

void GpuMemoryPool::SetKeep(const bool keep) {
  keep_ = keep;
  if (!keep_) {
    Clear();
  }
}

void GpuMemoryPool::Clear() {
  FreeBlocks(unused_);
  unused_.clear();
  unused_bytes_ = 0;
}

bool GpuMemoryPool::ReleaseUnusedBlocks() {
  bool released = !unused_.empty();
  Clear();

  int gpu_index = 0;
  CUDA_SAFE_CALL(cudaGetDevice(&gpu_index));
  DeviceStates& devices = GetDeviceStates();
  std::lock_guard<std::mutex> lock(devices.mutex);
  std::vector<BlockSet>& idle_sets = devices.states[gpu_index].idle_block_sets;
  released = released || !idle_sets.empty();
  for (const BlockSet& blocks : idle_sets) {
    FreeBlocks(blocks);
  }
  idle_sets.clear();
  return released;
}

void GpuMemoryPool::BeginReservation(const bool keep,
                                     const size_t budget_bytes,
                                     std::vector<GpuMemoryBlock> blocks) {
  Clear();
  keep_ = keep;
  budget_bytes_ = budget_bytes;
  unused_ = std::move(blocks);
  unused_bytes_ = GetNumBytes(unused_);
}

std::vector<GpuMemoryBlock> GpuMemoryPool::EndReservation() {
  keep_ = false;
  budget_bytes_ = 0;
  unused_bytes_ = 0;
  return std::exchange(unused_, {});
}

GpuMemoryReservation::GpuMemoryReservation(const int gpu_index,
                                           const size_t num_pool_bytes,
                                           const size_t num_texture_bytes)
    : gpu_index_(gpu_index), num_bytes_(num_pool_bytes + num_texture_bytes) {
  DeviceStates& devices = GetDeviceStates();
  std::unique_lock<std::mutex> lock(devices.mutex);
  DeviceState& state = devices.states[gpu_index_];
  std::vector<BlockSet>& idle_sets = state.idle_block_sets;

  // The largest and then newest set of idle blocks that the problem can take
  // over without exceeding its own share.
  auto find_reusable_set = [&]() {
    auto best = idle_sets.end();
    size_t num_best_bytes = 0;
    for (auto it = idle_sets.begin(); it != idle_sets.end(); ++it) {
      const size_t num_set_bytes = GetNumBytes(*it);
      if (num_set_bytes <= num_pool_bytes && num_set_bytes >= num_best_bytes) {
        best = it;
        num_best_bytes = num_set_bytes;
      }
    }
    return best;
  };

  // Returns the oldest idle blocks to the device as long as the problem only
  // fits without them. This keeps the lock, although cudaFree waits for the
  // work of the other threads, so that nobody else counts on the memory yet.
  auto make_fit = [&]() -> bool {
    while (true) {
      const auto reusable = find_reusable_set();
      const size_t num_reusable_bytes =
          reusable != idle_sets.end() ? GetNumBytes(*reusable) : 0;
      size_t num_idle_bytes = 0;
      for (const BlockSet& blocks : idle_sets) {
        num_idle_bytes += GetNumBytes(blocks);
      }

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

      const size_t num_needed_bytes = state.num_reserved_bytes + num_bytes_;
      if (num_needed_bytes > num_usable_total_bytes) {
        return false;
      }
      // The first condition covers problems that have not allocated everything
      // yet, the second one other programs that use the same device.
      if (num_needed_bytes + num_idle_bytes - num_reusable_bytes <=
              num_usable_total_bytes &&
          num_bytes_ - num_reusable_bytes <= num_usable_free_bytes) {
        return true;
      }

      auto oldest = idle_sets.begin();
      if (oldest != idle_sets.end() && oldest == reusable) {
        ++oldest;
      }
      if (oldest == idle_sets.end()) {
        return false;
      }
      FreeBlocks(*oldest);
      idle_sets.erase(oldest);
    }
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
      fits = make_fit();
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
  BlockSet blocks;
  if (fits) {
    const auto reusable = find_reusable_set();
    if (reusable != idle_sets.end()) {
      blocks = std::move(*reusable);
      idle_sets.erase(reusable);
    }
  } else {
    for (const BlockSet& idle_blocks : idle_sets) {
      FreeBlocks(idle_blocks);
    }
    idle_sets.clear();
  }
  const bool notify_next = !state.waiting_tickets.empty();
  lock.unlock();
  if (notify_next) {
    devices.released.notify_all();
  }
  GpuMemoryPool::Get().BeginReservation(
      fits, fits ? num_pool_bytes : 0, std::move(blocks));
}

GpuMemoryReservation::~GpuMemoryReservation() {
  BlockSet blocks = GpuMemoryPool::Get().EndReservation();
  // The next problem may use the blocks on the stream of another thread.
  const bool reusable =
      !blocks.empty() && cudaStreamSynchronize(nullptr) == cudaSuccess;

  DeviceStates& devices = GetDeviceStates();
  std::unique_lock<std::mutex> lock(devices.mutex);
  DeviceState& state = devices.states[gpu_index_];
  if (reusable && devices.num_retention_scopes > 0) {
    state.idle_block_sets.push_back(std::move(blocks));
  } else {
    lock.unlock();
    FreeBlocks(blocks);
    lock.lock();
  }
  state.num_reserved_bytes -= num_bytes_;
  state.num_problems -= 1;
  lock.unlock();
  devices.released.notify_all();
}

}  // namespace mvs
}  // namespace colmap
