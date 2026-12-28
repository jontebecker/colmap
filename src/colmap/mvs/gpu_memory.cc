// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/gpu_memory.h"

#include "colmap/util/logging.h"

#include <algorithm>
#include <condition_variable>
#include <map>
#include <mutex>

namespace colmap {
namespace mvs {
namespace {

// Part of the free device memory that problems may use. The rest is for the
// padding of the textures and the local memory of the kernels.
constexpr double kUsableMemoryRatio = 0.9;

// Unused blocks may be this much larger than requested.
constexpr double kMaxBlockSizeRatio = 1.25;

struct DeviceState {
  size_t num_usable_bytes = 0;
  size_t num_reserved_bytes = 0;
  int num_problems = 0;
};

struct DeviceStates {
  std::mutex mutex;
  std::condition_variable released;
  std::map<int, DeviceState> states;
};

DeviceStates& GetDeviceStates() {
  static DeviceStates device_states;
  return device_states;
}

size_t GetNumUsableBytes() {
  size_t num_free_bytes = 0;
  size_t num_total_bytes = 0;
  CUDA_SAFE_CALL(cudaMemGetInfo(&num_free_bytes, &num_total_bytes));
  return static_cast<size_t>(kUsableMemoryRatio * num_free_bytes);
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

  auto best = unused_.end();
  for (auto it = unused_.begin(); it != unused_.end(); ++it) {
    if (it->num_bytes >= num_bytes &&
        it->num_bytes <= kMaxBlockSizeRatio * num_bytes &&
        (best == unused_.end() || it->num_bytes < best->num_bytes)) {
      best = it;
    }
  }

  Block block{nullptr, num_bytes};
  if (best != unused_.end()) {
    block = *best;
    unused_.erase(best);
  } else {
    CUDA_SAFE_CALL(TryAllocate([&block]() {
      return cudaMalloc(&block.ptr, block.num_bytes);
    }));
  }
  used_[block.ptr] = block.num_bytes;
  return block.ptr;
}

void GpuMemoryPool::Free(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
  const auto it = used_.find(ptr);
  if (it != used_.end()) {
    const size_t num_bytes = it->second;
    used_.erase(it);
    if (keep_) {
      unused_.push_back({ptr, num_bytes});
      return;
    }
  }
  // Errors during destruction would be invisible to callers anyway; explicitly
  // discard the return value so HIP's [[nodiscard]] cudaFree does not warn.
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
  }
  unused_.clear();
}

GpuMemoryReservation::GpuMemoryReservation(const int gpu_index,
                                           const size_t num_bytes)
    : gpu_index_(gpu_index), num_bytes_(num_bytes) {
  DeviceStates& devices = GetDeviceStates();
  std::unique_lock<std::mutex> lock(devices.mutex);
  DeviceState& state = devices.states[gpu_index_];

  bool fits = false;
  bool waited = false;
  while (true) {
    const size_t num_usable_bytes = GetNumUsableBytes();
    if (state.num_problems == 0) {
      state.num_usable_bytes = num_usable_bytes;
    }
    // The first condition covers problems that have not allocated everything
    // yet, the second one other programs that use the same device.
    fits = state.num_reserved_bytes + num_bytes_ <= state.num_usable_bytes &&
           num_bytes_ <= num_usable_bytes;
    if (fits || state.num_problems == 0) {
      break;
    }
    if (!waited) {
      waited = true;
      LOG(INFO) << "Waiting for " << (num_bytes_ >> 20)
                << " MB of GPU memory, in use by " << state.num_problems
                << " other problem(s)";
    }
    devices.released.wait(lock);
  }

  state.num_reserved_bytes += num_bytes_;
  state.num_problems += 1;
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
