// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/cudacc.h"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace colmap {
namespace mvs {

struct GpuMemoryBlock {
  void* ptr;
  size_t num_bytes;
  int gpu_index;
};

// Device memory of the calling host thread.
//
// cudaFree waits for the streams of all host threads that use the device.
// Workers that share a GPU and free memory after every sweep therefore run one
// after the other. While the pool keeps memory, freed blocks are reused by the
// same thread instead. This is safe without synchronization, because each
// thread issues its work to a single, ordered stream.
//
// Between two problems, a thread owns no unused memory. Its blocks go to a list
// that all threads of the device share, and the next problem takes them over.
//
// By default, nothing is kept and the pool allocates and frees immediately.
class GpuMemoryPool {
 public:
  // While at least one ScopedRetention is alive (e.g. during
  // PatchMatchController::Run), the blocks of a finished problem stay allocated
  // for the next problem on the same device, unless the memory is needed
  // otherwise. They are freed when the last scope exits.
  class ScopedRetention {
   public:
    ScopedRetention();
    ~ScopedRetention();

    ScopedRetention(const ScopedRetention&) = delete;
    ScopedRetention& operator=(const ScopedRetention&) = delete;
  };

  static GpuMemoryPool& Get();

  GpuMemoryPool() = default;
  ~GpuMemoryPool();

  GpuMemoryPool(const GpuMemoryPool&) = delete;
  GpuMemoryPool& operator=(const GpuMemoryPool&) = delete;

  void* Allocate(size_t num_bytes);
  void Free(void* ptr);

  void SetKeep(bool keep);

  // Return all unused blocks of this thread to the device.
  void Clear();

  // Call the given allocation function. If the device is out of memory, return
  // the unused blocks to the device and try once more.
  template <typename AllocFunc>
  cudaError_t TryAllocate(const AllocFunc& alloc) {
    cudaError_t error = alloc();
    if (error == cudaErrorMemoryAllocation && ReleaseUnusedBlocks()) {
      // Clear the thread-local sticky error before retrying so a later
      // CUDA_CHECK() does not report the recovered allocation failure.
      (void)cudaGetLastError();
      error = alloc();
    }
    return error;
  }

 private:
  friend class GpuMemoryReservation;

  // Return the unused blocks of this thread and those that no problem uses to
  // the device. Returns false if there were none.
  bool ReleaseUnusedBlocks();

  void BeginReservation(bool keep,
                        size_t budget_bytes,
                        std::vector<GpuMemoryBlock> blocks);
  std::vector<GpuMemoryBlock> EndReservation();

  bool keep_ = false;
  size_t used_bytes_ = 0;
  size_t unused_bytes_ = 0;
  size_t budget_bytes_ = 0;
  std::vector<GpuMemoryBlock> unused_;
  std::unordered_map<void*, GpuMemoryBlock> used_;
};

// Share of the device memory for one problem, held while it is processed.
//
// The constructor waits until the memory fits next to the problems of the other
// workers on the same device and the blocks that are kept for later problems. A
// problem that is alone on the device always starts. If it does not fit even
// then, the thread does not keep any memory, so that it needs no more than
// without the pool.
class GpuMemoryReservation {
 public:
  // Only the first part of the memory is allocated through the pool. Textures
  // are not, but have to fit as well.
  GpuMemoryReservation(int gpu_index,
                       size_t num_pool_bytes,
                       size_t num_texture_bytes = 0);
  ~GpuMemoryReservation();

  GpuMemoryReservation(const GpuMemoryReservation&) = delete;
  GpuMemoryReservation& operator=(const GpuMemoryReservation&) = delete;

 private:
  const int gpu_index_;
  const size_t num_bytes_;
};

}  // namespace mvs
}  // namespace colmap
