// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/cudacc.h"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace colmap {
namespace mvs {

// Device memory of the calling host thread.
//
// cudaFree waits for the streams of all host threads that use the device.
// Workers that share a GPU and free memory after every sweep therefore run one
// after the other. While the pool keeps memory, freed blocks are reused by the
// same thread instead. This is safe without synchronization, because each
// thread issues its work to a single, ordered stream.
//
// By default, nothing is kept and the pool allocates and frees immediately.
class GpuMemoryPool {
 public:
  static GpuMemoryPool& Get();

  ~GpuMemoryPool();

  void* Allocate(size_t num_bytes);
  void Free(void* ptr);

  void SetKeep(bool keep);

  // Return all unused blocks to the device.
  void Clear();

  // Call the given allocation function. If the device is out of memory, return
  // the unused blocks to the device and try once more.
  template <typename AllocFunc>
  cudaError_t TryAllocate(const AllocFunc& alloc) {
    cudaError_t error = alloc();
    if (error == cudaErrorMemoryAllocation && !unused_.empty()) {
      // Clear the thread-local sticky error before retrying so a later
      // CUDA_CHECK() does not report the recovered allocation failure.
      (void)cudaGetLastError();
      Clear();
      error = alloc();
    }
    return error;
  }

 private:
  struct Block {
    void* ptr;
    size_t num_bytes;
    int gpu_index;
  };

  struct UsedBlock {
    size_t num_bytes;
    int gpu_index;
  };

  bool keep_ = false;
  std::vector<Block> unused_;
  std::unordered_map<void*, UsedBlock> used_;
};

// Share of the device memory for one problem, held while it is processed.
//
// The constructor waits until the memory fits next to the problems of the other
// workers on the same device. A problem that is alone on the device always
// starts. If it does not fit even then, the thread does not keep any memory, so
// that it needs no more than without the pool.
class GpuMemoryReservation {
 public:
  GpuMemoryReservation(int gpu_index, size_t num_bytes);
  ~GpuMemoryReservation();

  GpuMemoryReservation(const GpuMemoryReservation&) = delete;
  GpuMemoryReservation& operator=(const GpuMemoryReservation&) = delete;

 private:
  const int gpu_index_;
  const size_t num_bytes_;
};

}  // namespace mvs
}  // namespace colmap
