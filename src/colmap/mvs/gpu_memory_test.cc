// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/gpu_memory.h"

#include "colmap/mvs/gpu_mat.h"
#include "colmap/util/cuda.h"

#include <chrono>
#include <future>
#include <limits>
#include <memory>
#include <thread>

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

size_t GetNumFreeBytes() {
  size_t num_free_bytes = 0;
  size_t num_total_bytes = 0;
  CUDA_SAFE_CALL(cudaMemGetInfo(&num_free_bytes, &num_total_bytes));
  return num_free_bytes;
}

// The pool only tries again if it could return unused blocks.
bool HasUnusedMemory() {
  int num_calls = 0;
  GpuMemoryPool::Get().TryAllocate([&num_calls]() {
    ++num_calls;
    return cudaErrorMemoryAllocation;
  });
  return num_calls == 2;
}

TEST(GpuMemoryPool, FreesImmediatelyByDefault) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  GpuMemoryPool& pool = GpuMemoryPool::Get();
  pool.Free(pool.Allocate(1 << 20));
  EXPECT_FALSE(HasUnusedMemory());
  EXPECT_EQ(pool.Allocate(0), nullptr);
}

TEST(GpuMemoryPool, ReusesBlocksOfSameSizeOnly) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  GpuMemoryPool& pool = GpuMemoryPool::Get();
  pool.SetKeep(true);
  void* ptr = pool.Allocate(1 << 20);
  pool.Free(ptr);
  void* small_ptr = pool.Allocate(1 << 10);
  EXPECT_NE(small_ptr, ptr);
  void* slightly_smaller_ptr = pool.Allocate((1 << 20) - 1);
  EXPECT_NE(slightly_smaller_ptr, ptr);
  EXPECT_EQ(pool.Allocate(1 << 20), ptr);
  pool.Free(small_ptr);
  pool.Free(slightly_smaller_ptr);
  pool.Free(ptr);
  pool.SetKeep(false);
  EXPECT_FALSE(HasUnusedMemory());
}

TEST(GpuMemoryPool, ReusesBlockForRotatedMat) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  GpuMemoryPool::Get().SetKeep(true);
  const float* ptr = nullptr;
  {
    const GpuMat<float> mat(300, 200, 4);
    ptr = mat.GetPtr();
  }
  {
    const GpuMat<float> rotated_mat(200, 300, 4);
    EXPECT_EQ(rotated_mat.GetPtr(), ptr);
  }
  GpuMemoryPool::Get().SetKeep(false);
}

TEST(GpuMemoryPool, ReturnsUnusedBlocksIfOutOfMemoryAndClearsStickyError) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  GpuMemoryPool& pool = GpuMemoryPool::Get();
  pool.SetKeep(true);
  pool.Free(pool.Allocate(1 << 20));
  int num_calls = 0;
  EXPECT_EQ(pool.TryAllocate([&num_calls]() {
    if (++num_calls == 1) {
      void* impossible = nullptr;
      return cudaMalloc(&impossible, std::numeric_limits<size_t>::max() / 2);
    }
    return cudaSuccess;
  }),
            cudaSuccess);
  EXPECT_EQ(num_calls, 2);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_FALSE(HasUnusedMemory());
  pool.SetKeep(false);
}

TEST(GpuMemoryReservation, WaitsUntilMemoryIsReleased) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  const size_t num_bytes = GetNumFreeBytes() / 100 * 60;
  auto reservation = std::make_unique<GpuMemoryReservation>(0, num_bytes);
  std::future<void> other = std::async(std::launch::async, [num_bytes]() {
    const GpuMemoryReservation other_reservation(0, num_bytes);
  });
  EXPECT_EQ(other.wait_for(std::chrono::milliseconds(300)),
            std::future_status::timeout);
  reservation.reset();
  EXPECT_EQ(other.wait_for(std::chrono::seconds(30)),
            std::future_status::ready);
}

TEST(GpuMemoryReservation, SharesDeviceIfMemoryFits) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  const size_t num_bytes = GetNumFreeBytes() / 100 * 30;
  auto reservation = std::make_unique<GpuMemoryReservation>(0, num_bytes);
  std::future<void> other = std::async(std::launch::async, [num_bytes]() {
    const GpuMemoryReservation other_reservation(0, num_bytes);
  });
  const auto status = other.wait_for(std::chrono::seconds(10));
  reservation.reset();
  EXPECT_EQ(status, std::future_status::ready);
  other.get();
}

TEST(GpuMemoryReservation, LargeWaiterIsNotStarvedBySmallArrival) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  const size_t free_bytes = GetNumFreeBytes();
  const size_t holder_bytes = free_bytes / 100 * 50;
  const size_t large_bytes = free_bytes / 100 * 50;
  const size_t small_bytes = free_bytes / 100 * 20;

  auto holder = std::make_unique<GpuMemoryReservation>(0, holder_bytes);
  std::future<void> large = std::async(std::launch::async, [large_bytes]() {
    const GpuMemoryReservation res(0, large_bytes);
  });
  // Let the large waiter enqueue before the small request arrives.
  EXPECT_EQ(large.wait_for(std::chrono::milliseconds(200)),
            std::future_status::timeout);
  std::future<void> small = std::async(std::launch::async, [small_bytes]() {
    const GpuMemoryReservation res(0, small_bytes);
  });
  EXPECT_EQ(small.wait_for(std::chrono::milliseconds(200)),
            std::future_status::timeout);
  holder.reset();
  EXPECT_EQ(large.wait_for(std::chrono::seconds(30)),
            std::future_status::ready);
  EXPECT_EQ(small.wait_for(std::chrono::seconds(30)),
            std::future_status::ready);
  large.get();
  small.get();
}

TEST(GpuMemoryReservation, KeepsMemoryOnlyIfItFits) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  GpuMemoryPool& pool = GpuMemoryPool::Get();
  {
    const GpuMemoryReservation reservation(0, 1 << 20);
    pool.Free(pool.Allocate(1 << 20));
    EXPECT_TRUE(HasUnusedMemory());
  }
  {
    // Alone on the device, so it starts although it does not fit.
    const GpuMemoryReservation reservation(0, 2 * GetNumFreeBytes());
    pool.Free(pool.Allocate(1 << 20));
    EXPECT_FALSE(HasUnusedMemory());
  }
}

TEST(GpuMemoryReservation, RetainsAndReclaimsBlocksAcrossProblems) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  GpuMemoryPool& pool = GpuMemoryPool::Get();
  void* first_ptr = nullptr;
  {
    const GpuMemoryPool::ScopedRetention retention;
    {
      const GpuMemoryReservation res(0, 16 << 20);
      first_ptr = pool.Allocate(4 << 20);
      pool.Free(first_ptr);
    }
    // Block stays pooled between consecutive problems on the same thread.
    {
      const GpuMemoryReservation res(0, 16 << 20);
      void* second_ptr = pool.Allocate(4 << 20);
      EXPECT_EQ(second_ptr, first_ptr);
      pool.Free(second_ptr);
    }
  }
  // Leaving ScopedRetention reclaims all idle pooled blocks.
  EXPECT_FALSE(HasUnusedMemory());
}

// Runs one problem that needs a single block on another thread and keeps that
// thread alive, like a worker that prepares its next image.
class WorkerWithFinishedProblem {
 public:
  explicit WorkerWithFinishedProblem(const size_t num_bytes) {
    std::promise<void*> finished;
    std::future<void*> ptr = finished.get_future();
    thread_ = std::thread([this, num_bytes, &finished]() {
      void* block = nullptr;
      {
        const GpuMemoryReservation reservation(0, num_bytes);
        block = GpuMemoryPool::Get().Allocate(num_bytes);
        GpuMemoryPool::Get().Free(block);
      }
      finished.set_value(block);
      stop_.get_future().wait();
    });
    ptr_ = ptr.get();
  }

  ~WorkerWithFinishedProblem() {
    stop_.set_value();
    thread_.join();
  }

  void* Ptr() const { return ptr_; }

 private:
  std::promise<void> stop_;
  std::thread thread_;
  void* ptr_ = nullptr;
};

TEST(GpuMemoryReservation, HandsBlocksToProblemOfOtherThread) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  const GpuMemoryPool::ScopedRetention retention;
  const WorkerWithFinishedProblem worker(4 << 20);
  const GpuMemoryReservation reservation(0, 16 << 20);
  void* ptr = GpuMemoryPool::Get().Allocate(4 << 20);
  EXPECT_EQ(ptr, worker.Ptr());
  GpuMemoryPool::Get().Free(ptr);
}

TEST(GpuMemoryReservation, CountsIdleBlocksOfOtherThreads) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  const GpuMemoryPool::ScopedRetention retention;
  const size_t num_free_bytes = GetNumFreeBytes();
  const WorkerWithFinishedProblem worker(num_free_bytes / 100 * 33);
  EXPECT_LT(GetNumFreeBytes(), num_free_bytes / 100 * 80);
  // Fits into the memory that is free right now, but not together with the idle
  // block, which it cannot take over, into the share that problems may use.
  const GpuMemoryReservation reservation(
      0, num_free_bytes / 100 * 10, num_free_bytes / 100 * 50);
  EXPECT_GT(GetNumFreeBytes(), num_free_bytes / 100 * 90);
}

TEST(GpuMemoryReservation, DropsStaleBlocksWithoutCountingTextures) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  const GpuMemoryPool::ScopedRetention retention;
  const WorkerWithFinishedProblem worker(4 << 20);
  const GpuMemoryReservation reservation(0, 6 << 20, 64 << 20);
  GpuMemoryPool& pool = GpuMemoryPool::Get();
  void* ptr = pool.Allocate(3 << 20);
  EXPECT_FALSE(HasUnusedMemory());
  pool.Free(ptr);
}

TEST(GpuMemoryPool, ReturnsIdleBlocksOfOtherThreadsIfOutOfMemory) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP();
  }
  const GpuMemoryPool::ScopedRetention retention;
  const WorkerWithFinishedProblem worker(4 << 20);
  EXPECT_TRUE(HasUnusedMemory());
  EXPECT_FALSE(HasUnusedMemory());
}

}  // namespace
}  // namespace mvs
}  // namespace colmap
