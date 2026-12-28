// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/util/cuda_to_hip.h"

#include <cstddef>
#include <type_traits>

namespace colmap {
namespace mvs {

// Rotate the input matrix (or 3D stack of depth slices) by 90 degrees in
// counter-clockwise direction.
template <typename T>
void CudaRotate(const T* input,
                T* output,
                const int width,
                const int height,
                const int pitch_input,
                const int pitch_output,
                const int depth = 1);

////////////////////////////////////////////////////////////////////////////////
// Implementation
////////////////////////////////////////////////////////////////////////////////

#if defined(__CUDACC__) || defined(__HIPCC__)

namespace internal {

// Raw storage for one element, because shared memory cannot hold types with a
// constructor such as hiprandState.
template <typename T>
struct alignas(T) RotateSlot {
  static_assert(std::is_trivially_copyable_v<T>);
  unsigned char bytes[sizeof(T)];
};

template <typename T, int kTileDim, int kBlockRows>
__global__ void CudaRotateTiledKernel(T* output_data,
                                      const T* input_data,
                                      const int width,
                                      const int height,
                                      const size_t input_pitch,
                                      const size_t output_pitch) {
  using Slot = RotateSlot<T>;
  __shared__ Slot tile[kTileDim][kTileDim + 1];

  const size_t slice = blockIdx.z;
  const char* in_slice = reinterpret_cast<const char*>(input_data) +
                         slice * static_cast<size_t>(height) * input_pitch;
  char* out_slice = reinterpret_cast<char*>(output_data) +
                    slice * static_cast<size_t>(width) * output_pitch;

  const int base_x = blockIdx.x * kTileDim;
  const int base_y = blockIdx.y * kTileDim;

  const int in_x = base_x + threadIdx.x;
  if (in_x < width) {
#pragma unroll
    for (int i = 0; i < kTileDim; i += kBlockRows) {
      const int in_y = base_y + threadIdx.y + i;
      if (in_y < height) {
        tile[threadIdx.y + i][threadIdx.x] =
            *(reinterpret_cast<const Slot*>(
                  in_slice + static_cast<size_t>(in_y) * input_pitch) +
              in_x);
      }
    }
  }

  __syncthreads();

  // Coalesced write: consecutive threadIdx.x write consecutive output columns
  // (out_x = in_y) on the same output row (out_y = width - 1 - in_x).
  const int out_x = base_y + threadIdx.x;
  if (out_x < height) {
#pragma unroll
    for (int i = 0; i < kTileDim; i += kBlockRows) {
      const int in_x_for_out = base_x + threadIdx.y + i;
      if (in_x_for_out < width) {
        const int out_y = width - 1 - in_x_for_out;
        *(reinterpret_cast<Slot*>(out_slice +
                                  static_cast<size_t>(out_y) * output_pitch) +
          out_x) = tile[threadIdx.x][threadIdx.y + i];
      }
    }
  }
}

template <typename T>
__global__ void CudaRotateDirectKernel(T* output_data,
                                       const T* input_data,
                                       const int width,
                                       const int height,
                                       const size_t input_pitch,
                                       const size_t output_pitch) {
  const int input_x = blockDim.x * blockIdx.x + threadIdx.x;
  const int input_y = blockDim.y * blockIdx.y + threadIdx.y;

  if (input_x >= width || input_y >= height) {
    return;
  }

  const size_t slice = blockIdx.z;
  const char* in_slice = reinterpret_cast<const char*>(input_data) +
                         slice * static_cast<size_t>(height) * input_pitch;
  char* out_slice = reinterpret_cast<char*>(output_data) +
                    slice * static_cast<size_t>(width) * output_pitch;

  const int output_x = input_y;
  const int output_y = width - 1 - input_x;

  *(reinterpret_cast<T*>(out_slice +
                         static_cast<size_t>(output_y) * output_pitch) +
    output_x) =
      *(reinterpret_cast<const T*>(
            in_slice + static_cast<size_t>(input_y) * input_pitch) +
        input_x);
}

}  // namespace internal

template <typename T>
void CudaRotate(const T* input,
                T* output,
                const int width,
                const int height,
                const int pitch_input,
                const int pitch_output,
                const int depth) {
  if (width <= 0 || height <= 0 || depth <= 0) {
    return;
  }

  // CUDA/HIP gridDim.z is limited to 65535 on older architectures; chunk if
  // needed while launching all slices in one call in the common case.
  constexpr int kMaxGridZ = 65535;
  const size_t input_slice_bytes =
      static_cast<size_t>(height) * static_cast<size_t>(pitch_input);
  const size_t output_slice_bytes =
      static_cast<size_t>(width) * static_cast<size_t>(pitch_output);

  for (int slice_offset = 0; slice_offset < depth; slice_offset += kMaxGridZ) {
    const int chunk_depth =
        depth - slice_offset < kMaxGridZ ? depth - slice_offset : kMaxGridZ;
    const T* chunk_in = reinterpret_cast<const T*>(
        reinterpret_cast<const char*>(input) +
        static_cast<size_t>(slice_offset) * input_slice_bytes);
    T* chunk_out = reinterpret_cast<T*>(
        reinterpret_cast<char*>(output) +
        static_cast<size_t>(slice_offset) * output_slice_bytes);

    if constexpr (sizeof(T) <= 16) {
      constexpr int kTileDim = 32;
      constexpr int kBlockRows = 8;
      const dim3 block_dim(kTileDim, kBlockRows, 1);
      const dim3 grid_dim((width + kTileDim - 1) / kTileDim,
                          (height + kTileDim - 1) / kTileDim,
                          chunk_depth);
      internal::CudaRotateTiledKernel<T, kTileDim, kBlockRows>
          <<<grid_dim, block_dim>>>(chunk_out,
                                    chunk_in,
                                    width,
                                    height,
                                    static_cast<size_t>(pitch_input),
                                    static_cast<size_t>(pitch_output));
    } else if constexpr (sizeof(T) <= 64) {
      // Keep shared memory well below 48 KB for larger elements such as
      // curandState (48 B -> 16 * 17 * 48 = 13 KB).
      constexpr int kTileDim = 16;
      constexpr int kBlockRows = 8;
      const dim3 block_dim(kTileDim, kBlockRows, 1);
      const dim3 grid_dim((width + kTileDim - 1) / kTileDim,
                          (height + kTileDim - 1) / kTileDim,
                          chunk_depth);
      internal::CudaRotateTiledKernel<T, kTileDim, kBlockRows>
          <<<grid_dim, block_dim>>>(chunk_out,
                                    chunk_in,
                                    width,
                                    height,
                                    static_cast<size_t>(pitch_input),
                                    static_cast<size_t>(pitch_output));
    } else {
      const dim3 block_dim(32, 1, 1);
      const dim3 grid_dim((width + 31) / 32, height, chunk_depth);
      internal::CudaRotateDirectKernel<T><<<grid_dim, block_dim>>>(
          chunk_out,
          chunk_in,
          width,
          height,
          static_cast<size_t>(pitch_input),
          static_cast<size_t>(pitch_output));
    }
  }
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace mvs
}  // namespace colmap
