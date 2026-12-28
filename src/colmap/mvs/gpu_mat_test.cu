// SPDX-License-Identifier: BSD-3-Clause

#if defined(__CUDACC__) || defined(__HIPCC__)
#define BOOST_PP_VARIADICS 0
#endif

#include "colmap/math/math.h"
#include "colmap/mvs/gpu_mat.h"
#include "colmap/mvs/gpu_mat_prng.h"

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {

TEST(GpuMat, FillWithVector) {
  GpuMat<float> array(100, 100, 2);
  const std::vector<float> vector = {1.0f, 2.0f};
  array.FillWithVector(vector.data());

  std::vector<float> array_host(100 * 100 * 2, 0.0f);
  array.CopyToHost(array_host.data(), 100 * sizeof(float));

  for (size_t r = 0; r < 100; ++r) {
    for (size_t c = 0; c < 100; ++c) {
      EXPECT_EQ(array_host[0 * 100 * 100 + r * 100 + c], 1.0f);
      EXPECT_EQ(array_host[1 * 100 * 100 + r * 100 + c], 2.0f);
    }
  }
}

template <typename T>
void TestTransposeImage(const size_t width,
                        const size_t height,
                        const size_t depth) {
  GpuMat<T> array(width, height, depth);

  GpuMatPRNG prng_array(width, height);
  array.FillWithRandomNumbers(T(0.0), T(100.0), prng_array);

  GpuMat<T> array_transposed(height, width, depth);
  array.Transpose(&array_transposed);

  std::vector<T> array_host(width * height * depth, T(0.0));
  array.CopyToHost(array_host.data(), width * sizeof(T));

  std::vector<T> array_transposed_host(width * height * depth, 0);
  array_transposed.CopyToHost(array_transposed_host.data(), height * sizeof(T));

  for (size_t r = 0; r < height; ++r) {
    for (size_t c = 0; c < width; ++c) {
      for (size_t d = 0; d < depth; ++d) {
        EXPECT_EQ(array_host[d * width * height + r * width + c],
                  array_transposed_host[d * width * height + c * height + r]);
      }
    }
  }
}

TEST(GpuMat, Transpose) {
  for (size_t w = 1; w <= 5; ++w) {
    for (size_t h = 1; h <= 5; ++h) {
      for (size_t d = 1; d <= 3; ++d) {
        const size_t width = 20 * w;
        const size_t height = 20 * h;
        TestTransposeImage<int8_t>(width, height, d);
        TestTransposeImage<int16_t>(width, height, d);
        TestTransposeImage<int32_t>(width, height, d);
        TestTransposeImage<int64_t>(width, height, d);
        TestTransposeImage<float>(width, height, d);
        TestTransposeImage<double>(width, height, d);
      }
    }
  }
}

template <typename T>
void TestFlipHorizontalImage(const size_t width,
                             const size_t height,
                             const size_t depth) {
  GpuMat<T> array(width, height, depth);

  GpuMatPRNG prng_array(width, height);
  array.FillWithRandomNumbers(T(0.0), T(100.0), prng_array);

  GpuMat<T> array_flipped(width, height, depth);
  array.FlipHorizontal(&array_flipped);

  std::vector<T> array_host(width * height * depth, T(0.0));
  array.CopyToHost(array_host.data(), width * sizeof(T));

  std::vector<T> array_flipped_host(width * height * depth, 0);
  array_flipped.CopyToHost(array_flipped_host.data(), width * sizeof(T));

  for (size_t r = 0; r < height; ++r) {
    for (size_t c = 0; c < width; ++c) {
      for (size_t d = 0; d < depth; ++d) {
        EXPECT_EQ(
            array_host[d * width * height + r * width + c],
            array_flipped_host[d * width * height + r * width + width - 1 - c]);
      }
    }
  }
}

TEST(GpuMat, FlipHorizontal) {
  for (size_t w = 1; w <= 5; ++w) {
    for (size_t h = 1; h <= 5; ++h) {
      for (size_t d = 1; d <= 3; ++d) {
        const size_t width = 20 * w;
        const size_t height = 20 * h;
        TestFlipHorizontalImage<int8_t>(width, height, d);
        TestFlipHorizontalImage<int16_t>(width, height, d);
        TestFlipHorizontalImage<int32_t>(width, height, d);
        TestFlipHorizontalImage<int64_t>(width, height, d);
        TestFlipHorizontalImage<float>(width, height, d);
        TestFlipHorizontalImage<double>(width, height, d);
      }
    }
  }
}

template <typename T>
void TestRotateImage(const size_t width,
                     const size_t height,
                     const size_t depth) {
  GpuMat<T> array(width, height, depth);

  GpuMatPRNG prng_array(width, height);
  array.FillWithRandomNumbers(T(0.0), T(100.0), prng_array);

  GpuMat<T> array_rotated(height, width, depth);
  array.Rotate(&array_rotated);

  std::vector<T> array_host(width * height * depth, T(0.0));
  array.CopyToHost(array_host.data(), width * sizeof(T));

  std::vector<T> array_rotated_host(width * height * depth, 0);
  array_rotated.CopyToHost(array_rotated_host.data(), height * sizeof(T));

  const double arrayCenterH = width / 2.0 - 0.5;
  const double arrayCenterV = height / 2.0 - 0.5;
  const double angle = -M_PI / 2;
  for (size_t r = 0; r < height; ++r) {
    for (size_t c = 0; c < width; ++c) {
      for (size_t d = 0; d < depth; ++d) {
        const size_t rotc =
            std::round(std::cos(angle) * (c - arrayCenterH) -
                       std::sin(angle) * (r - arrayCenterV) + arrayCenterV);
        const size_t rotr =
            std::round(std::sin(angle) * (c - arrayCenterH) +
                       std::cos(angle) * (r - arrayCenterV) + arrayCenterH);
        EXPECT_EQ(
            array_host[d * width * height + r * width + c],
            array_rotated_host[d * width * height + rotr * height + rotc]);
      }
    }
  }
}

TEST(GpuMat, Rotate) {
  for (size_t w = 1; w <= 5; ++w) {
    for (size_t h = 1; h <= 5; ++h) {
      for (size_t d = 1; d <= 3; ++d) {
        const size_t width = 20 * w;
        const size_t height = 20 * h;
        TestRotateImage<int8_t>(width, height, d);
        TestRotateImage<int16_t>(width, height, d);
        TestRotateImage<int32_t>(width, height, d);
        TestRotateImage<int64_t>(width, height, d);
        TestRotateImage<float>(width, height, d);
        TestRotateImage<double>(width, height, d);
      }
    }
  }
}

// Like hiprandState, which cannot be declared in shared memory.
struct ElementWithConstructor {
  __host__ __device__ ElementWithConstructor() : index(7), value(7.0f) {}
  int index;
  float value;
};

TEST(GpuMat, RotateElementWithConstructor) {
  constexpr size_t kWidth = 70;
  constexpr size_t kHeight = 45;
  std::vector<ElementWithConstructor> host(kWidth * kHeight);
  for (size_t i = 0; i < host.size(); ++i) {
    host[i].index = static_cast<int>(i);
    host[i].value = 0.5f * i;
  }
  GpuMat<ElementWithConstructor> array(kWidth, kHeight);
  array.CopyToDevice(host.data(), kWidth * sizeof(ElementWithConstructor));
  GpuMat<ElementWithConstructor> rotated(kHeight, kWidth);
  array.Rotate(&rotated);
  std::vector<ElementWithConstructor> rotated_host(kWidth * kHeight);
  rotated.CopyToHost(rotated_host.data(),
                     kHeight * sizeof(ElementWithConstructor));
  for (size_t r = 0; r < kHeight; ++r) {
    for (size_t c = 0; c < kWidth; ++c) {
      const auto& element = rotated_host[(kWidth - 1 - c) * kHeight + r];
      EXPECT_EQ(element.index, host[r * kWidth + c].index);
      EXPECT_EQ(element.value, host[r * kWidth + c].value);
    }
  }
}

struct NonPowerOfTwoElement {
  uint32_t words[6];
  bool operator==(const NonPowerOfTwoElement& other) const {
    for (int i = 0; i < 6; ++i) {
      if (words[i] != other.words[i]) {
        return false;
      }
    }
    return true;
  }
};

TEST(GpuMat, MultiSliceNonPowerOfTwoElementSize) {
  // sizeof(NonPowerOfTwoElement) == 24, which does not divide the 512-byte
  // pitch alignment (pitch = 1024, 1024 % 24 != 0). Exercises byte-offset
  // slice arithmetic.
  constexpr size_t kWidth = 32;
  constexpr size_t kHeight = 32;
  constexpr size_t kDepth = 3;
  std::vector<NonPowerOfTwoElement> host_in(kWidth * kHeight * kDepth);
  for (size_t i = 0; i < host_in.size(); ++i) {
    for (int w = 0; w < 6; ++w) {
      host_in[i].words[w] = static_cast<uint32_t>(i * 17 + w);
    }
  }

  GpuMat<NonPowerOfTwoElement> src(kWidth, kHeight, kDepth);
  src.CopyToDevice(host_in.data(), kWidth * sizeof(NonPowerOfTwoElement));

  GpuMat<NonPowerOfTwoElement> transposed(kHeight, kWidth, kDepth);
  src.Transpose(&transposed);
  std::vector<NonPowerOfTwoElement> host_t(host_in.size());
  transposed.CopyToHost(host_t.data(), kHeight * sizeof(NonPowerOfTwoElement));
  for (size_t d = 0; d < kDepth; ++d) {
    for (size_t r = 0; r < kHeight; ++r) {
      for (size_t c = 0; c < kWidth; ++c) {
        EXPECT_TRUE(host_in[d * kWidth * kHeight + r * kWidth + c] ==
                    host_t[d * kWidth * kHeight + c * kHeight + r]);
      }
    }
  }

  GpuMat<NonPowerOfTwoElement> flipped(kWidth, kHeight, kDepth);
  src.FlipHorizontal(&flipped);
  std::vector<NonPowerOfTwoElement> host_f(host_in.size());
  flipped.CopyToHost(host_f.data(), kWidth * sizeof(NonPowerOfTwoElement));
  for (size_t d = 0; d < kDepth; ++d) {
    for (size_t r = 0; r < kHeight; ++r) {
      for (size_t c = 0; c < kWidth; ++c) {
        EXPECT_TRUE(
            host_in[d * kWidth * kHeight + r * kWidth + c] ==
            host_f[d * kWidth * kHeight + r * kWidth + (kWidth - 1 - c)]);
      }
    }
  }

  GpuMat<NonPowerOfTwoElement> rotated(kHeight, kWidth, kDepth);
  src.Rotate(&rotated);
  std::vector<NonPowerOfTwoElement> host_r(host_in.size());
  rotated.CopyToHost(host_r.data(), kHeight * sizeof(NonPowerOfTwoElement));
  for (size_t d = 0; d < kDepth; ++d) {
    for (size_t r = 0; r < kHeight; ++r) {
      for (size_t c = 0; c < kWidth; ++c) {
        EXPECT_TRUE(
            host_in[d * kWidth * kHeight + r * kWidth + c] ==
            host_r[d * kWidth * kHeight + (kWidth - 1 - c) * kHeight + r]);
      }
    }
  }
}

struct Element48 {
  uint32_t words[12];
  bool operator==(const Element48& other) const {
    for (int i = 0; i < 12; ++i) {
      if (words[i] != other.words[i]) {
        return false;
      }
    }
    return true;
  }
};

TEST(GpuMat, RotateTiledOddDimensionsAnd48ByteElement) {
  // Odd dimensions across 32x32 and 16x16 tile boundaries and multiple slices.
  TestRotateImage<uint8_t>(37, 29, 5);
  TestRotateImage<float>(101, 67, 7);

  constexpr size_t kWidth = 37;
  constexpr size_t kHeight = 29;
  constexpr size_t kDepth = 3;
  std::vector<Element48> host_in(kWidth * kHeight * kDepth);
  for (size_t i = 0; i < host_in.size(); ++i) {
    for (int w = 0; w < 12; ++w) {
      host_in[i].words[w] = static_cast<uint32_t>(i * 31 + w);
    }
  }
  GpuMat<Element48> src(kWidth, kHeight, kDepth);
  src.CopyToDevice(host_in.data(), kWidth * sizeof(Element48));
  GpuMat<Element48> rotated(kHeight, kWidth, kDepth);
  src.Rotate(&rotated);
  std::vector<Element48> host_r(host_in.size());
  rotated.CopyToHost(host_r.data(), kHeight * sizeof(Element48));
  for (size_t d = 0; d < kDepth; ++d) {
    for (size_t r = 0; r < kHeight; ++r) {
      for (size_t c = 0; c < kWidth; ++c) {
        EXPECT_TRUE(
            host_in[d * kWidth * kHeight + r * kWidth + c] ==
            host_r[d * kWidth * kHeight + (kWidth - 1 - c) * kHeight + r]);
      }
    }
  }
}

}  // namespace mvs
}  // namespace colmap
