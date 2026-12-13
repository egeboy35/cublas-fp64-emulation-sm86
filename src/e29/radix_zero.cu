// cub::DeviceRadixSort / DeviceSegmentedRadixSort: the docs say -0.0 and +0.0 are equivalent and keep their input
// order (stable). Check that with SortPairs (values = input index) for float, double, __half and __nv_bfloat16,
// ascending and descending, small to large inputs.
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

template <class K> K from_bits(unsigned long long b) { K k; memcpy(&k, &b, sizeof(K)); return k; }
template <class K> unsigned long long to_bits(K k) { unsigned long long b = 0; memcpy(&b, &k, sizeof(K)); return b; }
template <class K> constexpr unsigned long long sign_bit() { return 1ull << (8 * sizeof(K) - 1); }

template <class K>
void run(const char* name, int n, bool desc, bool segmented)
{
  std::mt19937 rng(n + desc);
  std::vector<K> keys(n);
  std::vector<int> vals(n);
  for (int i = 0; i < n; ++i)
  {
    // half the keys are +0 or -0, the rest +-1 so that zeros sit in the middle
    const unsigned r = rng() % 4;
    keys[i] = r == 0 ? from_bits<K>(0) : r == 1 ? from_bits<K>(sign_bit<K>()) : r == 2 ? K(1.0f) : K(-1.0f);
    vals[i] = i;
  }
  K *dk_in, *dk_out; int *dv_in, *dv_out;
  cudaMalloc(&dk_in, n * sizeof(K)); cudaMalloc(&dk_out, n * sizeof(K));
  cudaMalloc(&dv_in, n * sizeof(int)); cudaMalloc(&dv_out, n * sizeof(int));
  cudaMemcpy(dk_in, keys.data(), n * sizeof(K), cudaMemcpyHostToDevice);
  cudaMemcpy(dv_in, vals.data(), n * sizeof(int), cudaMemcpyHostToDevice);
  int* doff; int offs[2] = {0, n};
  cudaMalloc(&doff, sizeof(offs)); cudaMemcpy(doff, offs, sizeof(offs), cudaMemcpyHostToDevice);
  void* tmp = nullptr; size_t tb = 0;
  for (int pass = 0; pass < 2; ++pass)
  {
    if (!segmented)
    {
      if (desc) cub::DeviceRadixSort::SortPairsDescending(tmp, tb, dk_in, dk_out, dv_in, dv_out, n);
      else cub::DeviceRadixSort::SortPairs(tmp, tb, dk_in, dk_out, dv_in, dv_out, n);
    }
    else
    {
      if (desc) cub::DeviceSegmentedRadixSort::SortPairsDescending(tmp, tb, dk_in, dk_out, dv_in, dv_out, n, 1, doff, doff + 1);
      else cub::DeviceSegmentedRadixSort::SortPairs(tmp, tb, dk_in, dk_out, dv_in, dv_out, n, 1, doff, doff + 1);
    }
    if (pass == 0) cudaMalloc(&tmp, tb);
  }
  std::vector<K> ko(n);
  std::vector<int> vo(n);
  cudaMemcpy(ko.data(), dk_out, n * sizeof(K), cudaMemcpyDeviceToHost);
  cudaMemcpy(vo.data(), dv_out, n * sizeof(int), cudaMemcpyDeviceToHost);
  // within the run of zeros, values (input positions) must increase; zero keys must keep their own sign bit
  long order_bad = 0, sign_changed = 0, zeros = 0;
  int prev = -1;
  for (int i = 0; i < n; ++i)
  {
    const unsigned long long b = to_bits(ko[i]);
    if ((b & ~sign_bit<K>()) != 0) { prev = -1; continue; }
    ++zeros;
    if (prev >= 0 && vo[i] < prev) ++order_bad;
    prev = vo[i];
    if (b != to_bits(keys[vo[i]])) ++sign_changed;
  }
  printf("%-6s %-10s %-4s n=%8d: zeros %7ld, out of input order %7ld, key bits changed (-0 <-> +0) %7ld\n", name,
         segmented ? "segmented" : "radix", desc ? "desc" : "asc", n, zeros, order_bad, sign_changed);
  cudaFree(dk_in); cudaFree(dk_out); cudaFree(dv_in); cudaFree(dv_out); cudaFree(doff); cudaFree(tmp);
}

template <class K>
void all(const char* name)
{
  for (bool seg : {false, true})
    for (bool desc : {false, true})
      for (int n : {100, 5000, 300000, 4000000})
        run<K>(name, n, desc, seg);
}

int main()
{
  all<float>("float");
  all<double>("double");
  all<__half>("half");
  all<__nv_bfloat16>("bf16");
  return 0;
}
