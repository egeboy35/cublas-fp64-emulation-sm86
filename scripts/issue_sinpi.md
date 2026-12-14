### Is this a duplicate?
- [x] I confirmed there appear to be no duplicate issues for this bug (#12550 lists the host values at integers, half-integers and `DBL_MAX`; the cases below are not in it).

### Type of Bug
Silent Failure

### Component
libcu++

### Describe the bug

`cuda::fp64mp2` `sinpi`, `cospi` and `sincospi` add the two limbs into one `double` and call `::sinpi` / `::cospi` on the device and `std::sin(x * pi)` / `std::cos(x * pi)` on the host. This gives wrong results, not only reduced accuracy:

1. **Host, large arguments:** `x * pi` loses all information about `x mod 2` once `x` is large. `sinpi(2^53)` returns -0.89 and `cospi(1e17)` returns -0.53, where the results are 0 and 1. `sinpi(2^52 + 1)` returns -0.30.
2. **Host and device, low limb:** the low limb is dropped before the reduction, so its parity and fraction are lost. `cospi(fp64mp2(0x1p53, 1.0))`, i.e. x = 2^53 + 1, returns +1 on the device instead of -1. `sinpi(fp64mp2(1.0, 0x1p-60))` returns 0 on the device and +1.2e-16 on the host (wrong sign); the value is -pi * 2^-60.
3. Next to integers the relative error is about 2^-34 on both sides, while `fp64mp2` `sin` and `cos` are within 3u^2 (u = 2^-53).

Against a binary128 reference over 2^18 random arguments, the largest relative error is up to 3e37 u^2 on the host and 2e37 u^2 on the device (arguments 2^52 to 2^60 with the fraction or parity in the low limb).

### How to Reproduce

```cpp
#include <cuda/fpmp>
#include <cstdio>
using M = cuda::fp64mp2;

__global__ void k(double* o)
{
  o[0] = cuda::sinpi(M(0x1p53)).hi();
  o[1] = cuda::cospi(M(0x1p53, 1.0)).hi();
  o[2] = cuda::sinpi(M(1.0, 0x1p-60)).hi();
}

int main()
{
  double* o;
  cudaMallocManaged(&o, 3 * sizeof(double));
  k<<<1, 1>>>(o);
  cudaDeviceSynchronize();
  printf("sinpi(2^53):         host %a, device %a, expected 0\n", cuda::sinpi(M(0x1p53)).hi(), o[0]);
  printf("cospi((2^53, 1)):    host %a, device %a, expected -1\n", cuda::cospi(M(0x1p53, 1.0)).hi(), o[1]);
  printf("sinpi((1, 2^-60)):   host %a, device %a, expected -0x1.921fb54442d18p-59\n", cuda::sinpi(M(1.0, 0x1p-60)).hi(), o[2]);
}
```

Output with `main` at a79a155:

```
sinpi(2^53):         host -0x1.c901ef76de2acp-1, device 0x0p+0, expected 0
cospi((2^53, 1)):    host 0x1.cdaf2beee1467p-2, device 0x1p+0, expected -1
sinpi((1, 2^-60)):   host 0x1.1a62633145c07p-53, device 0x0p+0, expected -0x1.921fb54442d18p-59
```

### Expected behavior

Exact zeros and ±1 at integers and half-integers at every magnitude (IEEE 754-2019 9.2 signs), the parity and fraction of the low limb taken into account, the same result on host and device, and double-double accuracy like `fp64mp2` `sin` and `cos`. Fix in #13284 (at most 3.6u^2 from 2^-1070 to 2^1022, host and device bit-identical).

### Reproduction link

_No response_

### Operating System

Ubuntu 24.04 (WSL2)

### nvidia-smi output

NVIDIA GeForce RTX 3070 Laptop GPU (sm_86)

### NVCC version

nvcc 13.5.79, host compiler GCC 15.2
