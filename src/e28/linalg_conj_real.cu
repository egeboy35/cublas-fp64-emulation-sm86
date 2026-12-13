// element types of conjugated() for real types: float, double, int, __half, __nv_bfloat16
#include <cuda/std/linalg>
#include <cuda/std/mdspan>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <typeinfo>
#include <cxxabi.h>

template <class T>
void show(const char* name)
{
  T data[2] = {T(1), T(2)};
  cuda::std::mdspan<T, cuda::std::dextents<int, 1>> x(data, 2);
  auto c = cuda::std::linalg::conjugated(x);
  using E = typename decltype(c)::element_type;
  int st;
  char* n = abi::__cxa_demangle(typeid(E).name(), nullptr, nullptr, &st);
  printf("%-16s -> element_type %s, accessor unchanged: %d\n", name, n,
         (int) cuda::std::is_same_v<typename decltype(c)::accessor_type, typename decltype(x)::accessor_type>);
}

int main()
{
  show<float>("float");
  show<double>("double");
  show<int>("int");
  show<__half>("__half");
  show<__nv_bfloat16>("__nv_bfloat16");
}
