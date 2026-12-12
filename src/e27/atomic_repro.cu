#include <cuda/atomic>
#include <cuda/std/atomic>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv)
{
  cuda::atomic<uint8_t> b{255};
  b.fetch_add(1);  // 0
  b.fetch_max(5);
  printf("uint8: 255 + 1, then fetch_max(5): %d (expected 5)\n", b.load());

  if (argc > 1 && !strcmp(argv[1], "cas"))
  {
    cuda::std::atomic<int8_t> a{127};
    a.fetch_add(1);                                 // -128
    int8_t expected = a.load();                     // -128
    bool ok = a.compare_exchange_strong(expected, 0); // does not return
    printf("int8: compare_exchange_strong returned %d\n", ok);
  }
}
