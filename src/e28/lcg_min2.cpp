// m = 0 (modulus 2^w): discard and seed(seed_seq)
#include <cuda/std/random>
#include <cstdio>
#include <cstdint>
#include <cstring>

int main(int argc, char** argv)
{
  const char* w = argc > 1 ? argv[1] : "discard";
  cuda::std::linear_congruential_engine<uint32_t, 1664525, 1013904223, 0> e;
  if (!strcmp(w, "discard1")) { e.discard(1); printf("discard(1) ok: next %u\n", e()); }
  else if (!strcmp(w, "discard7")) { e.discard(7); printf("discard(7) ok: next %u\n", e()); }
  else if (!strcmp(w, "seedseq"))
  {
    cuda::std::seed_seq s{1u, 2u, 3u};
    e.seed(s);
    printf("seed(seed_seq) ok: next %u\n", e());
  }
  else if (!strcmp(w, "seedmax")) { e.seed(0xFFFFFFFFu); printf("seed(max) ok: next %u\n", e()); }
  else if (!strcmp(w, "u16")) { cuda::std::linear_congruential_engine<uint16_t, 25173, 13849, 0> f(5); printf("u16 ok: %u\n", f()); f.discard(3); printf("u16 discard ok: %u\n", f()); }
  else if (!strcmp(w, "u8")) { cuda::std::linear_congruential_engine<uint8_t, 5, 3, 0> f(5); printf("u8 ok: %u\n", f()); }
}
