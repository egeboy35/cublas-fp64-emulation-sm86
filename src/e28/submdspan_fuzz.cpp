// cuda::std::submdspan against the index mapping of C++26 [mdspan.sub]: for random slices (index, full_extent,
// pair, strided_slice with any offset/extent/stride, including extent 0 and stride > extent) on layout_left,
// layout_right and layout_stride rank-3 mdspans, every element of the submdspan must alias the right element.
#include <cuda/std/mdspan>
#include <cuda/std/utility>
#include <cstdio>
#include <random>
#include <vector>

using ext3 = cuda::std::dextents<int, 3>;
int fails = 0;

struct Slice
{
  int kind; // 0 index, 1 full, 2 pair, 3 strided
  int a, b, off, ex, st;
};

// start and step and count of a slice over extent E
static void info(const Slice& s, int E, int& start, int& step, int& count, bool& keep)
{
  switch (s.kind)
  {
    case 0: start = s.a; step = 0; count = 1; keep = false; break;
    case 1: start = 0; step = 1; count = E; keep = true; break;
    case 2: start = s.a; step = 1; count = s.b - s.a; keep = true; break;
    default: start = s.off; step = s.st; count = s.ex == 0 ? 0 : 1 + (s.ex - 1) / s.st; keep = true; break;
  }
}

template <class F>
static decltype(auto) with_slice(const Slice& s, F&& f)
{
  switch (s.kind)
  {
    case 0: return f(s.a);
    case 1: return f(cuda::std::full_extent);
    case 2: return f(cuda::std::pair<int, int>{s.a, s.b});
    default: return f(cuda::std::strided_slice<int, int, int>{s.off, s.ex, s.st});
  }
}

template <class MD>
static void check(const char* lname, MD m, std::mt19937& rng, int iters)
{
  for (int it = 0; it < iters; ++it)
  {
    Slice sl[3];
    for (int k = 0; k < 3; ++k)
    {
      int E = m.extent(k);
      Slice& s = sl[k];
      s.kind = int(rng() % 4);
      if (E == 0 && s.kind == 0) s.kind = 1;
      s.a = E ? int(rng() % E) : 0;
      s.b = s.a + (E - s.a ? int(rng() % (E - s.a + 1)) : 0);
      if (s.kind == 2) { s.a = int(rng() % (E + 1)); s.b = s.a + int(rng() % (E - s.a + 1)); }
      s.off = int(rng() % (E + 1));
      s.ex = int(rng() % (E - s.off + 1));
      s.st = 1 + int(rng() % (E + 2));
    }
    auto sub = with_slice(sl[0], [&](auto s0) {
      return with_slice(sl[1], [&](auto s1) {
        return with_slice(sl[2], [&](auto s2) {
          auto r = cuda::std::submdspan(m, s0, s1, s2);
          // flatten to a checker over the kept dimensions
          int start[3], step[3], count[3]; bool keep[3];
          for (int k = 0; k < 3; ++k) info(sl[k], (int) m.extent(k), start[k], step[k], count[k], keep[k]);
          int r_rank = (int) decltype(r)::rank();
          int kept = keep[0] + keep[1] + keep[2];
          if (r_rank != kept) { printf("FAIL %s rank %d vs %d\n", lname, r_rank, kept); ++fails; return 0; }
          int d = 0;
          for (int k = 0; k < 3; ++k) if (keep[k]) { if ((int) r.extent(d) != count[k]) { printf("FAIL %s extent %d: %d vs %d (slice kind %d off %d ex %d st %d, E %d)\n", lname, d, (int) r.extent(d), count[k], sl[k].kind, sl[k].off, sl[k].ex, sl[k].st, (int) m.extent(k)); ++fails; return 0; } ++d; }
          // walk every element
          int idx[3];
          for (int i0 = 0; i0 < count[0]; ++i0)
            for (int i1 = 0; i1 < count[1]; ++i1)
              for (int i2 = 0; i2 < count[2]; ++i2)
              {
                idx[0] = start[0] + i0 * step[0]; idx[1] = start[1] + i1 * step[1]; idx[2] = start[2] + i2 * step[2];
                const float* want = &m(idx[0], idx[1], idx[2]);
                int ri[3], n = 0; int iv[3] = {i0, i1, i2};
                for (int k = 0; k < 3; ++k) if (keep[k]) ri[n++] = iv[k];
                const float* got = nullptr;
                if constexpr (decltype(r)::rank() == 3) got = &r(ri[0], ri[1], ri[2]);
                else if constexpr (decltype(r)::rank() == 2) got = &r(ri[0], ri[1]);
                else if constexpr (decltype(r)::rank() == 1) got = &r(ri[0]);
                else got = &r();
                if (got != want)
                {
                  printf("FAIL %s element (%d,%d,%d): off by %ld; slices", lname, i0, i1, i2, (long) (got - want));
                  for (int k = 0; k < 3; ++k) printf(" [kind %d a %d b %d off %d ex %d st %d]", sl[k].kind, sl[k].a, sl[k].b, sl[k].off, sl[k].ex, sl[k].st);
                  printf(" extents %d %d %d\n", (int) m.extent(0), (int) m.extent(1), (int) m.extent(2));
                  ++fails; return 0;
                }
              }
          return 0;
        });
      });
    });
    (void) sub;
    if (fails > 20) return;
  }
}

int main()
{
  std::mt19937 rng(17);
  std::vector<float> buf(1 << 16);
  int shapes[][3] = {{4, 5, 6}, {1, 7, 3}, {0, 3, 2}, {5, 0, 4}, {3, 4, 0}, {8, 1, 1}, {2, 2, 9}, {6, 6, 6}};
  for (auto& sh : shapes)
  {
    ext3 e(sh[0], sh[1], sh[2]);
    check("layout_right", cuda::std::mdspan<float, ext3, cuda::std::layout_right>(buf.data(), e), rng, 3000);
    check("layout_left", cuda::std::mdspan<float, ext3, cuda::std::layout_left>(buf.data(), e), rng, 3000);
    cuda::std::array<int, 3> strides{1 + int(rng() % 5) * sh[1] * sh[2] + 3, 2 * sh[2] + 1, 2};
    cuda::std::layout_stride::mapping<ext3> ms(e, strides);
    check("layout_stride", cuda::std::mdspan<float, ext3, cuda::std::layout_stride>(buf.data(), ms), rng, 3000);
  }
  printf("%d failures\n", fails);
}
