// cuda::std::linalg::transposed with a layout other than layout_left / layout_right / layout_stride.
// [linalg.transp.transposed]: for any other layout the result uses layout_transpose<Layout>, and transposing a
// layout_transpose<L> mdspan gives back layout L.
#include <cuda/std/linalg>
#include <cuda/std/mdspan>
#include <cuda/mdspan>
#include <cstdio>

// A user layout: same mapping as layout_right, but a distinct layout policy type.
struct layout_custom
{
  template <class Extents>
  struct mapping : cuda::std::layout_right::mapping<Extents>
  {
    using base         = cuda::std::layout_right::mapping<Extents>;
    using layout_type  = layout_custom;
    using extents_type = Extents;
    using base::base;
    constexpr mapping() = default;
    constexpr mapping(const base& b) : base(b) {}
  };
};

int main()
{
  float data[6] = {0, 1, 2, 3, 4, 5};
  using ext = cuda::std::dextents<int, 2>;
#if STEP >= 1
  cuda::std::mdspan<float, ext, layout_custom> a(data, layout_custom::mapping<ext>(ext(2, 3)));
  auto t = cuda::std::linalg::transposed(a);
  printf("transposed extents %d x %d, t(2, 1) = %g (a(1, 2) = %g)\n", (int) t.extent(0), (int) t.extent(1), t(2, 1), a(1, 2));
#endif
#if STEP >= 2
  auto tt = cuda::std::linalg::transposed(t);
  printf("transposed twice: tt(1, 2) = %g\n", tt(1, 2));
#endif
#if STEP == 3
  using M = cuda::layout_stride_relaxed::mapping<ext>;
  cuda::std::mdspan<float, ext, cuda::layout_stride_relaxed> s(data, M(cuda::std::layout_right::mapping<ext>(ext(2, 3))));
  auto st = cuda::std::linalg::transposed(s);
  auto stt = cuda::std::linalg::transposed(st);
  printf("layout_stride_relaxed: st(2, 1) = %g (s(1, 2) = %g), stt(1, 2) = %g\n", st(2, 1), s(1, 2), stt(1, 2));
#endif
#if STEP == 0
  cuda::std::mdspan<float, ext, cuda::std::layout_right> r(data, ext(2, 3));
  auto t = cuda::std::linalg::transposed(r);
  auto tt = cuda::std::linalg::transposed(t);
  printf("layout_right: t(2, 1) = %g, tt(1, 2) = %g\n", t(2, 1), tt(1, 2));
#endif
}
