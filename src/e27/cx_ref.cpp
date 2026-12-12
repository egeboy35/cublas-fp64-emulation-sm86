// binary128 reference for the complex sweep (g++ -lquadmath), linked into cx_sweep
#include <quadmath.h>

extern "C" void cx_ref(int f, double re, double im, double wre, double wim, double* ore, double* oim)
{
  __complex128 z, w, r;
  __real__ z = re;
  __imag__ z = im;
  __real__ w = wre;
  __imag__ w = wim;
  switch (f)
  {
    case 0: r = cexpq(z); break;
    case 1: r = clogq(z); break;
    case 2: r = clog10q(z); break;
    case 3: r = csqrtq(z); break;
    case 4: r = csinq(z); break;
    case 5: r = ccosq(z); break;
    case 6: r = ctanq(z); break;
    case 7: r = csinhq(z); break;
    case 8: r = ccoshq(z); break;
    case 9: r = ctanhq(z); break;
    case 10: r = casinq(z); break;
    case 11: r = cacosq(z); break;
    case 12: r = catanq(z); break;
    case 13: r = casinhq(z); break;
    case 14: r = cacoshq(z); break;
    case 15: r = catanhq(z); break;
    case 16: r = cpowq(z, w); break;
    case 17: __real__ r = cabsq(z); __imag__ r = 0; break;
    default: __real__ r = cargq(z); __imag__ r = 0; break;
  }
  *ore = (double) __real__ r;
  *oim = (double) __imag__ r;
}
