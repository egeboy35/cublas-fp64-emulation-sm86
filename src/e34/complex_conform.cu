// libcu++ device complex transcendentals vs the host C++ standard library. For a grid of z and a set of
// Annex-G special values, compute cuda::std::f(z) on the device and std::f(z) on the host and compare.
// Finite grid: flag relative error above 1e-12 (catches gross errors like a wrong constant, not 1-2 ulp).
// Special values: exact bitwise compare (NaN treated equal to NaN). A mismatch is a libcu++ conformance bug.
#include <cuda/std/complex>
#include <cuda_runtime.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

using cz = cuda::std::complex<double>;
using hz = std::complex<double>;

enum Fn { EXP, LOG, SQRT, SIN, COS, TAN, SINH, COSH, TANH, ASIN, ACOS, ATAN, ASINH, ACOSH, ATANH, NF };
const char* fname[NF] = {"exp","log","sqrt","sin","cos","tan","sinh","cosh","tanh","asin","acos","atan","asinh","acosh","atanh"};

__host__ __device__ cz apply_c(int f, cz z){
  switch(f){
    case EXP: return cuda::std::exp(z); case LOG: return cuda::std::log(z); case SQRT: return cuda::std::sqrt(z);
    case SIN: return cuda::std::sin(z); case COS: return cuda::std::cos(z); case TAN: return cuda::std::tan(z);
    case SINH: return cuda::std::sinh(z); case COSH: return cuda::std::cosh(z); case TANH: return cuda::std::tanh(z);
    case ASIN: return cuda::std::asin(z); case ACOS: return cuda::std::acos(z); case ATAN: return cuda::std::atan(z);
    case ASINH: return cuda::std::asinh(z); case ACOSH: return cuda::std::acosh(z); default: return cuda::std::atanh(z);
  }
}
static hz apply_h(int f, hz z){
  switch(f){
    case EXP: return std::exp(z); case LOG: return std::log(z); case SQRT: return std::sqrt(z);
    case SIN: return std::sin(z); case COS: return std::cos(z); case TAN: return std::tan(z);
    case SINH: return std::sinh(z); case COSH: return std::cosh(z); case TANH: return std::tanh(z);
    case ASIN: return std::asin(z); case ACOS: return std::acos(z); case ATAN: return std::atan(z);
    case ASINH: return std::asinh(z); case ACOSH: return std::acosh(z); default: return std::atanh(z);
  }
}

__global__ void run(const double2* in, double2* out, const int* fn, int ntot){
  int i = blockIdx.x*blockDim.x + threadIdx.x; if(i>=ntot) return;
  cz z(in[i].x, in[i].y); cz r = apply_c(fn[i], z);
  out[i].x = r.real(); out[i].y = r.imag();
}

int main(){
  std::vector<double2> in; std::vector<int> fn;
  // finite grid
  double vals[] = {-3.5,-1.25,-0.5,-0.1,0.0,0.1,0.5,1.25,3.5,7.0};
  for(int f=0; f<NF; ++f)
    for(double re : vals) for(double im : vals){ in.push_back({re,im}); fn.push_back(f); }
  int gridN = (int)in.size();
  // special values per Annex G
  double inf=INFINITY, nan=NAN;
  double sv[] = {0.0,-0.0,1.0,-1.0,inf,-inf,nan};
  for(int f=0; f<NF; ++f)
    for(double re : sv) for(double im : sv){ in.push_back({re,im}); fn.push_back(f); }
  int ntot=(int)in.size();

  double2 *d_in,*d_out; int* d_fn;
  cudaMalloc(&d_in,sizeof(double2)*ntot); cudaMalloc(&d_out,sizeof(double2)*ntot); cudaMalloc(&d_fn,sizeof(int)*ntot);
  cudaMemcpy(d_in,in.data(),sizeof(double2)*ntot,cudaMemcpyHostToDevice);
  cudaMemcpy(d_fn,fn.data(),sizeof(int)*ntot,cudaMemcpyHostToDevice);
  run<<<(ntot+127)/128,128>>>(d_in,d_out,d_fn,ntot);
  cudaDeviceSynchronize();
  std::vector<double2> out(ntot); cudaMemcpy(out.data(),d_out,sizeof(double2)*ntot,cudaMemcpyDeviceToHost);

  auto bits=[](double x){ long long b; __builtin_memcpy(&b,&x,8); return b; };
  auto same=[&](double a,double b){ if(std::isnan(a)&&std::isnan(b)) return true; return bits(a)==bits(b); };
  int fin_flag=0, sv_flag=0, shown=0;
  for(int i=0;i<ntot;++i){
    hz h = apply_h(fn[i], hz(in[i].x,in[i].y));
    double dr=out[i].x, di=out[i].y, hr=h.real(), hi=h.imag();
    bool special = i>=gridN;
    if(!special){
      double rel = (std::hypot(dr-hr,di-hi))/(std::hypot(hr,hi)+1e-300);
      if(std::isnan(dr)!=std::isnan(hr) || std::isnan(di)!=std::isnan(hi) || rel>1e-12){
        ++fin_flag; if(shown++<25) printf("FIN  %-6s z=(%.3g,%.3g): dev=(%.4g,%.4g) host=(%.4g,%.4g) rel=%.2g\n",fname[fn[i]],in[i].x,in[i].y,dr,di,hr,hi,rel);
      }
    } else {
      if(!same(dr,hr) || !same(di,hi)){
        ++sv_flag; if(shown++<40) printf("SPEC %-6s z=(%g,%g): dev=(%g,%g) host=(%g,%g)\n",fname[fn[i]],in[i].x,in[i].y,dr,di,hr,hi);
      }
    }
  }
  printf("grid points=%d special=%d | finite-mismatch=%d special-mismatch=%d\n",gridN,ntot-gridN,fin_flag,sv_flag);
  return 0;
}
