#include <cuda_runtime.h>
#include <cusolverSp.h>
#include <cusparse.h>
#include <stdio.h>
int main() {
  // A = tridiag(-1, 4, -1), n = 3, with row and column 1 set to 0 (kept as explicit zeros): singular at index 1
  int rp[4] = {0, 2, 5, 7}, ci[7] = {0, 1, 0, 1, 2, 1, 2};
  double v[7] = {4, 0, 0, 0, 0, 0, 4}, b[3] = {1, 1, 1}, x[3];
  cusolverSpHandle_t h; cusolverSpCreate(&h);
  cusparseMatDescr_t d; cusparseCreateMatDescr(&d); // general, base 0
  int *drp, *dci; double *dv, *db, *dx; int s_dev = -77, s_host = -77, s_qr = -77;
  cudaMalloc(&drp, 16); cudaMalloc(&dci, 28); cudaMalloc(&dv, 56); cudaMalloc(&db, 24); cudaMalloc(&dx, 24);
  cudaMemcpy(drp, rp, 16, cudaMemcpyHostToDevice); cudaMemcpy(dci, ci, 28, cudaMemcpyHostToDevice);
  cudaMemcpy(dv, v, 56, cudaMemcpyHostToDevice); cudaMemcpy(db, b, 24, cudaMemcpyHostToDevice);
  cusolverSpDcsrlsvchol(h, 3, 7, d, dv, drp, dci, db, 1e-12, 0, dx, &s_dev);
  cusolverSpDcsrlsvcholHost(h, 3, 7, d, v, rp, ci, b, 1e-12, 0, x, &s_host);
  cusolverSpDcsrlsvqr(h, 3, 7, d, dv, drp, dci, db, 1e-12, 0, dx, &s_qr);
  printf("singularity: csrlsvchol (device) %d, csrlsvcholHost %d, csrlsvqr (device) %d (expected 1 for all)\n", s_dev, s_host, s_qr);
}
