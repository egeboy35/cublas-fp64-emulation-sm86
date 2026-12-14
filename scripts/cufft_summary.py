import sys, math
def load(p):
    d = {}
    for line in open(p):
        if line.startswith('#') or 'DONE' in line: continue
        f = line.split()
        if len(f) == 5:
            d[int(f[0])] = [float(x) for x in f[1:]]
        else:
            d[int(f[0])] = f[1:]
    return d
a = load('/mnt/c/Users/egeme/cuda135-lab/repo/results/e31_cufft_13.3.txt')
b = load('/mnt/c/Users/egeme/cuda135-lab/repo/results/e31_cufft_13.5.1.txt')
print('sizes', len(a), len(b))
names = ['c2c', 'r2c', 'c2r', 'z2z_vs_naive']
for i, nm in enumerate(names):
    for lab, d in (('13.3', a), ('13.5.1', b)):
        vals = [(v[i] / max(1.0, math.log2(n)), n, v[i]) for n, v in d.items() if isinstance(v, list) and isinstance(v[i], float) and v[i] >= 0]
        vals.sort(reverse=True)
        print(f'{nm:13s} {lab:7s} worst (err/log2 n): ' + ', '.join(f'n={n}:{e:.2e}' for _, n, e in vals[:6]))
# regressions: 13.5.1 error much larger than 13.3
reg = []
for n in a:
    if n in b and isinstance(a[n], list) and isinstance(b[n], list):
        for i in range(3):
            x, y = a[n][i], b[n][i]
            if x > 0 and y > 4 * x and y > 1e-6: reg.append((y / x, n, names[i], x, y))
reg.sort(reverse=True)
print('13.5.1 / 13.3 error ratio > 4 (and > 1e-6):', len(reg))
for r in reg[:15]: print(f'  n={r[1]} {r[2]}: 13.3 {r[3]:.2e} -> 13.5.1 {r[4]:.2e} ({r[0]:.1f}x)')
odd = [(n, v) for d in (a, b) for n, v in d.items() if not isinstance(v, list)]
print('non-numeric lines:', odd[:10])
