# Independent C++26 [rand.eng.philox] reference with Python integers (any word size).
def philox(w, n, r, consts, seed=20111115, count=10000):
    mask = (1 << w) - 1
    M, C = consts[0::2], consts[1::2]
    X = [0] * n
    K = [seed & mask] + [0] * (n // 2 - 1)
    i, Y, out = n - 1, [0] * n, []
    for _ in range(count):
        i += 1
        if i == n:
            S, Kk = X[:], K[:]
            for _r in range(r):
                if n == 2:
                    p = S[0] * M[0]
                    S = [(p >> w) ^ Kk[0] ^ S[1], p & mask]
                    Kk[0] = (Kk[0] + C[0]) & mask
                else:
                    V = [S[2], S[1], S[0], S[3]]
                    p0, p2 = V[0] * M[0], V[2] * M[1]
                    S = [(p0 >> w) ^ Kk[0] ^ V[1], p0 & mask, (p2 >> w) ^ Kk[1] ^ V[3], p2 & mask]
                    Kk = [(Kk[0] + C[0]) & mask, (Kk[1] + C[1]) & mask]
            Y = S
            z = (sum(X[j] << (w * j) for j in range(n)) + 1) & ((1 << (w * n)) - 1)
            X = [(z >> (w * j)) & mask for j in range(n)]
            i = 0
        out.append(Y[i])
    return out

# validation against the values in the standard
assert philox(32, 4, 10, [0xCD9E8D57, 0x9E3779B9, 0xD2511F53, 0xBB67AE85])[-1] == 1955073260
assert philox(64, 4, 10, [0xCA5A826395121157, 0x9E3779B97F4A7C15, 0xD2E7470EE14C6C93, 0xBB67AE8584CAA73B])[-1] == 3409172418970261260
print("reference matches philox4x32 and philox4x64")

M128 = [0xD2E7470EE14C6C93CA5A826395121157, 0x9E3779B97F4A7C15BB67AE8584CAA73B,
        0xCA5A826395121157D2E7470EE14C6C93, 0xBB67AE8584CAA73B9E3779B97F4A7C15]
for (w, n) in [(128, 2), (128, 4), (100, 2), (100, 4)]:
    mask = (1 << w) - 1
    cs = [c & mask for c in M128[: 2 if n == 2 else 4]]
    o = philox(w, n, 10, cs)
    print(f"w={w} n={n} consts={[hex(c) for c in cs]} first={hex(o[0])} 10000th={hex(o[-1])}")
