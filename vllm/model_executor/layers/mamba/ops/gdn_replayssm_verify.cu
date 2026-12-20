// v3 (v2b-based): v2c math on the v2b structure: 4-warp CTA per (req, v-head), each warp stages its 32 V rows of h0 through its own
// smem ring (chunks of 16 rows x 32 cols, STAGES deep, cp.async, XOR-swizzled 128 B rows, only __syncwarp), A fragments via LDS.128.
// The Y tile, epilogue and flush store are per-warp (a thread owns V column tid = a row of its own warp).
// -DMINB=4|5 (launch_bounds min CTAs/SM), -DNOEPI (trivial epilogue, timing only), -DNOFOLD (trivial flush decay, timing only).
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#ifndef MINB
#define MINB 5
#endif
#ifndef STAGES
#define STAGES 2
#endif
typedef uint32_t u32;
constexpr int H = 16, HV = 32, K = 128, V = 128;  // ring length R is runtime (p.R): B + 1 + num_spec
constexpr int XS = 132, DS = 136;  // padded smem strides (words)
__device__ __forceinline__ int rmod_r(int x, int R) { return x >= R ? (x >= 2 * R ? x - 2 * R : x - R) : x; }  // x < 3R
#define rmod(x) rmod_r((x), R)

__device__ __forceinline__ float ldparam(const void* p, int i, int bf16) {
  return bf16 ? __bfloat162float(((const __nv_bfloat16*)p)[i]) : ((const float*)p)[i];
}
struct P {
  const __nv_bfloat16* qkv; const __nv_bfloat16* a; const __nv_bfloat16* b; const void* A_log; const void* dt_bias; int param_bf16;
  float* state; float* d; float* k; float* g;
  const int* ring_start; const int* ncom; const int* slots; const int* cu;
  __nv_bfloat16* out;
  long long s_slot, s_rs, s_nc, s_qkv, s_a, s_b, s_state, s_d, s_k, s_g;
  float scale; int window; int R;
};

__device__ __forceinline__ u32 cvt_tf32(float x) { u32 r; asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(r) : "f"(x)); return r; }
__device__ __forceinline__ void mma_tf32(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// m16n8k8 tf32x3: A rows (g, g+8) x cols (t4, t4+4) = (a0,a1,a2,a3); B (k=t4,t4+4; n=g) = (b0,b1); C (g|g+8, 2*t4+{0,1})
#ifndef CVTSPLIT
// tf32 hi/lo split by truncation (1 LOP + 1 FADD per element, exact residual; the tensor core ignores the low 13 mantissa bits of lo)
__device__ __forceinline__ u32 hi_tr(float x) { return __float_as_uint(x) & 0xffffe000u; }
__device__ __forceinline__ u32 lo_tr(float x, u32 h) { return __float_as_uint(x - __uint_as_float(h)); }
#else
__device__ __forceinline__ u32 hi_tr(float x) { return cvt_tf32(x); }
__device__ __forceinline__ u32 lo_tr(float x, u32 h) { return cvt_tf32(x - __uint_as_float(h)); }
#endif
__device__ __forceinline__ void mma3(float* c, float a0, float a1, float a2, float a3, float b0, float b1) {
  u32 h0 = hi_tr(a0), h1 = hi_tr(a1), h2 = hi_tr(a2), h3 = hi_tr(a3), g0 = hi_tr(b0), g1 = hi_tr(b1);
  u32 l0 = lo_tr(a0, h0), l1 = lo_tr(a1, h1), l2 = lo_tr(a2, h2), l3 = lo_tr(a3, h3);
  u32 m0 = lo_tr(b0, g0), m1 = lo_tr(b1, g1);
  mma_tf32(c, l0, l1, l2, l3, g0, g1);
  mma_tf32(c, h0, h1, h2, h3, m0, m1);
  mma_tf32(c, h0, h1, h2, h3, g0, g1);
}
__device__ __forceinline__ float4 ldg4(const float4* p) {
  float4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3},[%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ float bf_lo(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(u32 x) { return __uint_as_float(x & 0xffff0000u); }

// ---- fragment helpers (lane = g*4+t4; vrow = first V row of the 16-row M-tile) ----
// piece 4, chunk c: acc[v, x] += h0[v, 16c..16c+15] . Xs[x, 16c..]^T   (A = h0 regs a0 (row g) / a1 (row g+8))
__device__ __forceinline__ void h0x_chunk(float* acc, const float4& A0c, const float4& A1c, const float (*Xs)[XS], int c, int g, int t4) {
  float4 xv = *(const float4*)&Xs[g][16 * c + 4 * t4];
  const float av0[4] = {A0c.x, A0c.y, A0c.z, A0c.w}, av1[4] = {A1c.x, A1c.y, A1c.z, A1c.w};
  const float xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
  for (int q = 0; q < 2; q++) mma3(acc, av0[2 * q], av1[2 * q], av0[2 * q + 1], av1[2 * q + 1], xx[2 * q], xx[2 * q + 1]);
}
// piece 3, chunk c: hx[j,x] += Ks[j, chunk] . Xs[x, chunk];  xxa[xr,xc] += Xs[xr, chunk] . Xs[xc, chunk] (rows 8..15 zero)
__device__ __forceinline__ void hx_xx_chunk(float* hx, float* xxa, const float (*Ks)[XS], const float (*Xs)[XS], int c, int g, int t4) {
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const int kk = 16 * c + 4 * t4 + 2 * q;
    float2 k0 = *(const float2*)&Ks[g][kk], k1 = *(const float2*)&Ks[g + 8][kk], xb = *(const float2*)&Xs[g][kk];
    mma3(hx, k0.x, k1.x, k0.y, k1.y, xb.x, xb.y);
    mma3(xxa, xb.x, 0.f, xb.y, 0.f, xb.x, xb.y);
  }
}
// piece 5 / 9 A operand: D^T[v, j0..j0+7] from the d-history smem (v = vrow+g, +8)
__device__ __forceinline__ void dT_frag(float* a, const float (*Ds)[DS], int j0, int vrow, int g, int t4) {
  a[0] = Ds[j0 + t4][vrow + g]; a[1] = Ds[j0 + t4][vrow + g + 8]; a[2] = Ds[j0 + t4 + 4][vrow + g]; a[3] = Ds[j0 + t4 + 4][vrow + g + 8];
}
// piece 9, chunk c: h0 regs (A0c,A1c) <- dec*h0 + D^T . (cj * K_hist[:, chunk]); the 16 chunk columns map n -> 16c+4(n>>1)+2q+(n&1)
__device__ __forceinline__ void fold_chunk(float4& A0c, float4& A1c, float dec, const float (*af)[4], int njs, const float (*Ks)[XS],
                                           const float* Cj, int c, int g, int t4) {
  float cq[2][4];
  cq[0][0] = dec * A0c.x; cq[0][1] = dec * A0c.y; cq[0][2] = dec * A1c.x; cq[0][3] = dec * A1c.y;
  cq[1][0] = dec * A0c.z; cq[1][1] = dec * A0c.w; cq[1][2] = dec * A1c.z; cq[1][3] = dec * A1c.w;
#pragma unroll
  for (int js = 0; js < 2; js++) {
    if (js < njs) {
      const int j0 = 8 * js;
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const int kc = 16 * c + 4 * (g >> 1) + 2 * q + (g & 1);
        mma3(cq[q], af[js][0], af[js][1], af[js][2], af[js][3], Ks[j0 + t4][kc] * Cj[j0 + t4], Ks[j0 + t4 + 4][kc] * Cj[j0 + t4 + 4]);
      }
    }
  }
  A0c = make_float4(cq[0][0], cq[0][1], cq[1][0], cq[1][1]);
  A1c = make_float4(cq[0][2], cq[0][3], cq[1][2], cq[1][3]);
}


// h0x with the X columns pre-scaled by eg = exp(Gx[x]) (x = g of this lane): acc[v,x] += eg_x * (h0[v, chunk] . X[x, chunk])
__device__ __forceinline__ void h0x_chunk_e(float* acc, const float4& A0c, const float4& A1c, const float (*Xs)[XS], int c, float eg, int g, int t4) {
  float4 xv = *(const float4*)&Xs[g][16 * c + 4 * t4];
  const float av0[4] = {A0c.x, A0c.y, A0c.z, A0c.w}, av1[4] = {A1c.x, A1c.y, A1c.z, A1c.w};
  const float xx[4] = {xv.x * eg, xv.y * eg, xv.z * eg, xv.w * eg};
#pragma unroll
  for (int q = 0; q < 2; q++) mma3(acc, av0[2 * q], av1[2 * q], av0[2 * q + 1], av1[2 * q + 1], xx[2 * q], xx[2 * q + 1]);
}

__device__ __forceinline__ void split4(u32* ah, u32* al, const float* a) {
#pragma unroll
  for (int i = 0; i < 4; i++) { ah[i] = hi_tr(a[i]); al[i] = lo_tr(a[i], ah[i]); }
}
__device__ __forceinline__ void mma3p(float* c, const u32* ah, const u32* al, float b0, float b1) {
  u32 g0 = hi_tr(b0), g1 = hi_tr(b1);
  u32 m0 = lo_tr(b0, g0), m1 = lo_tr(b1, g1);
  mma_tf32(c, al[0], al[1], al[2], al[3], g0, g1);
  mma_tf32(c, ah[0], ah[1], ah[2], ah[3], m0, m1);
  mma_tf32(c, ah[0], ah[1], ah[2], ah[3], g0, g1);
}
// flush fold on a chunk held in registers (pre-split A = D^T hi/lo; B = cj*K_hist from smem, split on the fly)
__device__ __forceinline__ void fold_chunk3(float4& A0c, float4& A1c, float dec, const u32 (*ah)[4], const u32 (*al)[4], int njs,
                                            const float (*Ks)[XS], const float* Cj, int c, int g, int t4) {
  float cq[2][4];
  cq[0][0] = dec * A0c.x; cq[0][1] = dec * A0c.y; cq[0][2] = dec * A1c.x; cq[0][3] = dec * A1c.y;
  cq[1][0] = dec * A0c.z; cq[1][1] = dec * A0c.w; cq[1][2] = dec * A1c.z; cq[1][3] = dec * A1c.w;
#pragma unroll
  for (int js = 0; js < 2; js++) {
    if (js < njs) {
      const int j0 = 8 * js;
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const int kc = 16 * c + 4 * (g >> 1) + 2 * q + (g & 1);
        mma3p(cq[q], ah[js], al[js], Ks[j0 + t4][kc] * Cj[j0 + t4], Ks[j0 + t4 + 4][kc] * Cj[j0 + t4 + 4]);
      }
    }
  }
  A0c = make_float4(cq[0][0], cq[0][1], cq[1][0], cq[1][1]);
  A1c = make_float4(cq[0][2], cq[0][3], cq[1][2], cq[1][3]);
}
// exact-B h0x: X is raw bf16 (exact in tf32), only A (h0) is split: 2 mma per k8 step
__device__ __forceinline__ void h0x_chunk_x(float* acc, const float4& A0c, const float4& A1c, const float (*Xs)[XS], int c, int g, int t4) {
  float4 xv = *(const float4*)&Xs[g][16 * c + 4 * t4];
  const float av0[4] = {A0c.x, A0c.y, A0c.z, A0c.w}, av1[4] = {A1c.x, A1c.y, A1c.z, A1c.w};
  const float xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const float a0 = av0[2 * q], a1 = av1[2 * q], a2 = av0[2 * q + 1], a3 = av1[2 * q + 1];
    u32 h0 = hi_tr(a0), h1 = hi_tr(a1), h2 = hi_tr(a2), h3 = hi_tr(a3);
    u32 l0 = lo_tr(a0, h0), l1 = lo_tr(a1, h1), l2 = lo_tr(a2, h2), l3 = lo_tr(a3, h3);
    const u32 b0 = __float_as_uint(xx[2 * q]), b1 = __float_as_uint(xx[2 * q + 1]);
    mma_tf32(acc, l0, l1, l2, l3, b0, b1);
    mma_tf32(acc, h0, h1, h2, h3, b0, b1);
  }
}
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool valid) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

constexpr int SLOTF = 16 * 32;  // floats per ring slot: 16 rows x 32 cols, rows XOR-swizzled in float4 units
constexpr int YW = 36;          // per-warp Y tile row stride (bank-conflict-free)

__global__ void __launch_bounds__(128, MINB) gdn_replayssm_verify_sm100_kernel(const P p) {
  extern __shared__ __align__(16) float ring_all[];
  __shared__ __align__(16) float Xs[8][XS];
  __shared__ __align__(16) float Ks[16][XS];
  __shared__ __align__(16) float Ds[16][DS];
  __shared__ float Ws[8][16], XXs[8][8];
  __shared__ float Nm[8];
  __shared__ float Gx[4], Gl[4], Bt[4], Ghs[16], Cj[16], Gst;
  const int item = blockIdx.x, tid = threadIdx.x;
  const int w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int n = item / HV, hv = item % HV, kh = hv >> 1;
  float* ring = ring_all + w * STAGES * SLOTF;

  const long long bos = p.cu[n];
  const long long eos = p.cu[n + 1];
  const int slot = p.slots[(long long)n * p.s_slot];
  const int ntok = (int)(eos - bos);
  if (ntok <= 0) return;
  uint2 xq = make_uint2(0, 0), xk = xq;
  if (w < ntok) {
    const __nv_bfloat16* xp = p.qkv + (bos + w) * p.s_qkv + lane * 4;
    xq = *(const uint2*)(xp + (long long)kh * K);
    xk = *(const uint2*)(xp + (long long)(H + kh) * K);
  }
  if (slot == 0) {
    for (int idx = tid; idx < ntok * 64; idx += 128) {
      int t = idx >> 6;
      ((u32*)p.out)[((((bos + t) * HV + hv) * V) >> 1) + (idx & 63)] = 0u;
    }
    return;
  }
  float* h0 = p.state + (long long)slot * p.s_state + (long long)hv * (V * K);
  // chunk ci: M-tile ci>>2, cols 32*(ci&3)..+31. lane copies float4 f=lane&7 of rows (lane>>3)+4*it
  float* const gbase = h0 + (size_t)(32 * w + (lane >> 3)) * 128 + 4 * (lane & 7);
  float* const sbase = ring + (lane >> 3) * 32 + 4 * ((lane & 7) ^ (((lane >> 3) & 1) << 2));
  auto gptr = [&](int ci, int it) -> float* { return gbase + (16 * (ci >> 2) + 4 * it) * 128 + 32 * (ci & 3); };
  auto issue = [&](int ci) {
    if (ci < 8) {
#pragma unroll
      for (int it = 0; it < 4; it++) cp16(sbase + (ci % STAGES) * SLOTF + it * 4 * 32, gptr(ci, it));
    }
    cp_commit();
  };
#pragma unroll
  for (int ci = 0; ci < STAGES; ci++) issue(ci);
#ifdef PF
  if (lane == 0)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(h0 + (size_t)(32 * w) * 128), "r"(16384) : "memory");
#endif

  const int start = p.ring_start[(long long)slot * p.s_rs];
  const int committed = p.ncom[(long long)slot * p.s_nc];
  const int R = p.R;
  const bool flush = committed + ntok > p.window;
  const long long gb = (long long)slot * p.s_g + (long long)hv * R;
  const long long db = (long long)slot * p.s_d + (long long)hv * R * V;
  const long long kb = (long long)slot * p.s_k + (long long)kh * R * K;

#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int j = w + 4 * r;
    const bool ok = j < committed;
    const int rr = ok ? rmod(start + j) : 0;
    cp16z(&Ds[j][4 * lane], p.d + db + (long long)rr * V + 4 * lane, ok);
    cp16z(&Ks[j][4 * lane], p.k + kb + (long long)rr * K + 4 * lane, ok);
  }
  cp_commit();
  Ws[tid >> 4][tid & 15] = 0.f;
  if (tid < 64) XXs[tid >> 3][tid & 7] = 0.f;

  if (w == 3) {  // piece 1: gates
    float gh = 0.f;
    if (lane < committed) gh = p.g[gb + rmod(start + lane)];
    float gs = 0.f;
    if (committed > 0) gs = p.g[gb + rmod(start + committed + R - 1)];
    float gt = 0.f, bt = 0.f;
    if (lane < ntok) {
      const long long row = bos + lane;
      float xa = __bfloat162float(p.a[row * p.s_a + hv]) + ldparam(p.dt_bias, hv, p.param_bf16 & 2);
      float sp = xa <= 20.f ? logf(1.f + expf(xa)) : xa;
      gt = -expf(ldparam(p.A_log, hv, p.param_bf16 & 1)) * sp;
      bt = 1.f / (1.f + expf(-__bfloat162float(p.b[row * p.s_b + hv])));
    }
    float cs = gt;
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) { float u = __shfl_up_sync(0xffffffffu, cs, o); if (lane >= o) cs += u; }
    if (lane < 4) { Gl[lane] = cs; Gx[lane] = gs + cs; Bt[lane] = bt; }
    if (lane < 16) { Ghs[lane] = gh; Cj[lane] = lane < committed ? expf(gs - gh) : 0.f; }
    if (lane == 0) Gst = gs;
  }
#pragma unroll
  for (int isk = 0; isk < 2; isk++) {  // piece 2
    float4 x = make_float4(0, 0, 0, 0);
    if (w < ntok) {
      uint2 raw = isk ? xk : xq;
      x = make_float4(bf_lo(raw.x), bf_hi(raw.x), bf_lo(raw.y), bf_hi(raw.y));
      float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      float nm = rsqrtf(ss + 1e-6f) * (isk ? 1.f : p.scale);
      if (lane == 0) Nm[4 * isk + w] = nm;
      if (isk && (hv & 1) == 0)
        *(float4*)(p.k + kb + (long long)rmod(start + committed + w) * K + lane * 4) = make_float4(x.x * nm, x.y * nm, x.z * nm, x.w * nm);
    } else if (lane == 0) Nm[4 * isk + w] = 0.f;
    *(float4*)&Xs[4 * isk + w][lane * 4] = x;
  }
  cp_wait<0>();   // history (and the first h0 chunks) landed
  __syncthreads();

  {  // piece 3: k16 chunks w, w+4 per warp; partials accumulated into Ws / XXs with shared atomics
    float hx[4] = {0.f, 0.f, 0.f, 0.f}, xxa[4] = {0.f, 0.f, 0.f, 0.f};
#ifndef NOP3
    hx_xx_chunk(hx, xxa, Ks, Xs, w, g, t4);
    hx_xx_chunk(hx, xxa, Ks, Xs, w + 4, g, t4);
#else
    hx[0] = Ks[tid & 15][tid]; xxa[0] = Xs[tid & 7][tid];
#endif
    atomicAdd(&Ws[2 * t4][g], hx[0]); atomicAdd(&Ws[2 * t4 + 1][g], hx[1]);
    atomicAdd(&Ws[2 * t4][g + 8], hx[2]); atomicAdd(&Ws[2 * t4 + 1][g + 8], hx[3]);
    atomicAdd(&XXs[g][2 * t4], xxa[0]); atomicAdd(&XXs[g][2 * t4 + 1], xxa[1]);
  }
  __syncthreads();
  {
    const int x = tid >> 4, j = tid & 15;
    Ws[x][j] = j < committed ? expf(Gx[x & 3] - Ghs[j]) * Nm[x] * Ws[x][j] : 0.f;
    if (tid < 64) XXs[tid >> 3][tid & 7] *= Nm[tid >> 3] * Nm[tid & 7];
  }
  __syncthreads();

  const int njs = committed > 8 ? 2 : (committed > 0 ? 1 : 0);
  const float sc0 = Nm[2 * t4] * expf(Gx[(2 * t4) & 3]), sc1 = Nm[2 * t4 + 1] * expf(Gx[(2 * t4 + 1) & 3]);
  const float dec = expf(Gst);
  float acc[4], accH[4], y0[4];
  u32 ah[2][4], al[2][4];
  float vt4[4];
#pragma unroll
  for (int ci = 0; ci < 8; ci++) {
    const int mt = ci >> 2, cb = 2 * (ci & 3);
    const int vrow = 32 * w + 16 * mt;
    if ((ci & 3) == 0) {  // replay D^T W^T initializes the Y accumulators (needs no h0)
      acc[0] = acc[1] = acc[2] = acc[3] = 0.f; accH[0] = accH[1] = accH[2] = accH[3] = 0.f;
#pragma unroll
      for (int js = 0; js < 2; js++) {
        if (js < njs) {
          float af[4];
          dT_frag(af, Ds, 8 * js, vrow, g, t4);
          split4(ah[js], al[js], af);
#ifndef NOREP
          mma3p(acc, ah[js], al[js], Ws[g][8 * js + t4], Ws[g][8 * js + t4 + 4]);
#else
          acc[0] += af[0] + af[1] + af[2] + af[3] + Ws[g][8 * js + t4];
#endif
        }
      }
    }
    if (ci == 7) {  // epilogue operand v, issued early
#pragma unroll
      for (int t = 0; t < 4; t++) vt4[t] = t < ntok ? __bfloat162float(p.qkv[(bos + t) * p.s_qkv + 2 * H * K + hv * V + tid]) : 0.f;
    }
    cp_wait<STAGES - 1>();
    __syncwarp();
    const float* sl = ring + (ci % STAGES) * SLOTF;
    float4 a0[2], a1[2];
#pragma unroll
    for (int cc = 0; cc < 2; cc++) {
      const int f = (4 * cc + t4) ^ ((g & 1) << 2);
      a0[cc] = *(const float4*)(sl + g * 32 + 4 * f);
      a1[cc] = *(const float4*)(sl + (g + 8) * 32 + 4 * f);
    }
    __syncwarp();   // slot fully read: refill it
    issue(ci + STAGES);
#pragma unroll
    for (int cc = 0; cc < 2; cc++) h0x_chunk_x(accH, a0[cc], a1[cc], Xs, cb + cc, g, t4);
    if (flush) {
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
#ifndef NOFOLD
        fold_chunk3(a0[cc], a1[cc], dec, ah, al, njs, Ks, Cj, cb + cc, g, t4);
#else
        const float dd = committed > 0 ? __expf(Gst) : 1.f;
        a0[cc].x *= dd; a0[cc].y *= dd; a0[cc].z *= dd; a0[cc].w *= dd; a1[cc].x *= dd; a1[cc].y *= dd; a1[cc].z *= dd; a1[cc].w *= dd;
#endif
        float* gp = h0 + (size_t)(vrow + g) * 128 + 32 * (ci & 3) + 16 * cc + 4 * t4;
        *(float4*)gp = a0[cc];
        *(float4*)(gp + 8 * 128) = a1[cc];
      }
    }
    if ((ci & 3) == 3) {
      acc[0] += sc0 * accH[0]; acc[1] += sc1 * accH[1]; acc[2] += sc0 * accH[2]; acc[3] += sc1 * accH[3];
      if (mt == 0) { y0[0] = acc[0]; y0[1] = acc[1]; y0[2] = acc[2]; y0[3] = acc[3]; }
    }
  }
  // per-warp Y tile in this warp's own ring region (all its cp.async are done; slots no longer read after the syncwarp)
  cp_wait<0>();
  __syncwarp();
  float* Yw = ring;  // [8][YW]
  {
    Yw[(2 * t4) * YW + g] = y0[0]; Yw[(2 * t4 + 1) * YW + g] = y0[1]; Yw[(2 * t4) * YW + g + 8] = y0[2]; Yw[(2 * t4 + 1) * YW + g + 8] = y0[3];
    Yw[(2 * t4) * YW + 16 + g] = acc[0]; Yw[(2 * t4 + 1) * YW + 16 + g] = acc[1];
    Yw[(2 * t4) * YW + 24 + g] = acc[2]; Yw[(2 * t4 + 1) * YW + 24 + g] = acc[3];
  }
  __syncwarp();

#ifndef NOEPI
  {  // pieces 6/7/8: thread = V column tid (a row of this warp's own tile)
    const int v = tid, vl = lane;
    float Dd[4], e[4][4];
    const float gg[4] = {Gx[0], Gx[1], Gx[2], Gx[3]};
#pragma unroll
    for (int t = 0; t < 4; t++) {
      float a2 = Bt[t] * (vt4[t] - Yw[(4 + t) * YW + vl]);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        if (s < t) { e[t][s] = expf(gg[t] - gg[s]); a2 -= Bt[t] * XXs[4 + t][4 + s] * e[t][s] * Dd[s]; }
      }
      Dd[t] = a2;
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
      if (t < ntok) {
        float o = Yw[t * YW + vl];
        float qn = XXs[t][4 + t] * Dd[t];
#pragma unroll
        for (int s = 0; s < 4; s++) if (s < t) qn += XXs[t][4 + s] * e[t][s] * Dd[s];
        o += qn;
        p.out[((bos + t) * HV + hv) * V + v] = __float2bfloat16_rn(o);
        p.d[db + (long long)rmod(start + committed + t) * V + v] = Dd[t];
      }
    }
  }
  if (tid < ntok) p.g[gb + rmod(start + committed + tid)] = flush ? Gl[tid] : Gx[tid];
#else
  {
    float s = Gx[0] + Gl[1] + Bt[2] + Ghs[3] + Cj[4] + Gst + Ws[tid & 7][tid & 15] + XXs[tid & 7][(tid >> 3) & 7] + vt4[0];
    for (int t = 0; t < 4; t++) if (t < ntok) {
      float o = Yw[t * YW + lane];
      if (s == 12345.f) o += 1.f;
      p.out[((bos + t) * HV + hv) * V + tid] = __float2bfloat16_rn(o);
      p.d[db + (long long)rmod(start + committed + t) * V + tid] = Yw[(4 + t) * YW + lane];
    }
    if (tid < ntok) p.g[gb + rmod(start + committed + tid)] = (flush ? 0.f : Gst) - 0.1f * (tid + 1);
  }
#endif
}

extern "C" int verify_launch(const void* qkv, const void* a, const void* b, const void* A_log, const void* dt_bias, void* state, void* d,
                             void* k, void* g, const void* ring_start, const void* ncom, const void* slots, const void* cu, void* out,
                             long long s_slot, long long s_rs, long long s_nc, long long s_qkv, long long s_a, long long s_b,
                             long long s_state, long long s_d, long long s_k, long long s_g, float scale, int window, int N,
                             int param_bf16, int R, void* stream) {
  P p{(const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b, A_log, dt_bias, param_bf16,
      (float*)state, (float*)d, (float*)k, (float*)g, (const int*)ring_start, (const int*)ncom, (const int*)slots, (const int*)cu,
      (__nv_bfloat16*)out, s_slot, s_rs, s_nc, s_qkv, s_a, s_b, s_state, s_d, s_k, s_g, scale, window, R};
  constexpr int DYN = 4 * STAGES * SLOTF * 4;
  if (DYN > 48 * 1024) cudaFuncSetAttribute(gdn_replayssm_verify_sm100_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
  gdn_replayssm_verify_sm100_kernel<<<N * HV, 128, DYN, (cudaStream_t)stream>>>(p);
  return (int)cudaGetLastError();
}
extern "C" int verify_occupancy() {
  int nb = 0;
  constexpr int DYN = 4 * STAGES * SLOTF * 4;
  if (DYN > 48 * 1024) cudaFuncSetAttribute(gdn_replayssm_verify_sm100_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gdn_replayssm_verify_sm100_kernel, 128, DYN);
  return nb;
}
