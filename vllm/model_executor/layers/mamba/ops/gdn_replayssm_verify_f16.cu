// v5: v4 (tight smem, deterministic piece 3, 6 CTA/SM) + 16-bit checkpoint variant.
// CTA = 4 warps per (request, v-head); each warp stages its 32 V rows of h0 through its own cp.async smem ring.
//  S16=false: fp32 h0, tf32 split mma (v4 exactly).  S16=true: fp16 h0 (exact in fp16 mma), X (raw bf16) converted to fp16
//  (exact) in the B fragment, ONE fp16 mma m16n8k16 per product.  R16: d/k rings are fp16 (else fp32).
// -DMINB=n (launch bounds), -DSTAGES=n, -DFOLDH (R16: fold as one fp16 mma per (span,q)).
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>
#ifndef NO_FOLDH
#define FOLDH 1
#endif
#ifndef NO_XSW
#define XSW 1
#endif
#ifndef MINB
#define MINB 6
#endif
#ifndef STAGES
#define STAGES 2
#endif
typedef uint32_t u32;
constexpr int H = 16, HV = 32, K = 128, V = 128;  // ring length R is runtime (p.R): B + 1 + num_spec
// unpadded 128-word rows with XOR swizzles: X/K rows swizzle float4 bit2 by row&1, D rows swizzle by (row&3)<<3
__device__ __forceinline__ int xi(int r, int c) { return r * 128 + (c ^ ((r & 1) << 4)); }
// X rows for the fp16 variants: swizzle by 16 B unit bit 0 so that the (g, t4) fragment loads of 2 adjacent units are conflict free
template <bool S16> __device__ __forceinline__ int xsi(int r, int c) {
#ifdef XSW
  if (S16) return r * 128 + (c ^ ((r & 1) << 2));
#endif
  return xi(r, c);
}
__device__ __forceinline__ int di(int r, int c) { return r * 128 + (c ^ ((r & 3) << 3)); }
__device__ __forceinline__ int rmod_r(int x, int R) { return x >= R ? (x >= 2 * R ? x - 2 * R : x - R) : x; }  // x < 3R
#define rmod(x) rmod_r((x), R)
__device__ __forceinline__ float ldparam(const void* p, int i, int bf16) {
  return bf16 ? __bfloat162float(((const __nv_bfloat16*)p)[i]) : ((const float*)p)[i];
}

struct P {
  const __nv_bfloat16* qkv; const __nv_bfloat16* a; const __nv_bfloat16* b; const void* A_log; const void* dt_bias; int param_bf16;
  void* state; void* d; void* k; float* g;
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
// m16n8k16 fp16 (fp32 accumulate): A regs a0 (row g, k 2t4..+1) a1 (row g+8, same k) a2 (row g, k 2t4+8..+9) a3 (row g+8); B (k same, n=g)
__device__ __forceinline__ void mma_f16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 pack_h2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 pack_h2s(float lo, float hi) { u32 r; asm("cvt.rn.satfinite.f16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
template <class T> __device__ __forceinline__ T st_ring(float x);
template <> __device__ __forceinline__ float st_ring<float>(float x) { return x; }
template <> __device__ __forceinline__ __half st_ring<__half>(float x) { return __float2half_rn(x); }
__device__ __forceinline__ float2 unpack_h2(u32 w) { return __half22float2(*(const __half2*)&w); }

// tf32 hi/lo split by truncation (1 LOP + 1 FADD per element, exact residual; the tensor core ignores the low 13 mantissa bits of lo)
__device__ __forceinline__ u32 hi_tr(float x) { return __float_as_uint(x) & 0xffffe000u; }
__device__ __forceinline__ u32 lo_tr(float x, u32 h) { return __float_as_uint(x - __uint_as_float(h)); }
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
// piece 3, chunk c: hx[j,x] += Ks[j, chunk] . Xs[x, chunk];  xxa[xr,xc] += Xs[xr, chunk] . Xs[xc, chunk] (rows 8..15 zero)
template <bool S16>
__device__ __forceinline__ void hx_xx_chunk(float* hx, float* xxa, const float* Ks, const float* Xs, int c, int g, int t4) {
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const int kk = 16 * c + 4 * t4 + 2 * q;
    float2 k0 = *(const float2*)&Ks[xi(g, kk)], k1 = *(const float2*)&Ks[xi(g + 8, kk)], xb = *(const float2*)&Xs[xsi<S16>(g, kk)];
    mma3(hx, k0.x, k1.x, k0.y, k1.y, xb.x, xb.y);
    mma3(xxa, xb.x, 0.f, xb.y, 0.f, xb.x, xb.y);
  }
}
// piece 5 / 9 A operand: D^T[v, j0..j0+7] from the d-history smem (v = vrow+g, +8)
__device__ __forceinline__ void dT_frag(float* a, const float* Ds, int j0, int vrow, int g, int t4) {
  a[0] = Ds[di(j0 + t4, vrow + g)]; a[1] = Ds[di(j0 + t4, vrow + g + 8)]; a[2] = Ds[di(j0 + t4 + 4, vrow + g)]; a[3] = Ds[di(j0 + t4 + 4, vrow + g + 8)];
}
__device__ __forceinline__ void split4(u32* ah, u32* al, const float* a) {
#pragma unroll
  for (int i = 0; i < 4; i++) { ah[i] = hi_tr(a[i]); al[i] = lo_tr(a[i], ah[i]); }
}
// A pre-split (hi/lo) x B split on the fly.  EXACTA: A values are exactly tf32 (from fp16 rings), so the lo(A) mma is dropped.
template <bool EXACTA>
__device__ __forceinline__ void mma3p(float* c, const u32* ah, const u32* al, float b0, float b1) {
  u32 g0 = hi_tr(b0), g1 = hi_tr(b1);
  u32 m0 = lo_tr(b0, g0), m1 = lo_tr(b1, g1);
  if (!EXACTA) mma_tf32(c, al[0], al[1], al[2], al[3], g0, g1);
  mma_tf32(c, ah[0], ah[1], ah[2], ah[3], m0, m1);
  mma_tf32(c, ah[0], ah[1], ah[2], ah[3], g0, g1);
}
// flush fold on an fp32 chunk held in registers (pre-split A = D^T hi/lo; B = cj*K_hist from smem, split on the fly)
template <bool EXACTA>
__device__ __forceinline__ void fold_chunk3(float4& A0c, float4& A1c, float dec, const u32 (*ah)[4], const u32 (*al)[4], int njs,
                                            const float* Ks, const float* Cj, int c, int g, int t4) {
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
        mma3p<EXACTA>(cq[q], ah[js], al[js], Ks[xi(j0 + t4, kc)] * Cj[j0 + t4], Ks[xi(j0 + t4 + 4, kc)] * Cj[j0 + t4 + 4]);
      }
    }
  }
  A0c = make_float4(cq[0][0], cq[0][1], cq[1][0], cq[1][1]);
  A1c = make_float4(cq[0][2], cq[0][3], cq[1][2], cq[1][3]);
}
// exact-B h0x (fp32 h0): X is raw bf16 (exact in tf32), only A (h0) is split: 2 mma per k8 step
__device__ __forceinline__ void h0x_chunk_x(float* acc, const float4& A0c, const float4& A1c, const float* Xs, int c, int g, int t4) {
  float4 xv = *(const float4*)&Xs[xi(g, 16 * c + 4 * t4)];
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
// ---- fp16 h0 (64-column chunk = 2 spans of 32 cols; thread t4 owns cols 32s + 8*t4 .. +7 of each span) ----
// h0 . X^T over one 64-col chunk: u[s] = row g (8 fp16), u8[s] = row g+8.  B = raw bf16 X converted (exactly) to fp16.
__device__ __forceinline__ void h0x_chunk16(float* acc, const uint4* u, const uint4* u8, const float* Xs, int cl, int g, int t4) {
#pragma unroll
  for (int s = 0; s < 2; s++) {
    const int base = 64 * cl + 32 * s + 8 * t4;
    float4 xa = *(const float4*)&Xs[xsi<true>(g, base)], xb = *(const float4*)&Xs[xsi<true>(g, base + 4)];
    mma_f16(acc, u[s].x, u8[s].x, u[s].y, u8[s].y, pack_h2s(xa.x, xa.y), pack_h2s(xa.z, xa.w));
    mma_f16(acc, u[s].z, u8[s].z, u[s].w, u8[s].w, pack_h2s(xb.x, xb.y), pack_h2s(xb.z, xb.w));
  }
}
// fold on an fp16 chunk (in registers): u[s]/u8[s] <- fp16( dec*h0 + D^T . (cj * K_hist[:, cols]) ); column map per 8-col n block q:
// n -> 32s + 8*(n>>1) + 2q + (n&1)
template <bool EXACTA>
__device__ __forceinline__ void fold_chunk16(uint4* u, uint4* u8, float dec, const u32 (*ah)[4], const u32 (*al)[4], int njs,
                                             const float* Ks, const float* Cj, int cl, int g, int t4) {
#pragma unroll
  for (int s = 0; s < 2; s++) {
    u32 w0[4] = {u[s].x, u[s].y, u[s].z, u[s].w}, w1[4] = {u8[s].x, u8[s].y, u8[s].z, u8[s].w};
#pragma unroll
    for (int q = 0; q < 4; q++) {
      float2 lo = unpack_h2(w0[q]), hi = unpack_h2(w1[q]);
      float cq[4] = {dec * lo.x, dec * lo.y, dec * hi.x, dec * hi.y};
#pragma unroll
      for (int js = 0; js < 2; js++) {
        if (js < njs) {
          const int j0 = 8 * js;
          const int kc = 64 * cl + 32 * s + 8 * (g >> 1) + 2 * q + (g & 1);
          mma3p<EXACTA>(cq, ah[js], al[js], Ks[xi(j0 + t4, kc)] * Cj[j0 + t4], Ks[xi(j0 + t4 + 4, kc)] * Cj[j0 + t4 + 4]);
        }
      }
      w0[q] = pack_h2(cq[0], cq[1]); w1[q] = pack_h2(cq[2], cq[3]);
    }
    u[s] = make_uint4(w0[0], w0[1], w0[2], w0[3]);
    u8[s] = make_uint4(w1[0], w1[1], w1[2], w1[3]);
  }
}
// FOLDH (R16 only): single fp16 mma per (span, q) over all 16 history rows; B = fp16(cj*K_hist) (rel err 2^-11, same order as the fp16 h0 rounding).
// k-slot -> history row map: b0 = rows (t4, t4+4), b1 = rows (8+t4, 12+t4); aH = D^T packed the same way (built from the replay A fragments).
__device__ __forceinline__ void fold_chunk16h(uint4* u, uint4* u8, float dec, const u32* aH, const float* Ks, const float* Cj, int cl, int g, int t4) {
#pragma unroll
  for (int s = 0; s < 2; s++) {
    u32 w0[4] = {u[s].x, u[s].y, u[s].z, u[s].w}, w1[4] = {u8[s].x, u8[s].y, u8[s].z, u8[s].w};
#pragma unroll
    for (int q = 0; q < 4; q++) {
      float2 lo = unpack_h2(w0[q]), hi = unpack_h2(w1[q]);
      float cq[4] = {dec * lo.x, dec * lo.y, dec * hi.x, dec * hi.y};
      const int kc = 64 * cl + 32 * s + 8 * (g >> 1) + 2 * q + (g & 1);
      const u32 b0 = pack_h2(Ks[xi(t4, kc)] * Cj[t4], Ks[xi(t4 + 4, kc)] * Cj[t4 + 4]);
      const u32 b1 = pack_h2(Ks[xi(t4 + 8, kc)] * Cj[t4 + 8], Ks[xi(t4 + 12, kc)] * Cj[t4 + 12]);
      mma_f16(cq, aH[0], aH[1], aH[2], aH[3], b0, b1);
      w0[q] = pack_h2(cq[0], cq[1]); w1[q] = pack_h2(cq[2], cq[3]);
    }
    u[s] = make_uint4(w0[0], w0[1], w0[2], w0[3]);
    u8[s] = make_uint4(w1[0], w1[1], w1[2], w1[3]);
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

constexpr int KCW = 32;   // ring slot = 16 rows x 128 B (32 floats or 64 fp16), rows XOR-swizzled in 16 B units
constexpr int SLOTF = 16 * KCW;
constexpr int YW = 36;          // per-warp Y tile row stride (bank-conflict-free)

template <bool S16, bool R16>
__global__ void __launch_bounds__(128, MINB) gdn_replayssm_verify_sm100_kernel(const P p) {
  using RT = typename std::conditional<R16, __half, float>::type;   // d/k ring element
  constexpr int CPM = S16 ? 2 : 4;       // chunks per 16-row M-tile
  constexpr int NCC = S16 ? 1 : 2;       // 16-col fp32 sub-chunks per ring slot (fp32 only)
  constexpr int NCI = 2 * CPM;
  const int R = p.R;
  extern __shared__ __align__(16) float ring_all[];
  __shared__ __align__(16) float Xs[8 * 128];
  __shared__ __align__(16) float Ks[16 * 128];
  __shared__ __align__(16) float Ds[16 * 128];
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
  using ST = typename std::conditional<S16, __half, float>::type;
  ST* h0 = (ST*)p.state + (long long)slot * p.s_state + (long long)hv * (V * K);
  // ring chunk ci: M-tile ci/CPM, columns (128 B per row) 32*(ci%CPM)*(S16?2:1) ... ; lane copies 16 B unit f=lane&7 of rows (lane>>3)+4*it
  constexpr int EPU = 16 / sizeof(ST);   // elements per 16 B unit
  ST* const gbase = h0 + (size_t)(32 * w + (lane >> 3)) * 128 + EPU * (lane & 7);
  float* const sbase = ring + (lane >> 3) * 32 + 4 * ((lane & 7) ^ (((lane >> 3) & 1) << 2));
  auto gptr = [&](int ci, int it) -> ST* { return gbase + (16 * (ci / CPM) + 4 * it) * 128 + 8 * EPU * (ci % CPM); };
  auto issue = [&](int ci) {
    if (ci < NCI) {
#pragma unroll
      for (int it = 0; it < 4; it++) cp16(sbase + (ci % STAGES) * SLOTF + it * 4 * 32, gptr(ci, it));
    }
    cp_commit();
  };
#pragma unroll
  for (int ci = 0; ci < STAGES; ci++) issue(ci);
#ifdef PF
  if (lane == 0)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(h0 + (size_t)(32 * w) * 128), "r"((unsigned)(32 * 128 * sizeof(ST))) : "memory");
#endif

  const int start = p.ring_start[(long long)slot * p.s_rs];
  const int committed = p.ncom[(long long)slot * p.s_nc];
  const bool flush = committed + ntok > p.window;
  const long long gb = (long long)slot * p.s_g + (long long)hv * R;
  const long long db = (long long)slot * p.s_d + (long long)hv * R * V;
  const long long kb = (long long)slot * p.s_k + (long long)kh * R * K;
  const RT* const dring = (const RT*)p.d;
  const RT* const kring = (const RT*)p.k;
  RT* const dring_w = (RT*)p.d;
  RT* const kring_w = (RT*)p.k;

  uint2 hd[4], hk[4];   // R16: d/k history rows 4 halves per lane, loaded into registers (converted into Ds/Ks later)
  if constexpr (R16) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int j = w + 4 * r;
      const bool ok = j < committed;
      const int rr = ok ? rmod(start + j) : 0;
      hd[r] = ok ? *(const uint2*)(dring + db + (long long)rr * V + 4 * lane) : make_uint2(0, 0);
      hk[r] = ok ? *(const uint2*)(kring + kb + (long long)rr * K + 4 * lane) : make_uint2(0, 0);
    }
  } else {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int j = w + 4 * r;
      const bool ok = j < committed;
      const int rr = ok ? rmod(start + j) : 0;
      cp16z(&Ds[di(j, 4 * lane)], dring + db + (long long)rr * V + 4 * lane, ok);
      cp16z(&Ks[xi(j, 4 * lane)], kring + kb + (long long)rr * K + 4 * lane, ok);
    }
    cp_commit();
  }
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
      if (isk && (hv & 1) == 0) {
        RT* kp = kring_w + kb + (long long)rmod(start + committed + w) * K + lane * 4;
        if constexpr (R16) {
          *(uint2*)kp = make_uint2(pack_h2(x.x * nm, x.y * nm), pack_h2(x.z * nm, x.w * nm));
        } else {
          *(float4*)kp = make_float4(x.x * nm, x.y * nm, x.z * nm, x.w * nm);
        }
      }
    } else if (lane == 0) Nm[4 * isk + w] = 0.f;
    *(float4*)&Xs[xsi<S16>(4 * isk + w, lane * 4)] = x;
  }
  if constexpr (R16) {
#pragma unroll
    for (int r = 0; r < 4; r++) {
      const int j = w + 4 * r;
      float2 d0 = unpack_h2(hd[r].x), d1 = unpack_h2(hd[r].y), k0 = unpack_h2(hk[r].x), k1 = unpack_h2(hk[r].y);
      *(float4*)&Ds[di(j, 4 * lane)] = make_float4(d0.x, d0.y, d1.x, d1.y);
      *(float4*)&Ks[xi(j, 4 * lane)] = make_float4(k0.x, k0.y, k1.x, k1.y);
    }
  } else {
    cp_wait<0>();   // history (and the first h0 chunks) landed
  }
  __syncthreads();

  {  // piece 3: k16 chunks w, w+4 per warp; deterministic: warps add their partials in fixed order 0,1,2,3
    float hx[4] = {0.f, 0.f, 0.f, 0.f}, xxa[4] = {0.f, 0.f, 0.f, 0.f};
#ifndef NOP3
    hx_xx_chunk<S16>(hx, xxa, Ks, Xs, w, g, t4);
    hx_xx_chunk<S16>(hx, xxa, Ks, Xs, w + 4, g, t4);
#else
    hx[0] = Ks[xi(tid & 15, tid & 127)]; xxa[0] = Xs[xi(tid & 7, tid & 127)];
#endif
#pragma unroll
    for (int r = 0; r < 4; r++) {
      if (w == r) {
        Ws[2 * t4][g] += hx[0]; Ws[2 * t4 + 1][g] += hx[1]; Ws[2 * t4][g + 8] += hx[2]; Ws[2 * t4 + 1][g + 8] += hx[3];
        XXs[g][2 * t4] += xxa[0]; XXs[g][2 * t4 + 1] += xxa[1];
      }
      __syncthreads();
    }
  }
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
  u32 ah[2][4], al[2][4], aH[4] = {0u, 0u, 0u, 0u};
  float vt4[4];
#pragma unroll
  for (int ci = 0; ci < NCI; ci++) {
    const int mt = ci / CPM, cl = ci % CPM;
    const int vrow = 32 * w + 16 * mt;
    if (cl == 0) {  // replay D^T W^T initializes the Y accumulators (needs no h0)
      acc[0] = acc[1] = acc[2] = acc[3] = 0.f; accH[0] = accH[1] = accH[2] = accH[3] = 0.f;
#pragma unroll
      for (int js = 0; js < 2; js++) {
        if (js < njs) {
          float af[4];
          dT_frag(af, Ds, 8 * js, vrow, g, t4);
          split4(ah[js], al[js], af);
#ifdef FOLDH
          aH[2 * js] = pack_h2(af[0], af[2]); aH[2 * js + 1] = pack_h2(af[1], af[3]);
#endif
          mma3p<R16>(acc, ah[js], al[js], Ws[g][8 * js + t4], Ws[g][8 * js + t4 + 4]);
        }
      }
    }
    if (ci == NCI - 1) {  // epilogue operand v, issued early
#pragma unroll
      for (int t = 0; t < 4; t++) vt4[t] = t < ntok ? __bfloat162float(p.qkv[(bos + t) * p.s_qkv + 2 * H * K + hv * V + tid]) : 0.f;
    }
    cp_wait<STAGES - 1>();
    __syncwarp();
    const float* sl = ring + (ci % STAGES) * SLOTF;
    if constexpr (S16) {
      uint4 u[2], u8[2];
#pragma unroll
      for (int s = 0; s < 2; s++) {
        const int f = (4 * s + t4) ^ ((g & 1) << 2);
        u[s] = *(const uint4*)(sl + g * 32 + 4 * f);
        u8[s] = *(const uint4*)(sl + (g + 8) * 32 + 4 * f);
      }
      __syncwarp();   // slot fully read: refill it
      issue(ci + STAGES);
#ifndef NOH0X
      h0x_chunk16(accH, u, u8, Xs, cl, g, t4);
#else
      accH[0] += __uint_as_float(u[0].x ^ u8[1].w ^ u[1].y);
#endif
      if (flush) {
#ifdef NOFOLD
        { const float dd = dec; _Pragma("unroll") for (int s2 = 0; s2 < 2; s2++) { float2 a = unpack_h2(u[s2].x), b = unpack_h2(u8[s2].x);
            u[s2].x = pack_h2(a.x * dd, a.y * dd); u8[s2].x = pack_h2(b.x * dd, b.y * dd); } }
#elif defined(FOLDH)
        if constexpr (R16) fold_chunk16h(u, u8, dec, aH, Ks, Cj, cl, g, t4);
        else fold_chunk16<R16>(u, u8, dec, ah, al, njs, Ks, Cj, cl, g, t4);
#else
        fold_chunk16<R16>(u, u8, dec, ah, al, njs, Ks, Cj, cl, g, t4);
#endif
        ST* gp = h0 + (size_t)(vrow + g) * 128 + 64 * cl + 8 * t4;
#pragma unroll
        for (int s = 0; s < 2; s++) {
          *(uint4*)(gp + 32 * s) = u[s];
          *(uint4*)(gp + 32 * s + 8 * 128) = u8[s];
        }
      }
    } else {
      float4 a0[2], a1[2];
#pragma unroll
      for (int cc = 0; cc < NCC; cc++) {
        const int f = (4 * cc + t4) ^ ((g & 1) << 2);
        a0[cc] = *(const float4*)(sl + g * 32 + 4 * f);
        a1[cc] = *(const float4*)(sl + (g + 8) * 32 + 4 * f);
      }
      __syncwarp();   // slot fully read: refill it
      issue(ci + STAGES);
#pragma unroll
      for (int cc = 0; cc < NCC; cc++) h0x_chunk_x(accH, a0[cc], a1[cc], Xs, NCC * cl + cc, g, t4);
      if (flush) {
#pragma unroll
        for (int cc = 0; cc < NCC; cc++) {
          fold_chunk3<R16>(a0[cc], a1[cc], dec, ah, al, njs, Ks, Cj, NCC * cl + cc, g, t4);
          ST* gp = h0 + (size_t)(vrow + g) * 128 + 16 * (NCC * cl + cc) + 4 * t4;
          *(float4*)gp = a0[cc];
          *(float4*)(gp + 8 * 128) = a1[cc];
        }
      }
    }
    if (cl == CPM - 1) {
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

#ifdef NOEPI
  {
    float sx = Gx[0] + Gl[1] + Bt[2] + Ghs[3] + Cj[4] + Gst + Ws[tid & 7][tid & 15] + XXs[tid & 7][(tid >> 3) & 7] + vt4[0];
    for (int t = 0; t < 4; t++) if (t < ntok) {
      float o = Yw[t * YW + lane];
      if (sx == 12345.f) o += 1.f;
      p.out[((bos + t) * HV + hv) * V + tid] = __float2bfloat16_rn(o);
      dring_w[db + (long long)rmod(start + committed + t) * V + tid] = st_ring<RT>(Yw[(4 + t) * YW + lane]);
    }
  }
#else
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
        dring_w[db + (long long)rmod(start + committed + t) * V + v] = st_ring<RT>(Dd[t]);
      }
    }
  }
#endif
  if (tid < ntok) p.g[gb + rmod(start + committed + tid)] = flush ? Gl[tid] : Gx[tid];
}

template <bool S16, bool R16>
static int launch_t(const P& p, int N, cudaStream_t st) {
  constexpr int DYN = 4 * STAGES * SLOTF * 4;
  if (DYN > 48 * 1024) cudaFuncSetAttribute(gdn_replayssm_verify_sm100_kernel<S16, R16>, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
  gdn_replayssm_verify_sm100_kernel<S16, R16><<<N * HV, 128, DYN, st>>>(p);
  return (int)cudaGetLastError();
}
// dt: bit0 = state fp16, bit1 = d/k rings fp16
extern "C" int verify_launch(const void* qkv, const void* a, const void* b, const void* A_log, const void* dt_bias, void* state, void* d,
                             void* k, void* g, const void* ring_start, const void* ncom, const void* slots, const void* cu, void* out,
                             long long s_slot, long long s_rs, long long s_nc, long long s_qkv, long long s_a, long long s_b,
                             long long s_state, long long s_d, long long s_k, long long s_g, float scale, int window, int N,
                             int param_bf16, int R, int dt, void* stream) {
  P p{(const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b, A_log, dt_bias, param_bf16,
      state, d, k, (float*)g, (const int*)ring_start, (const int*)ncom, (const int*)slots, (const int*)cu,
      (__nv_bfloat16*)out, s_slot, s_rs, s_nc, s_qkv, s_a, s_b, s_state, s_d, s_k, s_g, scale, window, R};
  cudaStream_t st = (cudaStream_t)stream;
  switch (dt) {
    case 0: return launch_t<false, false>(p, N, st);
    case 1: return launch_t<true, false>(p, N, st);
    case 3: return launch_t<true, true>(p, N, st);
    default: return -1;
  }
}
extern "C" int verify_occupancy(int dt) {
  int nb = 0;
  constexpr int DYN = 4 * STAGES * SLOTF * 4;
  if (dt == 0) { cudaFuncSetAttribute(gdn_replayssm_verify_sm100_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gdn_replayssm_verify_sm100_kernel<false, false>, 128, DYN); }
  else if (dt == 1) { cudaFuncSetAttribute(gdn_replayssm_verify_sm100_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gdn_replayssm_verify_sm100_kernel<true, false>, 128, DYN); }
  else { cudaFuncSetAttribute(gdn_replayssm_verify_sm100_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gdn_replayssm_verify_sm100_kernel<true, true>, 128, DYN); }
  return nb;
}
