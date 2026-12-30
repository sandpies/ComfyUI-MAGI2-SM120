"""BF16 to 8-bit floats in one go: the largest value, then the division, the limits and the rounding together.
Bit for bit what torch gives in five separate passes over the memory."""
import torch

_SOURCE = r"""
typedef unsigned int u32;
extern "C" __global__ void top(const uint4* __restrict__ x, u32* __restrict__ out, long long n) {
  u32 m = 0; long long per = (n + gridDim.x - 1) / gridDim.x, end = min(n, per * (blockIdx.x + 1));
  for (long long i = per * blockIdx.x + threadIdx.x; i < end; i += blockDim.x) {
    uint4 v = x[i]; u32 z[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) m = max(m, max(z[k] & 0x7fffu, z[k] >> 16 & 0x7fffu));  // for sizes, the order of the bits is the order of the values
  }
  #pragma unroll
  for (int b = 1; b < 32; b *= 2) m = max(m, __shfl_xor_sync(0xffffffff, m, b));
  if (!(threadIdx.x & 31)) atomicMax(out, m);
}
__device__ __forceinline__ u32 e4m3(float x) {
  u32 b = __float_as_uint(x), sign = b & 0x80000000u; b ^= sign;
  u32 small = __float_as_uint(__uint_as_float(b) + 16384.f) - 0x46800000u, usual = (b + 0x407ffffu + (b >> 20 & 1)) >> 20;
  u32 r = b >= (1087u << 20) ? 0x7fu : b < (121u << 23) ? small : usual;
  return (r & 0xff) | sign >> 24;
}
extern "C" __global__ void turn(const uint4* __restrict__ x, ulonglong1* __restrict__ out, const float* __restrict__ scale, long long n) {
  float s = *scale; long long per = (n + gridDim.x - 1) / gridDim.x, end = min(n, per * (blockIdx.x + 1));
  for (long long i = per * blockIdx.x + threadIdx.x; i < end; i += blockDim.x) {
    uint4 v = x[i]; u32 z[4] = {v.x, v.y, v.z, v.w}, o[2] = {0, 0};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      float a = __uint_as_float(z[k] << 16) / s, b = __uint_as_float(z[k] & 0xffff0000u) / s;
      a = fminf(fmaxf(a, -448.f), 448.f); b = fminf(fmaxf(b, -448.f), 448.f);
      o[k >> 1] |= (e4m3(a) | e4m3(b) << 8) << (16 * (k & 1));
    }
    out[i].x = (unsigned long long)o[1] << 32 | o[0];
  }
}
"""
_made = {}


def _run(name: str, n: int, args: list) -> None:
    if name not in _made:
        _made[name] = torch.cuda._compile_kernel("\n" + _SOURCE, name)
    _made[name]((min(4096, (n + 255) // 256), 1, 1), (256, 1, 1), args)


def to_fp8(x: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x [m, K] in BF16, without gaps, K a multiple of 8 -> [rows, K] in 8-bit floats (rows past m are 0), and the scale."""
    m, k = x.shape
    if k % 8 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError("to_fp8 needs BF16 rows without gaps, a multiple of 8 wide")
    n, bits = m * k // 8, torch.zeros(1, dtype=torch.int32, device=x.device)
    _run("top", n, [x, bits, n])
    scale = ((bits << 16).view(torch.float32)[0] / 448.0).clamp_min(1e-12)
    q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    _run("turn", n, [x, q, scale, n])
    if rows > m:
        q[m:].view(torch.uint8).zero_()
    return q, scale
