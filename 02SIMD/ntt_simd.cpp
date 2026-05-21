#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
#include <immintrin.h>
#endif

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#endif

using std::size_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;
using u32 = std::uint32_t;
using u128 = unsigned __int128;

// Normalize a signed integer into [0, mod).
static inline u64 normalize(i64 x, u64 mod) {
    i64 r = static_cast<i64>(x % static_cast<i64>(mod));
    if (r < 0) r += static_cast<i64>(mod);
    return static_cast<u64>(r);
}

static inline u64 add_mod(u64 a, u64 b, u64 mod) {
    a += b;
    if (a >= mod) a -= mod;
    return a;
}

static inline u64 sub_mod(u64 a, u64 b, u64 mod) {
    return (a >= b) ? (a - b) : (a + mod - b);
}

static inline u64 mul_mod(u64 a, u64 b, u64 mod) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long long hi = 0;
    unsigned long long lo = _umul128(a, b, &hi);
    unsigned long long rem = 0;
    _udiv128(hi, lo, mod, &rem);
    return rem;
#else
    return static_cast<u64>((static_cast<unsigned __int128>(a) * b) % mod);
#endif
}

// Computes a^e % mod using binary exponentiation.
static u64 pow_mod(u64 a, u64 e, u64 mod) {
    u64 r = 1 % mod;
    while (e) {
        if (e & 1) r = mul_mod(r, a, mod);
        a = mul_mod(a, a, mod);
        e >>= 1;
    }
    return r;
}

template <typename T>
static void bit_reverse(std::vector<T>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
}

// Baseline scalar NTT for general odd/even mod fallback.
static void ntt_baseline(std::vector<u64>& a, bool invert, u64 mod, u64 primitive_root) {
    const size_t n = a.size();
    bit_reverse(a);

    for (size_t len = 2; len <= n; len <<= 1) {
        u64 wlen = pow_mod(primitive_root, (mod - 1) / len, mod);
        if (invert) wlen = pow_mod(wlen, mod - 2, mod);

        for (size_t i = 0; i < n; i += len) {
            u64 w = 1;
            const size_t half = len >> 1;
            for (size_t j = 0; j < half; ++j) {
                const u64 u = a[i + j];
                const u64 v = mul_mod(a[i + j + half], w, mod);
                a[i + j] = add_mod(u, v, mod);
                a[i + j + half] = sub_mod(u, v, mod);
                w = mul_mod(w, wlen, mod);
            }
        }
    }

    if (invert) {
        const u64 inv_n = pow_mod(static_cast<u64>(n), mod - 2, mod);
        for (u64& x : a) x = mul_mod(x, inv_n, mod);
    }
}

static std::vector<u64> multiply_poly_baseline(const std::vector<u64>& A,
                                               const std::vector<u64>& B,
                                               u64 mod,
                                               u64 primitive_root) {
    if (A.empty() || B.empty()) return {};

    const size_t need = A.size() + B.size() - 1;
    size_t n = 1;
    while (n < need) n <<= 1;

    std::vector<u64> fa(n, 0), fb(n, 0);
    for (size_t i = 0; i < A.size(); ++i) fa[i] = A[i] % mod;
    for (size_t i = 0; i < B.size(); ++i) fb[i] = B[i] % mod;

    ntt_baseline(fa, false, mod, primitive_root);
    ntt_baseline(fb, false, mod, primitive_root);

    for (size_t i = 0; i < n; ++i) fa[i] = mul_mod(fa[i], fb[i], mod);

    ntt_baseline(fa, true, mod, primitive_root);
    fa.resize(need);
    return fa;
}

// Montgomery reduction, scalar 64-bit.
class Montgomery64 {
public:
    explicit Montgomery64(u64 mod) : mod_(mod) {
        const u64 inv = inv_mod_2_64(mod_);
        nprime_ = 0u - inv;

        const u128 r = (u128(1) << 64) % mod_;
        r2_ = static_cast<u64>((r * r) % mod_);
        one_ = to_mont(1);
    }

    u64 mod() const { return mod_; }
    u64 nprime() const { return nprime_; }
    u64 one() const { return one_; }

    u64 add(u64 a, u64 b) const {
        a += b;
        if (a >= mod_) a -= mod_;
        return a;
    }

    u64 sub(u64 a, u64 b) const {
        return (a >= b) ? (a - b) : (a + mod_ - b);
    }

    u64 reduce(u128 t) const {
        const u64 m = static_cast<u64>(t) * nprime_;
        const u128 u = (t + static_cast<u128>(m) * mod_) >> 64;
        u64 r = static_cast<u64>(u);
        if (r >= mod_) r -= mod_;
        return r;
    }

    u64 mul(u64 a, u64 b) const {
        return reduce(static_cast<u128>(a) * b);
    }

    u64 to_mont(u64 x) const {
        return reduce(static_cast<u128>(x % mod_) * r2_);
    }

    u64 from_mont(u64 x) const {
        return mul(x, 1);
    }

    u64 pow_mont(u64 base, u64 e) const {
        u64 r = one_;
        while (e) {
            if (e & 1) r = mul(r, base);
            base = mul(base, base);
            e >>= 1;
        }
        return r;
    }

    u64 pow_normal(u64 a, u64 e) const {
        return pow_mont(to_mont(a), e);
    }

    u64 inv_mont(u64 x) const {
        return pow_mont(x, mod_ - 2);
    }

private:
    static u64 inv_mod_2_64(u64 a) {
        u64 x = 1;
        for (int i = 0; i < 6; ++i) {
            x *= 2 - a * x;
        }
        return x;
    }

    u64 mod_{};
    u64 nprime_{};
    u64 r2_{};
    u64 one_{};
};

// Montgomery reduction, scalar 32-bit (SIMD-friendly modulus path).
class Montgomery32 {
public:
    explicit Montgomery32(u32 mod) : mod_(mod) {
        const u32 inv = inv_mod_2_32(mod_);
        nprime_ = 0u - inv;

        const u64 r = (u64(1) << 32) % mod_;
        r2_ = static_cast<u32>((static_cast<u128>(r) * r) % mod_);
        one_ = to_mont(1);
    }

    u32 mod() const { return mod_; }
    u32 nprime() const { return nprime_; }
    u32 one() const { return one_; }

    u32 add(u32 a, u32 b) const {
        a += b;
        if (a >= mod_) a -= mod_;
        return a;
    }

    u32 sub(u32 a, u32 b) const {
        return (a >= b) ? (a - b) : (a + mod_ - b);
    }

    u32 reduce(u64 t) const {
        const u32 m = static_cast<u32>(t) * nprime_;
        const u64 u = (t + static_cast<u64>(m) * mod_) >> 32;
        u32 r = static_cast<u32>(u);
        if (r >= mod_) r -= mod_;
        return r;
    }

    u32 mul(u32 a, u32 b) const {
        return reduce(static_cast<u64>(a) * b);
    }

    u32 to_mont(u32 x) const {
        return reduce(static_cast<u64>(x % mod_) * r2_);
    }

    u32 from_mont(u32 x) const {
        return mul(x, 1);
    }

    u32 pow_mont(u32 base, u64 e) const {
        u32 r = one_;
        while (e) {
            if (e & 1) r = mul(r, base);
            base = mul(base, base);
            e >>= 1;
        }
        return r;
    }

    u32 pow_normal(u32 a, u64 e) const {
        return pow_mont(to_mont(a), e);
    }

    u32 inv_mont(u32 x) const {
        return pow_mont(x, mod_ - 2);
    }

private:
    static u32 inv_mod_2_32(u32 a) {
        u32 x = 1;
        for (int i = 0; i < 5; ++i) {
            x *= 2 - a * x;
        }
        return x;
    }

    u32 mod_{};
    u32 nprime_{};
    u32 r2_{};
    u32 one_{};
};

#if defined(__AVX2__)
static constexpr size_t kSimdWidth = 8;
using simd_vec = __m256i;

static inline simd_vec simd_load(const u32* p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

static inline void simd_store(u32* p, simd_vec v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}

static inline simd_vec cmpgt_u32(simd_vec a, simd_vec b) {
    const simd_vec sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    return _mm256_cmpgt_epi32(_mm256_xor_si256(a, sign), _mm256_xor_si256(b, sign));
}

static inline simd_vec add_mod_vec(simd_vec a, simd_vec b, u32 mod) {
    const simd_vec modv = _mm256_set1_epi32(static_cast<int>(mod));
    const simd_vec sum = _mm256_add_epi32(a, b);
    const simd_vec ge = cmpgt_u32(sum, _mm256_sub_epi32(modv, _mm256_set1_epi32(1)));
    return _mm256_sub_epi32(sum, _mm256_and_si256(modv, ge));
}

static inline simd_vec sub_mod_vec(simd_vec a, simd_vec b, u32 mod) {
    const simd_vec modv = _mm256_set1_epi32(static_cast<int>(mod));
    const simd_vec diff = _mm256_sub_epi32(a, b);
    const simd_vec lt = cmpgt_u32(b, a);
    return _mm256_add_epi32(diff, _mm256_and_si256(modv, lt));
}

static inline __m128i cmpgt_u32_128(__m128i a, __m128i b) {
    const __m128i sign = _mm_set1_epi32(static_cast<int>(0x80000000u));
    return _mm_cmpgt_epi32(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign));
}

// Reduce two Montgomery products stored in the low two 64-bit lanes of t.
// Input: t = [t0, t1] in 64-bit lanes, where t0 and t1 are products of 32-bit lanes.
// Output: packed [r0, r1, 0, 0] in 32-bit lanes.
static inline __m128i montgomery_reduce2_128(__m128i t, const Montgomery32& mont) {
    const __m128i nprimev = _mm_set1_epi32(static_cast<int>(mont.nprime()));
    const __m128i modv = _mm_set1_epi32(static_cast<int>(mont.mod()));

    const __m128i m = _mm_mul_epu32(t, nprimev);
    const __m128i mn = _mm_mul_epu32(m, modv);
    __m128i u = _mm_srli_epi64(_mm_add_epi64(t, mn), 32);

    const __m128i ge = cmpgt_u32_128(u, _mm_sub_epi32(modv, _mm_set1_epi32(1)));
    u = _mm_sub_epi32(u, _mm_and_si128(modv, ge));

    // Pack low 32-bit results from the two 64-bit lanes into [r0, r1, 0, 0].
    return _mm_unpacklo_epi32(u, _mm_srli_si128(u, 8));
}

// Montgomery multiply for 4 u32 lanes, returning [r0, r1, r2, r3].
static inline __m128i montgomery_mul_vec4(__m128i a, __m128i b, const Montgomery32& mont) {
    const __m128i t0 = _mm_mul_epu32(a, b);
    const __m128i t1 = _mm_mul_epu32(_mm_srli_epi64(a, 32), _mm_srli_epi64(b, 32));

    const __m128i r0 = montgomery_reduce2_128(t0, mont);
    const __m128i r1 = montgomery_reduce2_128(t1, mont);

    return _mm_unpacklo_epi32(r0, r1);
}

// AVX2 wrapper: 8-lane Montgomery multiply, implemented as two 128-bit halves.
static inline __m256i montgomery_mul_vec8(__m256i a, __m256i b, const Montgomery32& mont) {
    const __m128i a_lo = _mm256_castsi256_si128(a);
    const __m128i a_hi = _mm256_extracti128_si256(a, 1);
    const __m128i b_lo = _mm256_castsi256_si128(b);
    const __m128i b_hi = _mm256_extracti128_si256(b, 1);

    const __m128i r_lo = montgomery_mul_vec4(a_lo, b_lo, mont);
    const __m128i r_hi = montgomery_mul_vec4(a_hi, b_hi, mont);

    return _mm256_set_m128i(r_hi, r_lo);
}
#elif defined(__SSE2__)
static constexpr size_t kSimdWidth = 4;
using simd_vec = __m128i;

static inline simd_vec simd_load(const u32* p) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}

static inline void simd_store(u32* p, simd_vec v) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
}

static inline simd_vec cmpgt_u32(simd_vec a, simd_vec b) {
    const simd_vec sign = _mm_set1_epi32(static_cast<int>(0x80000000u));
    return _mm_cmpgt_epi32(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign));
}

static inline simd_vec add_mod_vec(simd_vec a, simd_vec b, u32 mod) {
    const simd_vec modv = _mm_set1_epi32(static_cast<int>(mod));
    const simd_vec sum = _mm_add_epi32(a, b);
    const simd_vec ge = cmpgt_u32(sum, _mm_sub_epi32(modv, _mm_set1_epi32(1)));
    return _mm_sub_epi32(sum, _mm_and_si128(modv, ge));
}

static inline simd_vec sub_mod_vec(simd_vec a, simd_vec b, u32 mod) {
    const simd_vec modv = _mm_set1_epi32(static_cast<int>(mod));
    const simd_vec diff = _mm_sub_epi32(a, b);
    const simd_vec lt = cmpgt_u32(b, a);
    return _mm_add_epi32(diff, _mm_and_si128(modv, lt));
}

static inline simd_vec cmpgt_u32_128(simd_vec a, simd_vec b) {
    const simd_vec sign = _mm_set1_epi32(static_cast<int>(0x80000000u));
    return _mm_cmpgt_epi32(_mm_xor_si128(a, sign), _mm_xor_si128(b, sign));
}

// Reduce two Montgomery products stored in the low two 64-bit lanes of t.
static inline __m128i montgomery_reduce2_128(__m128i t, const Montgomery32& mont) {
    const __m128i nprimev = _mm_set1_epi32(static_cast<int>(mont.nprime()));
    const __m128i modv = _mm_set1_epi32(static_cast<int>(mont.mod()));

    const __m128i m = _mm_mul_epu32(t, nprimev);
    const __m128i mn = _mm_mul_epu32(m, modv);
    __m128i u = _mm_srli_epi64(_mm_add_epi64(t, mn), 32);

    const __m128i ge = cmpgt_u32_128(u, _mm_sub_epi32(modv, _mm_set1_epi32(1)));
    u = _mm_sub_epi32(u, _mm_and_si128(modv, ge));

    return _mm_unpacklo_epi32(u, _mm_srli_si128(u, 8));
}

static inline __m128i montgomery_mul_vec4(__m128i a, __m128i b, const Montgomery32& mont) {
    const __m128i t0 = _mm_mul_epu32(a, b);
    const __m128i t1 = _mm_mul_epu32(_mm_srli_epi64(a, 32), _mm_srli_epi64(b, 32));

    const __m128i r0 = montgomery_reduce2_128(t0, mont);
    const __m128i r1 = montgomery_reduce2_128(t1, mont);

    return _mm_unpacklo_epi32(r0, r1);
}
#else
static constexpr size_t kSimdWidth = 1;
#endif

// In-place iterative radix-2 NTT, scalar Montgomery 64-bit version.
static void ntt_mont64(std::vector<u64>& a, bool invert, const Montgomery64& mont, u64 primitive_root) {
    const size_t n = a.size();
    bit_reverse(a);

    for (size_t len = 2; len <= n; len <<= 1) {
        u64 wlen = mont.pow_normal(primitive_root, (mont.mod() - 1) / len);
        if (invert) wlen = mont.inv_mont(wlen);

        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            u64 w = mont.one();
            for (size_t j = 0; j < half; ++j) {
                const u64 u = a[i + j];
                const u64 v = mont.mul(a[i + j + half], w);
                a[i + j] = mont.add(u, v);
                a[i + j + half] = mont.sub(u, v);
                w = mont.mul(w, wlen);
            }
        }
    }

    if (invert) {
        const u64 inv_n = mont.pow_normal(static_cast<u64>(n), mont.mod() - 2);
        for (u64& x : a) x = mont.mul(x, inv_n);
        for (u64& x : a) x = mont.from_mont(x);
    }
}

static std::vector<u64> multiply_poly_mont64(const std::vector<u64>& A,
                                             const std::vector<u64>& B,
                                             u64 mod,
                                             u64 primitive_root) {
    if (A.empty() || B.empty()) return {};

    const size_t need = A.size() + B.size() - 1;
    size_t n = 1;
    while (n < need) n <<= 1;

    Montgomery64 mont(mod);

    std::vector<u64> fa(n, 0), fb(n, 0);
    for (size_t i = 0; i < A.size(); ++i) fa[i] = mont.to_mont(A[i] % mod);
    for (size_t i = 0; i < B.size(); ++i) fb[i] = mont.to_mont(B[i] % mod);

    ntt_mont64(fa, false, mont, primitive_root);
    ntt_mont64(fb, false, mont, primitive_root);

    for (size_t i = 0; i < n; ++i) fa[i] = mont.mul(fa[i], fb[i]);

    ntt_mont64(fa, true, mont, primitive_root);
    fa.resize(need);
    return fa;
}

// In-place iterative radix-2 NTT, SIMD Montgomery 32-bit version.
static void ntt_simd32(std::vector<u32>& a, bool invert, const Montgomery32& mont, u64 primitive_root) {
    const size_t n = a.size();
    bit_reverse(a);

    for (size_t len = 2; len <= n; len <<= 1) {
        u32 wlen = mont.pow_normal(static_cast<u32>(primitive_root), (static_cast<u64>(mont.mod()) - 1) / len);
        if (invert) wlen = mont.inv_mont(wlen);

        const size_t half = len >> 1;

        // When the butterfly span is shorter than the vector width, use the plain loop.
        if (half < kSimdWidth) {
            for (size_t i = 0; i < n; i += len) {
                u32 w = mont.one();
                for (size_t j = 0; j < half; ++j) {
                    const u32 u = a[i + j];
                    const u32 v = mont.mul(a[i + j + half], w);
                    a[i + j] = mont.add(u, v);
                    a[i + j + half] = mont.sub(u, v);
                    w = mont.mul(w, wlen);
                }
            }
            continue;
        }

        std::vector<u32> tw(half);
        tw[0] = mont.one();
        for (size_t j = 1; j < half; ++j) {
            tw[j] = mont.mul(tw[j - 1], wlen);
        }

        for (size_t i = 0; i < n; i += len) {
            size_t j = 0;
            for (; j + kSimdWidth <= half; j += kSimdWidth) {
#if defined(__AVX2__)
                const __m256i u_vec = simd_load(&a[i + j]);
                const __m256i x_vec = simd_load(&a[i + j + half]);
                const __m256i w_vec = simd_load(&tw[j]);

                const __m256i v_vec = montgomery_mul_vec8(x_vec, w_vec, mont);
                const __m256i sum = add_mod_vec(u_vec, v_vec, mont.mod());
                const __m256i diff = sub_mod_vec(u_vec, v_vec, mont.mod());

                simd_store(&a[i + j], sum);
                simd_store(&a[i + j + half], diff);
#else
                const __m128i u_vec = simd_load(&a[i + j]);
                const __m128i x_vec = simd_load(&a[i + j + half]);
                const __m128i w_vec = simd_load(&tw[j]);

                const __m128i v_vec = montgomery_mul_vec4(x_vec, w_vec, mont);
                const __m128i sum = add_mod_vec(u_vec, v_vec, mont.mod());
                const __m128i diff = sub_mod_vec(u_vec, v_vec, mont.mod());

                simd_store(&a[i + j], sum);
                simd_store(&a[i + j + half], diff);
#endif
            }

            for (; j < half; ++j) {
                const u32 u = a[i + j];
                const u32 v = mont.mul(a[i + j + half], tw[j]);
                a[i + j] = mont.add(u, v);
                a[i + j + half] = mont.sub(u, v);
            }
        }
    }

    if (invert) {
        const u32 inv_n = mont.pow_normal(static_cast<u32>(n), mont.mod() - 2);
        for (u32& x : a) x = mont.mul(x, inv_n);
        for (u32& x : a) x = mont.from_mont(x);
    }
}

static std::vector<u64> multiply_poly_simd32(const std::vector<u64>& A,
                                             const std::vector<u64>& B,
                                             u64 mod,
                                             u64 primitive_root) {
    if (A.empty() || B.empty()) return {};

    const size_t need = A.size() + B.size() - 1;
    size_t n = 1;
    while (n < need) n <<= 1;

    const u32 mod32 = static_cast<u32>(mod);
    Montgomery32 mont(mod32);

    std::vector<u32> fa(n, 0), fb(n, 0);
    for (size_t i = 0; i < A.size(); ++i) fa[i] = mont.to_mont(static_cast<u32>(A[i] % mod));
    for (size_t i = 0; i < B.size(); ++i) fb[i] = mont.to_mont(static_cast<u32>(B[i] % mod));

    ntt_simd32(fa, false, mont, primitive_root);
    ntt_simd32(fb, false, mont, primitive_root);

    for (size_t i = 0; i < n; ++i) fa[i] = mont.mul(fa[i], fb[i]);

    ntt_simd32(fa, true, mont, primitive_root);

    std::vector<u64> out(need);
    for (size_t i = 0; i < need; ++i) out[i] = static_cast<u64>(fa[i]);
    return out;
}

static std::vector<u64> multiply_poly(const std::vector<u64>& A,
                                      const std::vector<u64>& B,
                                      u64 mod,
                                      u64 primitive_root) {
    if (A.empty() || B.empty()) return {};

#if defined(__AVX2__) || defined(__SSE2__)
    // SIMD Montgomery path: odd modulus <= 2^31-1.
    // This keeps lane arithmetic in 32-bit space and uses vector Montgomery reduction.
    if ((mod & 1) && mod <= 0x7fffffffULL) {
        return multiply_poly_simd32(A, B, mod, primitive_root);
    }
#endif

    if (mod & 1) {
        return multiply_poly_mont64(A, B, mod, primitive_root);
    }

    // Fallback to the original baseline if modulus is even.
    return multiply_poly_baseline(A, B, mod, primitive_root);
}

// Optional high-precision timer.
// On Windows it uses QueryPerformanceCounter; elsewhere it falls back to chrono.
class HighPrecisionTimer {
public:
#ifdef _WIN32
    HighPrecisionTimer() {
        QueryPerformanceFrequency(&freq_);
        QueryPerformanceCounter(&start_);
    }

    double elapsed_ms() const {
        LARGE_INTEGER now;
        QueryPerformanceCounter(&now);
        return 1000.0 * static_cast<double>(now.QuadPart - start_.QuadPart)
               / static_cast<double>(freq_.QuadPart);
    }

private:
    LARGE_INTEGER freq_{};
    LARGE_INTEGER start_{};
#else
    HighPrecisionTimer() : start_(std::chrono::high_resolution_clock::now()) {}

    double elapsed_ms() const {
        auto now = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

private:
    std::chrono::high_resolution_clock::time_point start_;
#endif
};

int main(int argc, char* argv[]) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string input_name = "input.txt";
    std::string output_name = "output.txt";
    if (argc >= 2) input_name = argv[1];
    if (argc >= 3) output_name = argv[2];

    std::ifstream fin(input_name);
    std::ofstream fout(output_name);

    if (!fin.is_open()) {
        std::cerr << "Failed to open input file: " << input_name << '\n';
        return 1;
    }
    if (!fout.is_open()) {
        std::cerr << "Failed to open output file: " << output_name << '\n';
        return 1;
    }

    u64 mod;
    size_t n, m;

    fin >> mod;
    fin >> n >> m;

    std::vector<u64> A(n), B(m);
    for (size_t i = 0; i < n; ++i) {
        i64 x;
        fin >> x;
        A[i] = normalize(x, mod);
    }
    for (size_t i = 0; i < m; ++i) {
        i64 x;
        fin >> x;
        B[i] = normalize(x, mod);
    }

    const u64 primitive_root = 3;
    HighPrecisionTimer timer;

    std::vector<u64> C = multiply_poly(A, B, mod, primitive_root);
    std::cout << "Elapsed(ms): " << timer.elapsed_ms() << '\n';
    
    fout << C.size() << '\n';
    for (size_t i = 0; i < C.size(); ++i) {
        if (i) fout << ' ';
        fout << C[i];
    }
    fout << '\n';

    

    return 0;
}