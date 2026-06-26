#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#endif

using std::size_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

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

// In-place iterative radix-2 NTT.
static void ntt(std::vector<u64>& a, bool invert, u64 mod, u64 primitive_root) {
    const size_t n = a.size();

    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }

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

// Multiplies two polynomials under one NTT-friendly modulus.
static std::vector<u64> multiply_poly(const std::vector<u64>& A,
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

    ntt(fa, false, mod, primitive_root);
    ntt(fb, false, mod, primitive_root);

    for (size_t i = 0; i < n; ++i) fa[i] = mul_mod(fa[i], fb[i], mod);

    ntt(fa, true, mod, primitive_root);
    fa.resize(need);
    return fa;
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

    HighPrecisionTimer total_timer;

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

    HighPrecisionTimer input_timer;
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
    double input_time = input_timer.elapsed_ms();

    const u64 primitive_root = 3;
    HighPrecisionTimer execute_timer;
    std::vector<u64> C = multiply_poly(A, B, mod, primitive_root);
    double execute_time = execute_timer.elapsed_ms();

    HighPrecisionTimer output_timer;
    fout << C.size() << '\n';
    for (size_t i = 0; i < C.size(); ++i) {
        if (i) fout << ' ';
        fout << C[i];
    }
    fout << '\n';
    fout.flush();
    double output_time = output_timer.elapsed_ms();

    double total_time = total_timer.elapsed_ms();

    std::cout << "Input Time(ms):          " << input_time << '\n';
    std::cout << "Execution Time(ms):      " << execute_time << '\n';
    std::cout << "Output Time(ms):         " << output_time << '\n';
    std::cout << "Total Time(ms):          " << total_time << '\n';

    return 0;
}