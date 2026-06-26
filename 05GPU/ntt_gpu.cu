#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#endif

using std::size_t;
using u64 = unsigned long long; 
using i64 = long long;

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(1); \
        } \
    } while (0)



__device__ inline u64 dev_add_mod(u64 a, u64 b, u64 mod) {
    a += b;
    if (a >= mod) a -= mod;
    return a;
}

__device__ inline u64 dev_sub_mod(u64 a, u64 b, u64 mod) {
    return (a >= b) ? (a - b) : (a + mod - b);
}


__device__ inline u64 dev_mul_mod(u64 a, u64 b, u64 mod) {
    u64 hi = __umul64hi(a, b);
    u64 lo = a * b;
    if (hi == 0) {
        return lo % mod;
    }
    
    // R = 2^64 % mod
    u64 R = (0ULL - mod) % mod;
    while (hi > 0) {
        u64 next_hi = __umul64hi(hi, R);
        u64 next_lo = hi * R;
        
        lo += next_lo;
        if (lo < next_lo) { 
            next_hi++;
        }
        hi = next_hi;
    }
    return lo % mod;
}

__device__ inline u64 dev_pow_mod(u64 a, u64 e, u64 mod) {
    u64 r = 1 % mod;
    while (e) {
        if (e & 1) r = dev_mul_mod(r, a, mod);
        a = dev_mul_mod(a, a, mod);
        e >>= 1;
    }
    return r;
}

__device__ size_t dev_reverse_bits(size_t x, int bits) {
    size_t res = 0;
    for (int i = 0; i < bits; i++) {
        if ((x >> i) & 1) {
            res |= (1ULL << (bits - 1 - i));
        }
    }
    return res;
}

static inline u64 host_mul_mod(u64 a, u64 b, u64 mod) {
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

static u64 host_pow_mod(u64 a, u64 e, u64 mod) {
    u64 r = 1 % mod;
    while (e) {
        if (e & 1) r = host_mul_mod(r, a, mod);
        a = host_mul_mod(a, a, mod);
        e >>= 1;
    }
    return r;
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

__global__ void init_array_kernel(u64* d_arr, const i64* d_src, size_t src_size, size_t n, u64 mod) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (idx < src_size) {
            i64 r = d_src[idx] % static_cast<i64>(mod);
            if (r < 0) r += static_cast<i64>(mod);
            d_arr[idx] = static_cast<u64>(r);
        } else {
            d_arr[idx] = 0;
        }
    }
}

__global__ void init_twiddle_kernel(u64* d_w_table, u64 base_w, size_t n, u64 mod) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        d_w_table[idx] = dev_pow_mod(base_w, idx, mod);
    }
}

__global__ void bit_reverse_kernel(u64* d_a, size_t n, int bits) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        size_t j = dev_reverse_bits(i, bits);
        if (i < j) {
            u64 tmp = d_a[i];
            d_a[i] = d_a[j];
            d_a[j] = tmp;
        }
    }
}

__global__ void ntt_stage_kernel(u64* d_a, const u64* d_w_table, size_t n, size_t len, size_t max_n, u64 mod) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t half = len >> 1;
    if (idx < n / 2) {
        size_t group = idx / half; 
        size_t j = idx % half;     
        size_t pos_u = group * len + j;
        size_t pos_v = pos_u + half;

        size_t w_idx = j * (max_n / len);
        u64 w = d_w_table[w_idx];

        u64 u = d_a[pos_u];
        u64 v = dev_mul_mod(d_a[pos_v], w, mod);

        d_a[pos_u] = dev_add_mod(u, v, mod);
        d_a[pos_v] = dev_sub_mod(u, v, mod);
    }
}

__global__ void pointwise_mul_kernel(u64* d_a, const u64* d_b, size_t n, u64 mod) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        d_a[idx] = dev_mul_mod(d_a[idx], d_b[idx], mod);
    }
}

__global__ void scale_kernel(u64* d_a, size_t n, u64 inv_n, u64 mod) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        d_a[idx] = dev_mul_mod(d_a[idx], inv_n, mod);
    }
}

std::vector<u64> multiply_poly_gpu(const std::vector<i64>& A, const std::vector<i64>& B, u64 mod, u64 primitive_root) {
    if (A.empty() || B.empty()) return {};

    const size_t need = A.size() + B.size() - 1;
    size_t n = 1;
    int bits = 0;
    while (n < need) {
        n <<= 1;
        bits++;
    }

    i64 *d_src_A, *d_src_B;
    u64 *d_A, *d_B, *d_W_fwd, *d_W_inv;
    CUDA_CHECK(cudaMalloc(&d_src_A, A.size() * sizeof(i64)));
    CUDA_CHECK(cudaMalloc(&d_src_B, B.size() * sizeof(i64)));
    CUDA_CHECK(cudaMalloc(&d_A, n * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_B, n * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_W_fwd, n * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_W_inv, n * sizeof(u64)));

    CUDA_CHECK(cudaMemcpy(d_src_A, A.data(), A.size() * sizeof(i64), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_src_B, B.data(), B.size() * sizeof(i64), cudaMemcpyHostToDevice));

    const int BLOCK_SIZE = 256;
    size_t grid_size_n = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    init_array_kernel<<<grid_size_n, BLOCK_SIZE>>>(d_A, d_src_A, A.size(), n, mod);
    init_array_kernel<<<grid_size_n, BLOCK_SIZE>>>(d_B, d_src_B, B.size(), n, mod);

    u64 base_w_fwd = host_pow_mod(primitive_root, (mod - 1) / n, mod);
    u64 base_w_inv = host_pow_mod(base_w_fwd, mod - 2, mod);

    init_twiddle_kernel<<<grid_size_n, BLOCK_SIZE>>>(d_W_fwd, base_w_fwd, n, mod);
    init_twiddle_kernel<<<grid_size_n, BLOCK_SIZE>>>(d_W_inv, base_w_inv, n, mod);

    bit_reverse_kernel<<<grid_size_n, BLOCK_SIZE>>>(d_A, n, bits);
    bit_reverse_kernel<<<grid_size_n, BLOCK_SIZE>>>(d_B, n, bits);

    size_t grid_butterflies = ((n / 2) + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (size_t len = 2; len <= n; len <<= 1) {
        ntt_stage_kernel<<<grid_butterflies, BLOCK_SIZE>>>(d_A, d_W_fwd, n, len, n, mod);
        ntt_stage_kernel<<<grid_butterflies, BLOCK_SIZE>>>(d_B, d_W_fwd, n, len, n, mod);
    }

    pointwise_mul_kernel<<<grid_size_n, BLOCK_SIZE>>>(d_A, d_B, n, mod);

    bit_reverse_kernel<<<grid_size_n, BLOCK_SIZE>>>(d_A, n, bits);
    for (size_t len = 2; len <= n; len <<= 1) {
        ntt_stage_kernel<<<grid_butterflies, BLOCK_SIZE>>>(d_A, d_W_inv, n, len, n, mod);
    }

    u64 inv_n = host_pow_mod(static_cast<u64>(n), mod - 2, mod);
    scale_kernel<<<grid_size_n, BLOCK_SIZE>>>(d_A, n, inv_n, mod);

    std::vector<u64> h_C(n);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_A, n * sizeof(u64), cudaMemcpyDeviceToHost));

    cudaFree(d_src_A); cudaFree(d_src_B);
    cudaFree(d_A); cudaFree(d_B);
    cudaFree(d_W_fwd); cudaFree(d_W_inv);

    h_C.resize(need);
    return h_C;
}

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

    if (!fin.is_open() || !fout.is_open()) {
        std::cerr << "Failed to open files.\n";
        return 1;
    }

    HighPrecisionTimer input_timer;

    u64 mod;
    size_t n, m;
    fin >> mod;
    fin >> n >> m;

    std::vector<i64> A(n), B(m);
    for (size_t i = 0; i < n; ++i)
        fin >> A[i];
    for (size_t i = 0; i < m; ++i)
        fin >> B[i];

    double input_time = input_timer.elapsed_ms();

    const u64 primitive_root = 3;

    HighPrecisionTimer execute_timer;
    std::vector<u64> C = multiply_poly_gpu(A, B, mod, primitive_root);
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
    std::cout << "GPU Execution Time(ms):  " << execute_time << '\n';
    std::cout << "Output Time(ms):         " << output_time << '\n';
    std::cout << "Total Time(ms):          " << total_time << '\n';

    return 0;
}