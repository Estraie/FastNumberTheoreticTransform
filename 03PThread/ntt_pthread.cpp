#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <pthread.h>
#include <thread>

using std::size_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

static constexpr bool USE_MULTI_MOD_CRT = false;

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

static u64 pow_mod(u64 a, u64 e, u64 mod) {
    u64 r = 1 % mod;
    while (e) {
        if (e & 1) r = mul_mod(r, a, mod);
        a = mul_mod(a, a, mod);
        e >>= 1;
    }
    return r;
}

static u64 inv_mod_prime(u64 a, u64 mod) {
    return pow_mod(a, mod - 2, mod);
}

static void bit_reverse(std::vector<u64>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
}

struct NTTShared {
    std::vector<u64>* a = nullptr;
    size_t n = 0;
    u64 mod = 0;
    u64 primitive_root = 0;
    bool invert = false;
    int threads = 1;
    pthread_barrier_t barrier{};
};

struct NTTWorkerArg {
    NTTShared* shared = nullptr;
    int tid = 0;
};

static void* ntt_worker_main(void* p) {
    auto* arg = static_cast<NTTWorkerArg*>(p);
    NTTShared* s = arg->shared;
    const int tid = arg->tid;
    const int T = s->threads;
    std::vector<u64>& a = *s->a;

    for (size_t len = 2; len <= s->n; len <<= 1) {
        const size_t blocks = s->n / len;
        const size_t start_block = blocks * static_cast<size_t>(tid) / static_cast<size_t>(T);
        const size_t end_block = blocks * static_cast<size_t>(tid + 1) / static_cast<size_t>(T);

        u64 wlen = pow_mod(s->primitive_root, (s->mod - 1) / len, s->mod);
        if (s->invert) wlen = inv_mod_prime(wlen, s->mod);

        const size_t half = len >> 1;
        for (size_t blk = start_block; blk < end_block; ++blk) {
            const size_t base = blk * len;
            u64 w = 1;
            for (size_t j = 0; j < half; ++j) {
                const u64 u = a[base + j];
                const u64 v = mul_mod(a[base + j + half], w, s->mod);
                a[base + j] = add_mod(u, v, s->mod);
                a[base + j + half] = sub_mod(u, v, s->mod);
                w = mul_mod(w, wlen, s->mod);
            }
        }

        pthread_barrier_wait(&s->barrier);
    }

    if (s->invert) {
        const u64 inv_n = inv_mod_prime(static_cast<u64>(s->n), s->mod);
        const size_t start = s->n * static_cast<size_t>(tid) / static_cast<size_t>(T);
        const size_t end = s->n * static_cast<size_t>(tid + 1) / static_cast<size_t>(T);
        for (size_t i = start; i < end; ++i) {
            a[i] = mul_mod(a[i], inv_n, s->mod);
        }
    }

    pthread_barrier_wait(&s->barrier);
    return nullptr;
}

static void ntt_parallel(std::vector<u64>& a,
                         bool invert,
                         u64 mod,
                         u64 primitive_root,
                         int threads) {
    const size_t n = a.size();
    if (n == 0) return;
    if ((n & (n - 1)) != 0) {
        throw std::runtime_error("NTT size must be a power of two");
    }

    bit_reverse(a);

    if (threads < 1) threads = 1;
    if (threads > static_cast<int>(n / 2)) threads = static_cast<int>(std::max<size_t>(1, n / 2));

    NTTShared shared;
    shared.a = &a;
    shared.n = n;
    shared.mod = mod;
    shared.primitive_root = primitive_root;
    shared.invert = invert;
    shared.threads = threads;
    pthread_barrier_init(&shared.barrier, nullptr, static_cast<unsigned>(threads));

    std::vector<pthread_t> workers(static_cast<size_t>(threads));
    std::vector<NTTWorkerArg> args(static_cast<size_t>(threads));

    for (int t = 0; t < threads; ++t) {
        args[static_cast<size_t>(t)].shared = &shared;
        args[static_cast<size_t>(t)].tid = t;
        pthread_create(&workers[static_cast<size_t>(t)], nullptr, ntt_worker_main, &args[static_cast<size_t>(t)]);
    }

    for (int t = 0; t < threads; ++t) {
        pthread_join(workers[static_cast<size_t>(t)], nullptr);
    }

    pthread_barrier_destroy(&shared.barrier);
}

static std::vector<u64> multiply_poly_mod_parallel(const std::vector<u64>& A,
                                                   const std::vector<u64>& B,
                                                   u64 mod,
                                                   u64 primitive_root,
                                                   int threads) {
    if (A.empty() || B.empty()) return {};

    const size_t need = A.size() + B.size() - 1;
    size_t n = 1;
    while (n < need) n <<= 1;

    std::vector<u64> fa(n, 0), fb(n, 0);

    for (size_t i = 0; i < A.size(); ++i) fa[i] = A[i] % mod;
    for (size_t i = 0; i < B.size(); ++i) fb[i] = B[i] % mod;

    ntt_parallel(fa, false, mod, primitive_root, threads);
    ntt_parallel(fb, false, mod, primitive_root, threads);

    for (size_t i = 0; i < n; ++i) {
        fa[i] = mul_mod(fa[i], fb[i], mod);
    }

    ntt_parallel(fa, true, mod, primitive_root, threads);

    fa.resize(need);
    return fa;
}

struct CRTJob {
    const std::vector<u64>* A = nullptr;
    const std::vector<u64>* B = nullptr;
    u64 mod = 0;
    u64 primitive_root = 0;
    int ntt_threads = 1;
    std::vector<u64> result;
};

static void* crt_job_main(void* p) {
    auto* job = static_cast<CRTJob*>(p);
    job->result = multiply_poly_mod_parallel(*job->A, *job->B, job->mod, job->primitive_root, job->ntt_threads);
    return nullptr;
}

class HighPrecisionTimer {
public:
    HighPrecisionTimer() : start_(std::chrono::high_resolution_clock::now()) {}

    double elapsed_ms() const {
        auto now = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

private:
    std::chrono::high_resolution_clock::time_point start_;
};

static std::vector<u64> multiply_poly(const std::vector<u64>& A,
                                      const std::vector<u64>& B,
                                      u64 target_mod) {
    if (A.empty() || B.empty()) return {};

    const int hw = []() -> int {
        unsigned int x = std::thread::hardware_concurrency();
        if (x == 0) return 4;
        return static_cast<int>(x);
    }();

    if (!USE_MULTI_MOD_CRT) {
        return multiply_poly_mod_parallel(A, B, target_mod, 3ULL, hw);
    }

    static const std::array<u64, 4> kMods = {
        167772161ULL,
        469762049ULL,
        998244353ULL,
        1004535809ULL
    };

    static const std::array<u64, 4> kRoots = {
        3ULL, 3ULL, 3ULL, 3ULL
    };

    struct CRT4Precomp {
        u64 inv01;
        u64 inv012;
        u64 inv0123;
        u64 m0_mod_m2;
        u64 m01_mod_m2;
        u64 m0_mod_m3;
        u64 m01_mod_m3;
        u64 m012_mod_m3;
    };

    static const CRT4Precomp crt = []() {
        CRT4Precomp pc{};

        const u64 m0 = kMods[0];
        const u64 m1 = kMods[1];
        const u64 m2 = kMods[2];
        const u64 m3 = kMods[3];

        pc.inv01 = inv_mod_prime(m0 % m1, m1);

        pc.m0_mod_m2 = m0 % m2;
        pc.m01_mod_m2 = mul_mod(m0 % m2, m1 % m2, m2);
        pc.inv012 = inv_mod_prime(pc.m01_mod_m2, m2);

        pc.m0_mod_m3 = m0 % m3;
        pc.m01_mod_m3 = mul_mod(m0 % m3, m1 % m3, m3);
        pc.m012_mod_m3 = mul_mod(pc.m01_mod_m3, m2 % m3, m3);
        pc.inv0123 = inv_mod_prime(pc.m012_mod_m3, m3);

        return pc;
    }();

    const int ntt_threads = std::max(2, hw / 4);

    std::array<CRTJob, 4> jobs;
    std::array<pthread_t, 4> job_threads{};

    for (size_t i = 0; i < 4; ++i) {
        jobs[i].A = &A;
        jobs[i].B = &B;
        jobs[i].mod = kMods[i];
        jobs[i].primitive_root = kRoots[i];
        jobs[i].ntt_threads = ntt_threads;

        pthread_create(&job_threads[i], nullptr, crt_job_main, &jobs[i]);
    }

    for (auto& th : job_threads) {
        pthread_join(th, nullptr);
    }

    const size_t need = A.size() + B.size() - 1;
    std::vector<u64> C(need);

    const u64 m0 = kMods[0];
    const u64 m1 = kMods[1];
    const u64 m2 = kMods[2];

    for (size_t i = 0; i < need; ++i) {
        const u64 r0 = jobs[0].result[i];
        const u64 r1 = jobs[1].result[i];
        const u64 r2 = jobs[2].result[i];
        const u64 r3 = jobs[3].result[i];

        const u64 t0 = r0;

        const u64 t1 = mul_mod(
            sub_mod(r1, t0 % m1, m1),
            crt.inv01,
            m1
        );

        const u64 x01_m2 =
            ((t0 % m2)
            + mul_mod(crt.m0_mod_m2, t1, m2)) % m2;

        const u64 t2 = mul_mod(
            sub_mod(r2, x01_m2, m2),
            crt.inv012,
            m2
        );

        u64 x012_m3 =
            ((t0 % kMods[3])
            + mul_mod(crt.m0_mod_m3, t1, kMods[3])) % kMods[3];

        x012_m3 =
            (x012_m3
            + mul_mod(crt.m01_mod_m3, t2, kMods[3])) % kMods[3];

        const u64 t3 = mul_mod(
            sub_mod(r3, x012_m3, kMods[3]),
            crt.inv0123,
            kMods[3]
        );

        const u64 tm = target_mod;

        u64 result = 0;
        u64 base = 1 % tm;

        result = (result + mul_mod(t0 % tm, base, tm)) % tm;
        base = mul_mod(base, m0 % tm, tm);

        result = (result + mul_mod(t1 % tm, base, tm)) % tm;
        base = mul_mod(base, m1 % tm, tm);

        result = (result + mul_mod(t2 % tm, base, tm)) % tm;
        base = mul_mod(base, m2 % tm, tm);

        result = (result + mul_mod(t3 % tm, base, tm)) % tm;

        C[i] = result;
    }

    return C;
}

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

    u64 target_mod;
    size_t n, m;

    fin >> target_mod;
    fin >> n >> m;

    std::vector<u64> A(n), B(m);

    for (size_t i = 0; i < n; ++i) {
        i64 x;
        fin >> x;
        A[i] = normalize(x, target_mod);
    }

    for (size_t i = 0; i < m; ++i) {
        i64 x;
        fin >> x;
        B[i] = normalize(x, target_mod);
    }

    HighPrecisionTimer timer;

    std::vector<u64> C = multiply_poly(A, B, target_mod);

    std::cout << "Elapsed(ms): " << timer.elapsed_ms() << '\n';

    fout << C.size() << '\n';

    for (size_t i = 0; i < C.size(); ++i) {
        if (i) fout << ' ';
        fout << C[i];
    }

    fout << '\n';

    std::cout << "Write output done." << '\n';

    return 0;
}