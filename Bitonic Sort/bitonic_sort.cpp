#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using Value = long long;
static constexpr Value INF = std::numeric_limits<Value>::max();

static bool is_power_of_two(int x) {
    return x > 0 && (x & (x - 1)) == 0;
}

static void merge_split_keep_half(const std::vector<Value>& a,
                                  const std::vector<Value>& b,
                                  std::vector<Value>& out,
                                  bool keep_low_half) {
    const std::size_t m = a.size();
    std::vector<Value> merged;
    merged.reserve(m * 2);

    std::merge(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(merged));

    out.resize(m);
    if (keep_low_half) {
        std::copy(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(m), out.begin());
    } else {
        std::copy(merged.begin() + static_cast<std::ptrdiff_t>(m), merged.end(), out.begin());
    }
}

static void print_sample(const std::vector<Value>& v, std::size_t real_n) {
    const std::size_t n = real_n;
    std::cout << "Sorted result (" << n << " elements):\n";
    if (n <= 64) {
        for (std::size_t i = 0; i < n; ++i) {
            std::cout << v[i] << (i + 1 == n ? '\n' : ' ');
        }
    } else {
        for (std::size_t i = 0; i < 32; ++i) std::cout << v[i] << ' ';
        std::cout << "... ";
        for (std::size_t i = n - 8; i < n; ++i) {
            std::cout << v[i] << (i + 1 == n ? '\n' : ' ');
        }
        std::cout << '\n';
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank = 0, world_size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (!is_power_of_two(world_size)) {
        if (world_rank == 0) {
            std::cerr << "Error: MPI process count p must be a power of two for bitonic sort.\n";
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
        MPI_Finalize();
        return 1;
    }

    long long N = 0;
    unsigned int seed = 114514u;

    if (world_rank == 0) {
        if (argc >= 2) {
            N = std::stoll(argv[1]);
        } else {
            N = 32; 
        }
        if (argc >= 3) {
            seed = static_cast<unsigned int>(std::stoul(argv[2]));
        }

        if (N <= 0) {
            std::cerr << "Error: N must be positive.\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
            MPI_Finalize();
            return 1;
        }
    }

    MPI_Bcast(&N, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&seed, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);

    const long long block_size_ll = (N + world_size - 1) / world_size;
    const int block_size = static_cast<int>(block_size_ll);
    const long long total_ll = block_size_ll * world_size;
    const int total = static_cast<int>(total_ll);

    std::vector<Value> global_data;
    if (world_rank == 0) {
        global_data.resize(total, INF);
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<Value> dist(0, 1000000);

        for (long long i = 0; i < N; ++i) {
            global_data[static_cast<std::size_t>(i)] = dist(rng);
        }

        std::cout << "Input data (" << N << " elements), padded to " << total
                  << " with INF for block distribution.\n";
    }

    std::vector<Value> local(block_size, INF);
    MPI_Scatter(world_rank == 0 ? global_data.data() : nullptr,
                block_size, MPI_LONG_LONG,
                local.data(),
                block_size, MPI_LONG_LONG,
                0, MPI_COMM_WORLD);

    std::sort(local.begin(), local.end());

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();


    std::vector<Value> received(block_size), merged(block_size);

    for (int size = 2; size <= world_size; size <<= 1) {
        for (int step = size >> 1; step > 0; step >>= 1) {
            const int partner = world_rank ^ step;

            const bool ascending = ((world_rank & size) == 0);

            const bool keep_low_half =
                ascending ? (world_rank < partner) : (world_rank > partner);

            MPI_Sendrecv(local.data(), block_size, MPI_LONG_LONG, partner, 0,
                         received.data(), block_size, MPI_LONG_LONG, partner, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            merge_split_keep_half(local, received, merged, keep_low_half);
            local.swap(merged);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    MPI_Gather(local.data(), block_size, MPI_LONG_LONG,
               world_rank == 0 ? global_data.data() : nullptr,
               block_size, MPI_LONG_LONG,
               0, MPI_COMM_WORLD);

    if (world_rank == 0) {
        std::vector<Value> result(global_data.begin(), global_data.begin() + N);

        bool ok = std::is_sorted(result.begin(), result.end());
        std::cout << "Bitonic sort finished.\n";
        std::cout << "MPI ranks = " << world_size
                  << ", N = " << N
                  << ", block size = " << block_size << '\n';
        std::cout << "Time = " << (t1 - t0) << " seconds\n";
        std::cout << "Verification: " << (ok ? "PASSED" : "FAILED") << '\n';

        print_sample(result, static_cast<std::size_t>(N));
    }

    MPI_Finalize();
    return 0;
}