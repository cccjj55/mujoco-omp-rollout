#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <omp.h>
#include "mujoco/mujoco.h"

namespace {

double compute_spread_pct(double best_s, double median_s) {
    if (best_s <= 0.0) return 0.0;
    return (median_s - best_s) / best_s * 100.0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr,
                     "Usage: %s <xml_path> <tasks> <steps> <workers> <reps> [qpos0]\n",
                     argv[0]);
        return 1;
    }

    const char* xml_path = argv[1];
    const int tasks = std::atoi(argv[2]);
    const int steps = std::atoi(argv[3]);
    const int workers = std::atoi(argv[4]);
    const int reps = std::atoi(argv[5]);
    const double qpos0 = (argc >= 7) ? std::atof(argv[6]) : 0.25;

    if (tasks <= 0 || steps <= 0 || workers <= 0 || reps <= 0) {
        std::fprintf(stderr, "All numeric counts must be positive.\n");
        return 1;
    }

    char err[1024] = {0};
    mjModel* model = mj_loadXML(xml_path, nullptr, err, sizeof(err));
    if (!model) {
        std::fprintf(stderr, "mj_loadXML failed: %s\n", err);
        return 2;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(workers);

    std::vector<mjData*> thread_data(static_cast<size_t>(workers), nullptr);
    for (int w = 0; w < workers; ++w) {
        thread_data[static_cast<size_t>(w)] = mj_makeData(model);
        if (!thread_data[static_cast<size_t>(w)]) {
            std::fprintf(stderr, "mj_makeData failed for worker %d\n", w);
            for (int k = 0; k < w; ++k) mj_deleteData(thread_data[static_cast<size_t>(k)]);
            mj_deleteModel(model);
            return 3;
        }
    }

    // Untimed warmup: materialize OpenMP threads, touch pages, warm caches.
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < tasks; ++t) {
        mjData* d = thread_data[static_cast<size_t>(omp_get_thread_num())];
        mj_resetData(model, d);
        if (model->nq > 0) d->qpos[0] = qpos0;
        for (int s = 0; s < steps; ++s) {
            mj_step(model, d);
        }
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(reps));
    double last_checksum = 0.0;

    for (int r = 0; r < reps; ++r) {
        double sum = 0.0;
        const auto t0 = std::chrono::steady_clock::now();

        #pragma omp parallel for schedule(static) reduction(+:sum)
        for (int t = 0; t < tasks; ++t) {
            mjData* d = thread_data[static_cast<size_t>(omp_get_thread_num())];
            mj_resetData(model, d);
            if (model->nq > 0) d->qpos[0] = qpos0;
            for (int s = 0; s < steps; ++s) {
                mj_step(model, d);
            }
            for (int q = 0; q < model->nq; ++q) {
                sum += d->qpos[q];
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double>(t1 - t0).count());
        last_checksum = sum;
    }

    std::sort(samples.begin(), samples.end());
    const double best_s = samples.front();
    const double median_s = (samples.size() % 2 == 1)
        ? samples[samples.size() / 2]
        : 0.5 * (samples[samples.size() / 2 - 1] + samples[samples.size() / 2]);
    const double spread_pct = compute_spread_pct(best_s, median_s);

    std::printf(
        "{\"best_s\": %.9f, \"median_s\": %.9f, \"spread_pct\": %.4f, \"checksum\": %.9f}\n",
        best_s, median_s, spread_pct, last_checksum);

    for (mjData* d : thread_data) {
        mj_deleteData(d);
    }
    mj_deleteModel(model);
    return 0;
}
