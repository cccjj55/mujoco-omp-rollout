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

struct OmpPool {
    mjModel* model = nullptr;
    int n_threads = 1;
    std::vector<mjData*> thread_data;
};

double compute_spread_pct(double best_s, double median_s) {
    if (best_s <= 0.0) return 0.0;
    return (median_s - best_s) / best_s * 100.0;
}

OmpPool* create_pool(const char* xml_path, int workers) {
    if (!xml_path || workers <= 0) return nullptr;
    char err[1024] = {0};
    mjModel* model = mj_loadXML(xml_path, nullptr, err, sizeof(err));
    if (!model) {
        std::fprintf(stderr, "mj_loadXML failed: %s\n", err);
        return nullptr;
    }

    auto* pool = new OmpPool();
    pool->model = model;
    pool->n_threads = workers;
    pool->thread_data.assign(static_cast<size_t>(workers), nullptr);
    for (int w = 0; w < workers; ++w) {
        pool->thread_data[static_cast<size_t>(w)] = mj_makeData(model);
        if (!pool->thread_data[static_cast<size_t>(w)]) {
            std::fprintf(stderr, "mj_makeData failed for worker %d\n", w);
            for (int k = 0; k < w; ++k) mj_deleteData(pool->thread_data[static_cast<size_t>(k)]);
            mj_deleteModel(model);
            delete pool;
            return nullptr;
        }
    }
    return pool;
}

void destroy_pool(OmpPool* pool) {
    if (!pool) return;
    for (mjData* d : pool->thread_data) {
        if (d) mj_deleteData(d);
    }
    if (pool->model) mj_deleteModel(pool->model);
    delete pool;
}

}  // namespace

extern "C" {

void* mj_omp_pool_create(const char* xml_path, int n_threads) {
    return static_cast<void*>(create_pool(xml_path, n_threads));
}

int mj_omp_pool_nq(void* handle) {
    auto* pool = static_cast<OmpPool*>(handle);
    return (pool && pool->model) ? pool->model->nq : -1;
}

int mj_omp_pool_step(void* handle, int n_envs, int n_steps, const double* qpos0_arr,
                     double* qpos_final_out, double* elapsed_s_out) {
    auto* pool = static_cast<OmpPool*>(handle);
    if (!pool || !pool->model || n_envs <= 0 || n_steps <= 0) return -1;

    omp_set_dynamic(0);
    omp_set_num_threads(pool->n_threads);
    const mjModel* model = pool->model;
    const int nq = model->nq;

    const auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n_envs; ++t) {
        mjData* d = pool->thread_data[static_cast<size_t>(omp_get_thread_num())];
        mj_resetData(model, d);
        if (qpos0_arr && nq > 0) {
            std::memcpy(d->qpos, qpos0_arr + static_cast<size_t>(t) * nq,
                        static_cast<size_t>(nq) * sizeof(double));
        }
        for (int s = 0; s < n_steps; ++s) {
            mj_step(model, d);
        }
        if (qpos_final_out && nq > 0) {
            std::memcpy(qpos_final_out + static_cast<size_t>(t) * nq, d->qpos,
                        static_cast<size_t>(nq) * sizeof(double));
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (elapsed_s_out) {
        *elapsed_s_out = std::chrono::duration<double>(t1 - t0).count();
    }
    return 0;
}

void mj_omp_pool_destroy(void* handle) {
    destroy_pool(static_cast<OmpPool*>(handle));
}

}  // extern "C"

#ifndef BUILD_SHARED_LIB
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

    OmpPool* pool = create_pool(xml_path, workers);
    if (!pool) return 2;

    omp_set_dynamic(0);
    omp_set_num_threads(workers);
    const mjModel* model = pool->model;

    // Untimed warmup: materialize OpenMP threads, touch pages, warm caches.
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < tasks; ++t) {
        mjData* d = pool->thread_data[static_cast<size_t>(omp_get_thread_num())];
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
            mjData* d = pool->thread_data[static_cast<size_t>(omp_get_thread_num())];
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

    destroy_pool(pool);
    return 0;
}
#endif
