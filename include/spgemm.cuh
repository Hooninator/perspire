#pragma once

#include "csr.cuh"


namespace perspire
{


struct SpgemmHandle
{

    SpgemmHandle(){}


    ~SpgemmHandle()
    {
        CUDA_FREE_SAFE(d_nnzflops);
        CUDA_FREE_SAFE(d_prods);
        CUDA_FREE_SAFE(d_doorbells);
        CUDA_FREE_SAFE(d_nnzids);


        nvshmemx_buffer_unregister(d_B_remote_colinds);
        nvshmemx_buffer_unregister(d_B_remote_vals);


        CUDA_FREE_SAFE(d_B_remote_colinds);
        CUDA_FREE_SAFE(d_B_remote_vals);
        CUDA_FREE_SAFE(d_B_landing_colinds);
        CUDA_FREE_SAFE(d_B_landing_vals);
        CUDA_FREE_SAFE(d_states);
    }


    size_t flops;

    size_t * d_nnzflops;
    Triple * d_prods;

    cuda::std::atomic<int> * d_nnzids;
    cuda::std::atomic<int> * d_doorbells;

    int d_B_offset;

    int * d_B_remote_colinds;
    float * d_B_remote_vals;

    int * d_B_landing_colinds;
    float * d_B_landing_vals;


    curandState * d_states;

};


struct SpgemmOptions
{
    static constexpr int nfetch_warps = 8;
    static constexpr int ncompute_warps = 8;
    static constexpr int nblocks = 256;


    __device__ inline int compute_wid(int wid)
    {
        return wid;
    }

    __device__ inline int fetch_wid(int wid)
    {
        return wid - ncompute_warps;
    }

    __device__ inline bool is_compute(int wid)
    {
        return wid < ncompute_warps;
    }

    __device__ inline bool is_fetch(int wid)
    {
        return wid >= ncompute_warps;
    }

};


template <typename Task>
struct TaskQueue
{

    TaskQueue(){}

    TaskQueue(int ntasks): ntasks(ntasks)
    {
        CUDA_CHECK(cudaMalloc(&d_tasks, sizeof(Task) * ntasks));
        CUDA_CHECK(cudaMalloc(&d_head_offset, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_head_offset, 0, sizeof(int)));
        h_tasks = new Task[ntasks];
    }


    inline void sync_tasks()
    {
        h2d_copy(d_tasks, ntasks, h_tasks);
    }


    ~TaskQueue()
    {
        CUDA_FREE_SAFE(d_tasks);
        CUDA_FREE_SAFE(d_head_offset);
        delete[] h_tasks;
    }


    int ntasks;
    Task * d_tasks;
    Task * h_tasks;
    int * d_head_offset;

};


struct FetchTask
{
    FetchTask(){}
    int nnz_idx;
};


struct RowTask
{
    RowTask(){}

    ~RowTask()
    {
        delete fetch_tasks;
    }

    int rowidx;
    int row_nnz;
    TaskQueue<FetchTask> * fetch_tasks;
};



DistCSR spgemm_main(SpgemmOptions& opts, DistCSR& A, DistCSR& B);

void test();

} //perspire



