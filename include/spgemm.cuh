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


        nvshmemx_buffer_unregister(d_B_remote_colinds);
        nvshmemx_buffer_unregister(d_B_remote_vals);


        CUDA_FREE_SAFE(d_B_remote_colinds);
        CUDA_FREE_SAFE(d_B_remote_vals);
        CUDA_FREE_SAFE(d_B_landing_colinds);
        CUDA_FREE_SAFE(d_B_landing_vals);
    }


    size_t flops;

    size_t * d_nnzflops;
    Triple * d_prods;

    int * d_doorbells;

    int * d_B_remote_colinds;
    float * d_B_remote_vals;

    int * d_B_landing_colinds;
    float * d_B_landing_vals;

};


struct SpgemmOptions
{
    int nfetch_warps = 8;
    int ncompute_warps = 8;
};


template <typename Task>
struct TaskQueue
{

    TaskQueue(){}

    TaskQueue(int ntasks): ntasks(ntasks), head_offset(0)
    {
        CUDA_CHECK(cudaMalloc(&d_tasks, sizeof(Task) * ntasks));
        h_tasks = new Task[ntasks];
    }


    inline void sync_tasks()
    {
        h2d_copy(d_tasks, ntasks, h_tasks);
    }


    ~TaskQueue()
    {
        CUDA_FREE_SAFE(d_tasks);
        delete[] h_tasks;
    }


    int ntasks;
    Task * d_tasks;
    Task * h_tasks;
    int head_offset;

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



