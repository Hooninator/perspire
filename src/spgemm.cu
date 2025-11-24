
#include "cub_wrappers.cuh"
#include "spgemm_numeric_kernel.cuh"


namespace perspire
{


__global__ void symbolic_nnzflops_kernel(int * A_colinds, const size_t nnz,
                                         const int B_loc_rows, int * B_rowptrs, size_t * d_nnzflops)
{
    const uint64_t tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid >= nnz) return;

    int j = A_colinds[tid];
    int target_pe = j / B_loc_rows;
    int j_loc = j % B_loc_rows;

    if (target_pe == nvshmem_my_pe())
    {
        d_nnzflops[tid] = B_rowptrs[j_loc + 1] - B_rowptrs[j_loc];
        return;
    }

    int recvbuf[2];
    recvbuf[0] = nvshmem_int_g(B_rowptrs + j_loc, target_pe);
    recvbuf[1] = nvshmem_int_g(B_rowptrs + j_loc + 1, target_pe);
    d_nnzflops[tid] = recvbuf[1] - recvbuf[0];
}


SpgemmHandle spgemm_symbolic(SpgemmOptions& opts, DistCSR& A, DistCSR& B)
{
    SpgemmHandle handle;

    CUDA_CHECK(cudaMalloc(&(handle.d_nnzflops), sizeof(size_t) * A.loc_nnz));

    // For kth nonzero in local A with colidx j, set d_nnzflops[k] = B.rowptrs[j + 1] - B.rowptrs[j]
    size_t nthreads = 256;
    size_t nblocks = (size_t)std::ceil((double)A.loc_nnz / (double)nthreads);
    symbolic_nnzflops_kernel<<<nblocks, nthreads>>>
        (A.ds_colinds, A.loc_nnz, B.loc_nrows, B.ds_rowptrs, handle.d_nnzflops);
    CUDA_CHECK(cudaDeviceSynchronize());


    // Sum d_nnzflops to get total flops
    size_t * d_flops;
    CUDA_CHECK(cudaMalloc(&d_flops, sizeof(size_t)));
    cub_sum(handle.d_nnzflops, d_flops, A.loc_nnz);
    CUDA_CHECK(cudaDeviceSynchronize());
    d2h_copy(&(handle.flops), 1, d_flops);
    par_print("FLOPS(C_local): %zu\n", handle.flops);


    // Allocate buffer of size FLOPS
    CUDA_CHECK(cudaMalloc(&(handle.d_prods), sizeof(Triple) * handle.flops));


    // B_remote, B_landing
    int max_B_nnz;
    MPI_Allreduce(&B.loc_nnz, &max_B_nnz, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    CUDA_CHECK(cudaMalloc(&handle.d_B_remote_colinds, sizeof(int) * max_B_nnz * opts.nfetch_warps));
    CUDA_CHECK(cudaMalloc(&handle.d_B_remote_vals, sizeof(float) * max_B_nnz * opts.nfetch_warps));
    CUDA_CHECK(cudaMalloc(&handle.d_B_landing_colinds, sizeof(int) * max_B_nnz * opts.ncompute_warps));
    CUDA_CHECK(cudaMalloc(&handle.d_B_landing_vals, sizeof(float) * max_B_nnz * opts.ncompute_warps));

    nvshmemx_buffer_register(handle.d_B_remote_colinds, sizeof(int) * max_B_nnz * opts.nfetch_warps);
    nvshmemx_buffer_register(handle.d_B_remote_vals, sizeof(float) * max_B_nnz * opts.nfetch_warps);


    // Doobell array
    CUDA_CHECK(cudaMalloc(&(handle.d_doorbells), sizeof(int) * opts.ncompute_warps));


    par_print("done symbolic\n");
    return handle;
}


TaskQueue<RowTask> spgemm_task_queue(DistCSR& A, DistCSR& B)
{

    par_print("Starting task queue\n");

    // Task queue
    TaskQueue<RowTask> tasks(A.loc_nrows);


    // Build tasks on the host for now
    int * h_A_rowptrs = d2h_copy(A.ds_rowptrs, A.loc_nrows+1);
    int * h_A_colinds = d2h_copy(A.ds_colinds, A.loc_nnz);
    

    for (int i=0; i<A.loc_nrows; i++)
    {

        tasks.h_tasks[i].rowidx = i;
        tasks.h_tasks[i].row_nnz = h_A_rowptrs[i + 1] - h_A_rowptrs[i];
        tasks.h_tasks[i].fetch_tasks = new TaskQueue<FetchTask>(tasks.h_tasks[i].row_nnz); 

        int k = 0;
        for (int j=h_A_rowptrs[i]; j<h_A_rowptrs[i+1]; j++)
        {
            tasks.h_tasks[i].fetch_tasks->h_tasks[k++].nnz_idx = j;
        }

        tasks.h_tasks[i].fetch_tasks->sync_tasks();
    }


    tasks.sync_tasks();


    // Cleanup
    free(h_A_rowptrs);
    free(h_A_colinds);

    par_print("Done task queue\n");

    return tasks;
}



void spgemm_numeric(SpgemmHandle& handle, TaskQueue<RowTask>& tasks, SpgemmOptions& opts, DistCSR& A, DistCSR& B)
{

    par_print("spgemm numeric\n");


    const size_t nblocks = 1024;
    const size_t nthreads = 1024;

    spgemm_numeric_kernel<<<nblocks, nthreads>>>(handle, opts, A, B);
    CUDA_CHECK(cudaDeviceSynchronize());
}


COO spgemm_merge(SpgemmHandle& handle)
{
}


DistCSR spgemm_main(SpgemmOptions& opts, DistCSR& A, DistCSR& B)
{

    // symbolic
    SpgemmHandle handle = spgemm_symbolic(opts, A, B);
    

    // Task queue
    TaskQueue<RowTask> tasks = spgemm_task_queue(A, B);


    // persistent numeric kernel
    spgemm_numeric(handle, tasks, opts, A, B);


    // merge
    COO C_coo = spgemm_merge(handle);


    // convert to CSR, return
}



void test()
{
    std::cout<<"Hello, nvshmem"<<std::endl;
}

} //perspire



