
#include "cub_wrappers.cuh"
#include "spgemm_numeric_kernel.cuh"
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>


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

    CUDA_CHECK(cudaMalloc(&(handle.d_nnzflops), sizeof(size_t) * (A.loc_nnz + 1)));
    CUDA_CHECK(cudaMemset(handle.d_nnzflops, 0, sizeof(size_t)));

    // For kth nonzero in local A with colidx j, set d_nnzflops[k] = B.rowptrs[j + 1] - B.rowptrs[j]
    size_t nthreads = 256;
    size_t nblocks = (size_t)std::ceil((double)A.loc_nnz / (double)nthreads);
    symbolic_nnzflops_kernel<<<nblocks, nthreads>>>
        (A.ds_colinds, A.loc_nnz, B.loc_nrows, B.ds_rowptrs, handle.d_nnzflops + 1);
    CUDA_CHECK(cudaDeviceSynchronize());


    // Sum d_nnzflops to get total flops
    size_t * d_flops;
    CUDA_CHECK(cudaMalloc(&d_flops, sizeof(size_t)));
    cub_sum(handle.d_nnzflops+1, d_flops, A.loc_nnz);
    CUDA_CHECK(cudaDeviceSynchronize());
    d2h_copy(&(handle.flops), 1, d_flops);
    par_print("FLOPS(C_local): %zu\n", handle.flops);


    // Inclusive prefix sum
    // TODO: Can remove reduce above this 
    cub_inclusive_sum(handle.d_nnzflops+1, handle.d_nnzflops+1, A.loc_nnz);



    // Allocate buffer of size FLOPS
    CUDA_CHECK(cudaMalloc(&(handle.d_prods), sizeof(Triple) * handle.flops));


    // B_remote, B_landing
    int max_B_nnz;
    MPI_Allreduce(&B.loc_nnz, &max_B_nnz, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    CUDA_CHECK(cudaMalloc(&handle.d_B_remote_colinds, sizeof(int) * max_B_nnz * opts.nfetch_warps * opts.nblocks));
    CUDA_CHECK(cudaMalloc(&handle.d_B_remote_vals, sizeof(float) * max_B_nnz * opts.nfetch_warps * opts.nblocks));
    CUDA_CHECK(cudaMalloc(&handle.d_B_landing_colinds, sizeof(int) * max_B_nnz * opts.ncompute_warps * opts.nblocks));
    CUDA_CHECK(cudaMalloc(&handle.d_B_landing_vals, sizeof(float) * max_B_nnz * opts.ncompute_warps * opts.nblocks));

    nvshmemx_buffer_register(handle.d_B_remote_colinds, sizeof(int) * max_B_nnz * opts.nfetch_warps * opts.nblocks);
    nvshmemx_buffer_register(handle.d_B_remote_vals, sizeof(float) * max_B_nnz * opts.nfetch_warps * opts.nblocks);

    handle.d_B_offset = max_B_nnz;


    // Doobell arrays
    // TODO: Move these to a separate struct initialized in the numeric kernel that puts these in shared memory
    CUDA_CHECK(cudaMalloc(&(handle.d_doorbells), sizeof(cuda::std::atomic<int>) * opts.ncompute_warps * opts.nblocks));
    cuda::std::atomic<int> * h_doorbells = new cuda::std::atomic<int>[opts.ncompute_warps * opts.nblocks](-1);
    h2d_copy(handle.d_doorbells, opts.ncompute_warps * opts.nblocks, h_doorbells);

    CUDA_CHECK(cudaMalloc(&(handle.d_nnzids), sizeof(cuda::std::atomic<int>) * opts.ncompute_warps * opts.nblocks));
    h2d_copy(handle.d_nnzids, opts.ncompute_warps * opts.nblocks, h_doorbells);


    // curand states
    CUDA_CHECK(cudaMalloc(&handle.d_states, sizeof(curandState) * opts.nfetch_warps));

    delete[] h_doorbells;

    return handle;
}


TaskQueue<RowTask> spgemm_task_queue(DistCSR& A, DistCSR& B)
{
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

    return tasks;
}



void spgemm_numeric(SpgemmHandle& handle, TaskQueue<RowTask>& tasks, SpgemmOptions& opts, DistCSR& A, DistCSR& B)
{


    const size_t nblocks = opts.nblocks; //TODO: Tune
    const size_t nthreads = 32 * opts.ncompute_warps + 32 * opts.nfetch_warps;
    
    assert(nthreads/32 == opts.ncompute_warps + opts.nfetch_warps);
    assert(nthreads <= 1024);

    SpgemmHandle * d_handle = h2d_copy(&handle, 1);
    TaskQueue<RowTask> * d_tasks = h2d_copy(&tasks, 1);
    SpgemmOptions * d_opts = h2d_copy(&opts, 1);
    DistCSR * d_A = h2d_copy(&A, 1);
    DistCSR * d_B = h2d_copy(&B, 1);

    spgemm_numeric_kernel<<<nblocks, nthreads>>>(d_handle, d_tasks, d_opts, d_A, d_B);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_FREE_SAFE(d_handle);
    CUDA_FREE_SAFE(d_tasks);
    CUDA_FREE_SAFE(d_opts);
    CUDA_FREE_SAFE(d_A);
    CUDA_FREE_SAFE(d_B);

}


// Comparator for sorting Triples by (row, col)
struct TripleComparator
{
    __host__ __device__
    bool operator()(const Triple& a, const Triple& b) const
    {
        if (a.row != b.row) return a.row < b.row;
        return a.col < b.col;
    }
};


// Kernel to identify segment heads and sum segments in-place
__global__ void identify_unique_kernel(Triple* __restrict__ d_triples,
                                       int* __restrict__ d_head_flags,
                                       size_t n)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    if (tid == 0)
    {
        d_head_flags[0] = 1;  // First element is always a head
        return;
    }

    const Triple& curr = d_triples[tid];
    const Triple& prev = d_triples[tid - 1];

    // Mark as head if (row, col) differs from previous
    if (curr.row != prev.row || curr.col != prev.col)
    {
        d_head_flags[tid] = 1;
    }
    else
    {
        d_head_flags[tid] = 0;
        // Sum value into the head of this segment using atomics
        // We'll find the head position after prefix sum
    }
}


// Kernel to sum values within segments and compact
__global__ void sum_and_compact_kernel(const Triple* __restrict__ d_sorted,
                                       Triple* __restrict__ d_output,
                                       const int* __restrict__ d_head_flags,
                                       const int* __restrict__ d_segment_ids,
                                       size_t n)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    // Segment IDs from inclusive scan are 1-based, convert to 0-based
    int seg_id = d_segment_ids[tid] - 1;

    if (d_head_flags[tid])
    {
        // This is a segment head - write to output
        d_output[seg_id].row = d_sorted[tid].row;
        d_output[seg_id].col = d_sorted[tid].col;
        d_output[seg_id].val = d_sorted[tid].val;
    }
    else
    {
        // This is part of a segment - add value to the head
        atomicAdd(&(d_output[seg_id].val), d_sorted[tid].val);
    }
}


COO spgemm_merge(SpgemmHandle& handle, DistCSR& A, DistCSR& B)
{
    // Handle empty case
    if (handle.flops == 0)
    {
        return COO(nullptr, 0, A.loc_nrows, B.loc_ncols);
    }

    // Step 1: Sort triples by (row, col) using thrust (in-place)
    thrust::device_ptr<Triple> d_triples_ptr(handle.d_prods);
    thrust::sort(thrust::device, d_triples_ptr, d_triples_ptr + handle.flops, TripleComparator());

    // Step 2: Identify segment heads (unique (row,col) pairs)
    int* d_head_flags;
    CUDA_CHECK(cudaMalloc(&d_head_flags, sizeof(int) * handle.flops));

    size_t nthreads = 256;
    size_t nblocks = (handle.flops + nthreads - 1) / nthreads;
    identify_unique_kernel<<<nblocks, nthreads>>>(handle.d_prods, d_head_flags, handle.flops);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Step 3: Compute segment IDs via inclusive scan
    int* d_segment_ids;
    CUDA_CHECK(cudaMalloc(&d_segment_ids, sizeof(int) * handle.flops));
    cub_inclusive_sum(d_head_flags, d_segment_ids, handle.flops);

    // Get final NNZ (last segment ID, need to adjust for 0-based indexing)
    int nnz;
    CUDA_CHECK(cudaMemcpy(&nnz, d_segment_ids + handle.flops - 1, sizeof(int), cudaMemcpyDeviceToHost));

    // Step 4: Allocate temporary output (reuse d_prods after)
    Triple* d_output_temp;
    CUDA_CHECK(cudaMalloc(&d_output_temp, sizeof(Triple) * nnz));
    CUDA_CHECK(cudaMemset(d_output_temp, 0, sizeof(Triple) * nnz));

    // Step 5: Adjust segment IDs to be 0-based and sum values within each segment
    sum_and_compact_kernel<<<nblocks, nthreads>>>(handle.d_prods, d_output_temp, d_head_flags, d_segment_ids, handle.flops);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Step 6: Copy compacted result back to d_prods
    CUDA_CHECK(cudaMemcpy(handle.d_prods, d_output_temp, sizeof(Triple) * nnz, cudaMemcpyDeviceToDevice));

    // Clean up temporary arrays
    CUDA_FREE_SAFE(d_head_flags);
    CUDA_FREE_SAFE(d_segment_ids);
    CUDA_FREE_SAFE(d_output_temp);

    // Transfer ownership of d_prods to COO
    Triple* result_triples = handle.d_prods;

    return COO(result_triples, nnz, A.loc_nrows, B.loc_ncols);
}


DistCSR spgemm_main(SpgemmOptions& opts, DistCSR& A, DistCSR& B)
{

    CPU_TIMER_DEF(symbolic);
    CPU_TIMER_DEF(task_queue);
    CPU_TIMER_DEF(numeric);
    CPU_TIMER_DEF(merge);

    // symbolic
    CPU_TIMER_START(symbolic);
    SpgemmHandle handle = spgemm_symbolic(opts, A, B);
    CPU_TIMER_STOP(symbolic);
    

    // Task queue
    CPU_TIMER_START(task_queue);
    TaskQueue<RowTask> tasks = spgemm_task_queue(A, B);
    CPU_TIMER_STOP(task_queue);


    // persistent numeric kernel
    CPU_TIMER_START(numeric);
    spgemm_numeric(handle, tasks, opts, A, B);
    CPU_TIMER_STOP(numeric);

    //COO C_prods(handle.d_prods, handle.flops, A.loc_nrows, B.loc_ncols);
    //C_prods.dump("prods");

    // merge
    CPU_TIMER_START(merge);
    COO C_coo = spgemm_merge(handle, A, B);
    CPU_TIMER_STOP(merge);
    //C_coo.dump("output");

    int nnz_global;
    MPI_Allreduce(&(C_coo.nnz), &nnz_global, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);


    if (rank==0)
    {
        printf("NNZ C: %d\n", nnz_global);
        fflush(stdout);
    }

    char tmpstr[100];
    sprintf(tmpstr, "[process %d]", rank);

    TIMER_PRINT_WPREFIX_STR(symbolic,tmpstr);
    TIMER_PRINT_WPREFIX_STR(task_queue,tmpstr);
    TIMER_PRINT_WPREFIX_STR(numeric,tmpstr);
    TIMER_PRINT_WPREFIX_STR(merge,tmpstr);

    // convert to CSR, return
    return DistCSR();
}



void test()
{
    std::cout<<"Hello, nvshmem"<<std::endl;
}

} //perspire



