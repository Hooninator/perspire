
#include "utils.cuh"
#include "spgemm_numeric_kernel.cuh"

//#define DEBUG
//#define DEBUG_MAIN
//#define SKIP_THINGS

namespace perspire
{

__device__ void nnz_mult(SpgemmHandle& handle, SpgemmOptions& opts, DistCSR& A, DistCSR& B, int nnz_idx, int rowidx)
{
    const uint64_t tid = tid_1d();
    const uint16_t wid = wid_1d();
    const uint8_t lid = lid_1d();
    size_t offset = handle.d_B_offset * opts.compute_wid(wid) + (handle.d_B_offset * opts.ncompute_warps * blockIdx.x);

    size_t start_idx = handle.d_nnzflops[nnz_idx];
    size_t end_idx = handle.d_nnzflops[nnz_idx + 1];
    size_t row_nnz = end_idx - start_idx;

    float A_val = A.ds_vals[nnz_idx];

    for (size_t i=lid; i<row_nnz; i += warpSize)
    {
        handle.d_prods[i + start_idx].row = rowidx;
        handle.d_prods[i + start_idx].col = handle.d_B_landing_colinds[i + offset];
        handle.d_prods[i + start_idx].val = A_val * handle.d_B_landing_vals[i + offset];
#ifdef DEBUG
        printf("%f x %f = %f\n", A_val, handle.d_B_landing_vals[i], A_val * handle.d_B_landing_vals[i]);
#endif
    }

    __syncwarp();
}


__device__ void compute_warp_main(SpgemmHandle& handle, SpgemmOptions& opts, DistCSR& A, DistCSR& B, int rowidx, int * global_done, int ntasks)
{
    const uint64_t tid = tid_1d();
    const uint16_t wid = wid_1d();
    const uint8_t lid = lid_1d();
    size_t doorbells_offset = 0;
    SmemDoorbells * doorbells = handle.doorbells;

    assert(wid < opts.ncompute_warps);

    cuda::std::atomic<int> * my_doorbell = doorbells->doorbells + wid + doorbells_offset;
    cuda::std::atomic<int> * my_nnzid = doorbells->nnzids + wid + doorbells_offset;


    __shared__ int nnz_idx[opts.ncompute_warps];
    __shared__ int warp_done[opts.ncompute_warps];
    __syncwarp();


    while (true)
    {
        // Wait until someone gives me a compute task
        if (lid==0)
        {
#ifdef DEBUG
            printf("Warp %d, waiting...\n", wid);
#endif

            my_doorbell->wait(-1, cuda::std::memory_order_relaxed);

            int loc_nnz_idx = my_nnzid->load(cuda::std::memory_order_acquire);
            nnz_idx[wid] = loc_nnz_idx;

            int local_done = atomic_read(global_done);
            warp_done[wid] = local_done;
        }
        __syncwarp();


        // Exit loop if signaled done
        if (warp_done[wid] >= ntasks)
        {
            break;
        }


#ifdef DEBUG
        if (lid==0)
        {
            printf("Warp %d, received nnz_idx %d\n", wid, nnz_idx);
        }
#endif

        assert(nnz_idx[wid] >= 0 && nnz_idx[wid] < A.loc_nnz);

        // Process compute task
#ifndef SKIP_THINGS
        nnz_mult(handle, opts, A, B, nnz_idx[wid], rowidx);
#endif


        if (lid==0)
        {
            // Signal ready for another one
            my_doorbell->store(-1, cuda::std::memory_order_release);
            my_nnzid->store(-1, cuda::std::memory_order_release);
            int local_done = atomic_inc(global_done);
            warp_done[wid] = local_done;

#ifdef DEBUG
            printf("Compute warp %d, warp_done: %d\n", wid, warp_done[wid]);
#endif
        }
        __syncwarp();


        // Are we done?
        if (warp_done[wid] >= ntasks)
        {
            break;
        }

    }


#ifdef DEBUG
    if (lid==0)
    {
        printf("Warp %d done with %d, %d\n", wid, warp_done[wid], ntasks);
    }
#endif
    
    __syncwarp();
}


__device__ void process_fetch_task(SpgemmHandle& handle, FetchTask& fetch_task, SpgemmOptions& opts, DistCSR& A, DistCSR& B)
{

    // Bookkeeping
    const uint64_t tid = tid_1d();
    const uint16_t wid = wid_1d();
    const uint8_t lid = lid_1d();
    const int fid = opts.fetch_wid(wid);
    int nnz_idx = fetch_task.nnz_idx;
    size_t doorbells_offset = 0;
    SmemDoorbells * doorbells = handle.doorbells;



    // First, get column index of nzval
    int j = A.ds_colinds[nnz_idx];
    int j_loc = j % B.loc_nrows;

#ifdef DEBUG
    if (lid==0)
    {
        printf("Fetch warp %d doing fetch task with nnz_idx %d\n", opts.fetch_wid(wid), nnz_idx);
    }
#endif

    // Remote PE rank
    int target_pe = j / B.loc_nrows;
    assert(target_pe < A.np);


    // Rowptrs info
    int start = nvshmem_int_g(B.ds_rowptrs + j_loc, target_pe);
    int end = nvshmem_int_g(B.ds_rowptrs + j_loc + 1, target_pe);
    int total_nnz = end - start;
    __syncwarp();

    
    // Select a compute warp to give this task to
    __shared__ int id[opts.nfetch_warps];
    if (lid == 0)
    {
        int local_id = 0;
        int negone = -1;
        bool done = false;
        while (!done)
        {
            local_id = (local_id + 1) % opts.ncompute_warps;
            done = doorbells->nnzids[local_id + doorbells_offset].compare_exchange_strong(negone, nnz_idx);
            negone = -1;
        }
#ifdef DEBUG
        printf("Chose warp %d\n", local_id);
#endif
        id[fid] = local_id;
    }
    __syncwarp();

    size_t landing_offset = handle.d_B_offset * id[fid] + (handle.d_B_offset * opts.ncompute_warps * blockIdx.x);
    size_t remote_offset = handle.d_B_offset * fid + (handle.d_B_offset * opts.nfetch_warps * blockIdx.x);


    // One-sided get into remote buffers
#ifndef SKIP_THINGS
    nvshmemx_int_get_warp(handle.d_B_remote_colinds + remote_offset, B.ds_colinds + start, total_nnz, target_pe);
    nvshmemx_float_get_warp(handle.d_B_remote_vals + remote_offset, B.ds_vals + start, total_nnz, target_pe);
    __syncwarp();


    // Copy into landing zone
    for (size_t i=lid; i<total_nnz; i += warpSize)
    {
        handle.d_B_landing_colinds[i + landing_offset] = handle.d_B_remote_colinds[i + remote_offset];
        handle.d_B_landing_vals[i + landing_offset] = handle.d_B_remote_vals[i + remote_offset];
    }
    
#endif
    __syncwarp();


    // Signal doorbell
    if (lid==0)
    {
        doorbells->doorbells[id[fid] + doorbells_offset].store(1);
        doorbells->doorbells[id[fid] + doorbells_offset].notify_all();
    }

    __syncwarp();
}


__device__ void fetch_warp_main(SpgemmHandle& handle, TaskQueue<FetchTask> * fetch_tasks, SpgemmOptions& opts, DistCSR& A, DistCSR& B)
{

    const uint64_t tid = tid_1d();
    const uint16_t wid = wid_1d();
    const uint8_t lid = lid_1d();
    int ntasks = fetch_tasks->ntasks;
    const int fwid = opts.fetch_wid(wid);

    __shared__ FetchTask fetch_task[opts.nfetch_warps];
    __shared__ int queue_head[opts.nfetch_warps];

    if (lid==0)
    {
        int old_queue_head = claim_task(fetch_tasks);
        queue_head[fwid] = old_queue_head;
#ifdef DEBUG
        printf("Fetch warp %d, queue_head %d\n", opts.fetch_wid(wid), queue_head[fwid]);
#endif
    }
    __syncwarp();

    while (queue_head[fwid] < ntasks)
    {

        fetch_task[fwid] = fetch_tasks->d_tasks[queue_head[fwid]];
        __syncwarp();


        process_fetch_task(handle, fetch_task[fwid], opts, A, B);
        __syncwarp();


        // Thread 0 claims a task
        if (lid==0)
        {
            int old_queue_head = claim_task(fetch_tasks);
            queue_head[fwid] = old_queue_head;
#ifdef DEBUG
            printf("Fetch warp %d, queue_head %d\n", opts.fetch_wid(wid), queue_head[fwid]);
#endif
        }

        __syncwarp();

    }

}


__device__ void process_row_task(RowTask& row_task, SpgemmHandle& handle, TaskQueue<RowTask>& tasks, SpgemmOptions& opts, DistCSR& A, DistCSR& B)
{
    // Bookkeeping
    const uint64_t tid = tid_1d();
    const uint16_t wid = wid_1d();
    const uint8_t lid = lid_1d();
    int rowidx = row_task.rowidx;
    int row_nnz = row_task.row_nnz;
    int ntasks = row_task.fetch_tasks->ntasks;
    TaskQueue<FetchTask> * my_fetch_tasks;
    size_t doorbells_offset = 0;
    SmemDoorbells * doorbells = handle.doorbells;
    
    if (ntasks == 0)
    {
        return;
    }

    // First, divide warps into fetch and compute warps
    WARP_TYPE warp_type;
    if (wid < opts.ncompute_warps)
    {
        warp_type = WARP_TYPE::COMPUTE;

        if (lid==0)
        {
            doorbells->nnzids[wid + doorbells_offset].store(-1);
            doorbells->doorbells[wid + doorbells_offset].store(-1);
        }

    }
    else
    {
        warp_type = WARP_TYPE::FETCH;
    }


    __shared__ int tasks_complete;
    tasks_complete = 0;
    __syncthreads();

    switch(warp_type)
    {

        case WARP_TYPE::FETCH:
        {
            my_fetch_tasks = row_task.fetch_tasks;
            fetch_warp_main(handle, my_fetch_tasks, opts, A, B);
            break;
        }
        case WARP_TYPE::COMPUTE:
        {
            compute_warp_main(handle, opts, A, B, rowidx, &tasks_complete, ntasks);
            break;
        }

    }


#ifdef DEBUG
    if (warp_type == WARP_TYPE::FETCH)
    {
        if (lid==0)
        {
            printf("Fetch warp %d is done\n", opts.fetch_wid(wid));
        }
    }
#endif


    if (opts.fetch_wid(wid) == 0)
    {

        // Wait until all tasks are completed
        // TODO: Replace this with a proper cuda::std::atomic
        while (atomic_read(&tasks_complete) < ntasks)
        {

        }

#ifdef DEBUG
        if (lid==0)
        {
            printf("Fetch warp 0 waking sleepers\n");
        }
#endif

        // Wake any sleeping compute warps
        if (lid == 0)
        {
            for (int i=0; i<opts.ncompute_warps; i++)
            {
                doorbells->doorbells[i + doorbells_offset].store(1);
                doorbells->doorbells[i + doorbells_offset].notify_all();
            }
        }
    }

    __syncthreads();

}




__global__ void spgemm_numeric_kernel(SpgemmHandle * handle, TaskQueue<RowTask> * tasks, SpgemmOptions * opts, DistCSR * A, DistCSR * B)
{
    // Bookkeeping
    const uint64_t tid = tid_1d();
    const uint16_t wid = wid_1d();
    const uint8_t lid = lid_1d();


    // Doorbells in shared memory
    __shared__ uint8_t smem[opts->smem_doorbell_size];
    SmemDoorbells doorbells(smem, opts);
    handle->doorbells = &doorbells;


    int new_queue_head;
    int total_tasks = tasks->ntasks;
    __shared__ RowTask my_row_task;
    __shared__ int queue_head;
    __syncthreads();

    // Claim first row task
    if (threadIdx.x==0)
    {
        int old_queue_head = claim_task(tasks);
        queue_head = old_queue_head;
    }
    __syncthreads();


    // Main loop -- blocks begin fetching row tasks
    while (queue_head < total_tasks)
    {

        my_row_task = tasks->d_tasks[queue_head];
        __syncthreads();


#ifdef DEBUG_MAIN
        if (threadIdx.x==0)
        {
            printf("Block %d claimed task %d with %d fetch tasks\n", blockIdx.x, queue_head, my_row_task.fetch_tasks->ntasks);
        }
#endif

        
        process_row_task(my_row_task, *handle, *tasks, *opts, *A, *B);
        __syncthreads();


#ifdef DEBUG_MAIN
        if (threadIdx.x==0)
        {
            printf("Block %d done task %d\n", blockIdx.x, queue_head);
        }
#endif


        // Thread 0 claims the next row task
        if (threadIdx.x==0)
        {
            int old_queue_head = claim_task(tasks);
            queue_head = old_queue_head;
        }
        __syncthreads();
    }


}

} //perspire

