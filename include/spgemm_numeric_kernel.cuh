#pragma once

#include "common.h"
#include "spgemm.cuh"


namespace perspire
{



enum WARP_TYPE
{
    FETCH,
    COMPUTE
};


template <typename T>
__device__ inline int claim_task(TaskQueue<T>* tasks)
{
    int head = atomicAdd(tasks->d_head_offset, 1);
    return head;
}

__global__ void spgemm_numeric_kernel(SpgemmHandle * handle, TaskQueue<RowTask> * tasks, SpgemmOptions * opts, DistCSR * A, DistCSR * B);

}// perspire
