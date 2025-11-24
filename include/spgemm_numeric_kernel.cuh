#pragma once

#include "common.h"
#include "spgemm.cuh"


namespace perspire
{

__global__ void spgemm_numeric_kernel(SpgemmHandle& handle, SpgemmOptions& opts, DistCSR& A, DistCSR& B);

}// perspire
