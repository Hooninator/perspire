#pragma once


#include <cuda.h>
#include <cuda_runtime.h>
#include <cusparse_v2.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <mpi.h>



#include <vector>
#include <iostream>
#include <cstdlib>
#include <string>
#include <map>
#include <algorithm>
#include <numeric>


#include <ccutils/cuda/cuda_macros.h>
#include <ccutils/cuda/cuda_utils.hpp>
#include <ccutils/mpi/mpi_macros.h>

#include <mmio/mmio.h>
#include <dmmio/dmmio.h>
#include <dmmio/partitioning.h>



// GLOBALS

