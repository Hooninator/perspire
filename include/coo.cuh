#pragma once
#include "common.h"

namespace perspire
{

struct Triple
{
    int row;
    int col;
    float val;
};

struct COO
{

    COO(Triple * d_triples, int nnz, int nrows, int ncols):
        d_triples(d_triples), nnz(nnz), nrows(nrows), ncols(ncols)
    {}


    ~COO()
    {
        CUDA_FREE_SAFE(d_triples);
    }

    int nnz;
    int nrows;
    int ncols;

    Triple * d_triples;

};

} //perspire
