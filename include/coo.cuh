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


    void dump(const char * name)
    {
        Triple * h_triples = d2h_copy(d_triples, nnz);
        int rank = nvshmem_my_pe();
        char fname[256];
        snprintf(fname, 256, "%s_%d.out", name, rank);
        printf("Dumping to %s\n", fname);
        fflush(stdout);
        FILE * f = fopen(fname, "w");
        for (int i=0; i<nnz; i++)
        {
            fprintf(f, "(%d, %d) --> %f\n", h_triples[i].row, h_triples[i].col, h_triples[i].val);
        }
        fclose(f);
        free(h_triples);
    }


    ~COO()
    {
    }

    int nnz;
    int nrows;
    int ncols;

    Triple * d_triples;

};

} //perspire
