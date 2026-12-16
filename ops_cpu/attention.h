#pragma once

struct Attention {
    const float *q, *k, *v, *bias, *previous;
    const int *indices;
    const unsigned short *previous_dense;
    unsigned short *save_dense;
    float *output, *prob;
    int *pruned;
    int groups, heads, height, width, dim, local, sparse, dilation, count, keep, threads;
    float eps;
};

void run_attention(const Attention& a);
