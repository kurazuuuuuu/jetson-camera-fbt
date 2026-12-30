// Shared by nvjpg.cpp and crop.cu.
#pragma once
#include <cuda_runtime.h>

struct Planes {
    const unsigned char* p[3];  // Y, Cb, Cr
    int pitch[3];
    int w, h;
    int across, down;  // pixels per chroma sample
};

// The same as Crop and Norm in image.rs.
struct CropJob {
    float x0, y0, step;
    int w, h;
    int order[3];
    float mean[3], std[3], pad;
    int half;
    int turn;  // degrees clockwise that make the picture upright; x0 and y0 are in the upright one
};

void fbt_crop_launch(const Planes& in, const CropJob& job, void* out, cudaStream_t stream);
