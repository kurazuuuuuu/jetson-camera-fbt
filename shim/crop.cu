// Crop + resize + normalise on the GPU, with the same result as image.rs and libjpeg.
#include <cuda_fp16.h>

#include "crop.h"

// One pixel as whole numbers in B, G, R order.
__device__ static float3 pixel(const Planes& in, int x, int y) {
    const float l = in.p[0][y * in.pitch[0] + x];
    const int cx = x / in.across, cy = y / in.down;
    const float u = in.p[1][cy * in.pitch[1] + cx] - 128.f, v = in.p[2][cy * in.pitch[2] + cx] - 128.f;
    const auto whole = [](float f) { return floorf(fminf(fmaxf(f, 0.f), 255.f) + .5f); };
    return make_float3(whole(l + 1.772f * u), whole(l - .344136f * u - .714136f * v), whole(l + 1.402f * v));
}

// Adds one bilinear point to `sum`, or `pad` if it is outside.
__device__ static void add(const Planes& in, float pad, float sx, float sy, float3& sum) {
    const int ix = static_cast<int>(floorf(sx)), iy = static_cast<int>(floorf(sy));
    if (ix < 0 || iy < 0 || ix + 1 >= in.w || iy + 1 >= in.h) {
        sum.x += pad, sum.y += pad, sum.z += pad;
        return;
    }
    const float fx = sx - ix, fy = sy - iy;
    const float3 a = pixel(in, ix, iy), b = pixel(in, ix + 1, iy);
    const float3 c = pixel(in, ix, iy + 1), d = pixel(in, ix + 1, iy + 1);
    const auto mix = [&](float a, float b, float c, float d) {
        const float t = a + (b - a) * fx, u = c + (d - c) * fx;
        return t + (u - t) * fy;
    };
    sum.x += mix(a.x, b.x, c.x, d.x);
    sum.y += mix(a.y, b.y, c.y, d.y);
    sum.z += mix(a.z, b.z, c.z, d.z);
}

// The mean of 3x3 points for each pixel; image.rs tells why.
__global__ static void crop(Planes in, CropJob j, void* out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= j.w * j.h) return;
    float3 sum = make_float3(0.f, 0.f, 0.f);
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            const float u = j.x0 + (n % j.w + x / 3.f) * j.step, v = j.y0 + (n / j.w + y / 3.f) * j.step;
            if (j.turn == 90)
                add(in, j.pad, v, in.h - 1 - u, sum);
            else if (j.turn == 270)
                add(in, j.pad, in.w - 1 - v, u, sum);
            else
                add(in, j.pad, u, v, sum);
        }
    const float bgr[3] = {sum.x / 9.f, sum.y / 9.f, sum.z / 9.f};
    for (int k = 0; k < 3; ++k) {
        const float v = (bgr[j.order[k]] - j.mean[k]) * (1.f / j.std[k]);
        if (j.half)
            static_cast<__half*>(out)[n * 16 + k] = __float2half_rn(v);
        else
            static_cast<float*>(out)[k * j.w * j.h + n] = v;
    }
}

void fbt_crop_launch(const Planes& in, const CropJob& job, void* out, cudaStream_t stream) {
    const int block = 256;
    crop<<<(job.w * job.h + block - 1) / block, block, 0, stream>>>(in, job, out);
}
