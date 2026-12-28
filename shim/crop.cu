// Crop + resize + normalise on the GPU, with the same arithmetic as image.rs and libjpeg.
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

__global__ static void crop(Planes in, CropJob j, void* out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= j.w * j.h) return;
    const float sx = j.x0 + (n % j.w) * j.step, sy = j.y0 + (n / j.w) * j.step;
    const int ix = static_cast<int>(floorf(sx)), iy = static_cast<int>(floorf(sy));
    float bgr[3] = {j.pad, j.pad, j.pad};
    const bool inside = ix >= 0 && iy >= 0 && ix + 1 < in.w && iy + 1 < in.h;
    if (inside) {
        const float fx = sx - ix, fy = sy - iy;
        const float3 a = pixel(in, ix, iy), b = pixel(in, ix + 1, iy);
        const float3 c = pixel(in, ix, iy + 1), d = pixel(in, ix + 1, iy + 1);
        const auto mix = [&](float a, float b, float c, float d) {
            const float t = a + (b - a) * fx, u = c + (d - c) * fx;
            return t + (u - t) * fy;
        };
        bgr[0] = mix(a.x, b.x, c.x, d.x);
        bgr[1] = mix(a.y, b.y, c.y, d.y);
        bgr[2] = mix(a.z, b.z, c.z, d.z);
    }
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
