// C ABI over the Jetson's JPEG circuit (NVJPG). The picture stays in the circuit's own memory, which
// the CPU can only read very slowly, so the GPU cuts out the wanted part. See crop.cu.
//
// NVIDIA's decoder is a changed libjpeg with the same function names as the real one, which this
// program also uses. It is therefore loaded by hand, out of sight of everything else.
#include <dlfcn.h>
#include <sys/stat.h>

#include <cstddef>
#include <cstdio>
#include <cstring>

#include <libjpeg-8b/jpeglib.h>
#include <nvbufsurface.h>

#include <cuda_runtime.h>
#include <cuda_egl_interop.h>

#include <algorithm>
#include <csetjmp>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "crop.h"

namespace {
thread_local std::string g_err;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Lib {
    decltype(&jpeg_std_error) std_error;
    decltype(&jpeg_CreateDecompress) create;
    decltype(&jpeg_destroy_decompress) destroy;
    decltype(&jpeg_mem_src) mem_src;
    decltype(&jpeg_read_header) read_header;
    decltype(&jpeg_start_decompress) start;
    decltype(&jpeg_read_raw_data) read_raw;
    decltype(&jpeg_finish_decompress) finish;
    decltype(&jpeg_abort_decompress) abort;

    Lib() {
        // Stays loaded: the driver behind it has threads of its own.
        void* h = dlopen("libnvjpeg.so", RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
        if (!h) throw std::runtime_error(dlerror());
        auto get = [h](auto& f, const char* name) {
            f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(h, name));
            if (!f) throw std::runtime_error(std::string("libnvjpeg.so has no ") + name);
        };
        get(std_error, "jpeg_std_error");
        get(create, "jpeg_CreateDecompress");
        get(destroy, "jpeg_destroy_decompress");
        get(mem_src, "jpeg_mem_src");
        get(read_header, "jpeg_read_header");
        get(start, "jpeg_start_decompress");
        get(read_raw, "jpeg_read_raw_data");
        get(finish, "jpeg_finish_decompress");
        get(abort, "jpeg_abort_decompress");
    }
};
}  // namespace

struct FbtHw {
    Lib lib;
    jpeg_decompress_struct c{};
    jpeg_error_mgr err{};
    jmp_buf fail;
    bool created = false;
    NvBufSurface header{};

    // The circuit's memories as the GPU sees them. It uses a few in turn, all under the same file
    // descriptor, so they are told apart by what is behind it.
    struct View {
        ino_t id;
        NvBufSurface* surface;
        cudaGraphicsResource_t resource;
        Planes planes;
    };
    std::vector<View> views;
    Planes planes{};  // of the current picture

    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;

    void forget() {
        for (auto& v : views) {
            if (v.resource) cudaGraphicsUnregisterResource(v.resource);
            NvBufSurfaceUnMapEglImage(v.surface, 0);
        }
        views.clear();
    }

    // Sets the memory that `planes` points to.
    void look_at(int fd) {
        struct stat st;
        if (fstat(fd, &st)) throw std::runtime_error("no picture memory");
        auto v = std::find_if(views.begin(), views.end(), [&](const View& v) { return v.id == st.st_ino; });
        if (v == views.end()) {
            // More than it ever uses in turn: it must have moved on to others.
            if (views.size() >= 16) forget();
            add(fd, st.st_ino);
            v = views.end() - 1;
        }
        std::copy(v->planes.p, v->planes.p + 3, planes.p);
        std::copy(v->planes.pitch, v->planes.pitch + 3, planes.pitch);
    }

    void add(int fd, ino_t id) {
        NvBufSurface* surface = nullptr;
        if (NvBufSurfaceFromFd(fd, reinterpret_cast<void**>(&surface)) || !surface)
            throw std::runtime_error("NvBufSurfaceFromFd failed");
        if (NvBufSurfaceMapEglImage(surface, 0)) throw std::runtime_error("NvBufSurfaceMapEglImage failed");
        views.push_back({id, surface, nullptr, {}});
        try {
            View& v = views.back();
            void* image = surface->surfaceList[0].mappedAddr.eglImage;
            cu(cudaGraphicsEGLRegisterImage(&v.resource, image, cudaGraphicsRegisterFlagsReadOnly), "register picture");
            cudaEglFrame e{};
            cu(cudaGraphicsResourceGetMappedEglFrame(&e, v.resource, 0, 0), "map picture");
            if (e.frameType != cudaEglFrameTypePitch || e.planeCount != 3)
                throw std::runtime_error("unexpected memory layout of the picture");
            for (int i = 0; i < 3; ++i) {
                v.planes.p[i] = static_cast<const unsigned char*>(e.frame.pPitch[i].ptr);
                // The one that CUDA reports ignores the padding of the chroma rows.
                v.planes.pitch[i] = static_cast<int>(surface->surfaceList[0].planeParams.pitch[i]);
            }
        } catch (...) {
            forget();
            throw;
        }
    }

    ~FbtHw() {
        if (stream) cudaStreamSynchronize(stream);
        forget();
        if (done) cudaEventDestroy(done);
        if (stream) cudaStreamDestroy(stream);
        if (created) lib.destroy(&c);
    }
};

static void on_error(j_common_ptr c) { longjmp(static_cast<FbtHw*>(c->client_data)->fail, 1); }
static void on_message(j_common_ptr, int) {}

extern "C" {
const char* fbt_hw_error() { return g_err.c_str(); }

FbtHw* fbt_hw_new() {
    FbtHw* volatile h = nullptr;  // survives the longjmp
    try {
        h = new FbtHw;
        h->c.err = h->lib.std_error(&h->err);
        h->err.error_exit = on_error;
        h->err.emit_message = on_message;
        h->c.client_data = h;
        if (setjmp(h->fail)) {
            g_err = "the JPEG circuit is not available";
            delete h;
            return nullptr;
        }
        h->lib.create(&h->c, JPEG_LIB_VERSION, sizeof h->c);
        h->created = true;
        h->c.client_data = h;
        h->c.mjpeg_decode = TRUE;
        cu(cudaSetDevice(0), "cudaSetDevice");
        cu(cudaStreamCreate(&h->stream), "cudaStreamCreate");
        cu(cudaEventCreateWithFlags(&h->done, cudaEventBlockingSync | cudaEventDisableTiming), "cudaEventCreate");
        return h;
    } catch (const std::exception& x) {
        g_err = x.what();
        delete h;
        return nullptr;
    }
}

void fbt_hw_free(FbtHw* h) {
    cudaSetDevice(0);
    delete h;
}

// Replaces the previous picture. The data must be a whole w x h picture; the circuit does not notice
// if something is missing. Returns 0 if it worked.
int fbt_hw_decode(FbtHw* h, const unsigned char* data, size_t len, int w, int height) {
    auto& c = h->c;
    if (setjmp(h->fail)) {
        char text[JMSG_LENGTH_MAX];
        c.err->format_message(reinterpret_cast<j_common_ptr>(&c), text);
        g_err = text;
        h->lib.abort(&c);
        return -1;
    }
    c.out_color_space = JCS_YCbCr;
    h->lib.mem_src(&c, const_cast<unsigned char*>(data), len);
    h->lib.read_header(&c, TRUE);
    if (static_cast<int>(c.image_width) != w || static_cast<int>(c.image_height) != height || c.num_components != 3) {
        g_err = "not the expected kind of picture";
        h->lib.abort(&c);
        return -1;
    }
    c.out_color_space = JCS_YCbCr;
    c.IsVendorbuf = TRUE;
    c.pVendor_buf = reinterpret_cast<unsigned char*>(&h->header);
    auto& p = h->planes;
    p.w = w;
    p.h = height;
    p.across = c.comp_info[0].h_samp_factor / c.comp_info[1].h_samp_factor;
    p.down = c.comp_info[0].v_samp_factor / c.comp_info[1].v_samp_factor;
    h->lib.start(&c);
    h->lib.read_raw(&c, nullptr, c.comp_info[0].v_samp_factor * DCTSIZE);
    h->lib.finish(&c);
    try {
        cu(cudaSetDevice(0), "cudaSetDevice");
        h->look_at(c.fd);
        return 0;
    } catch (const std::exception& x) {
        g_err = x.what();
        return -1;
    }
}

// Cuts a part out of the current picture; waits until it is there. `out` is pinned host memory: w * h
// pixels of 16 halves if `half`, else three planes of floats.
int fbt_hw_crop(FbtHw* h, const CropJob* job, void* out) {
    try {
        cu(cudaSetDevice(0), "cudaSetDevice");
        cudaGetLastError();  // an old one would be taken for one of the launch
        fbt_crop_launch(h->planes, *job, out, h->stream);
        cu(cudaGetLastError(), "crop");
        cu(cudaEventRecord(h->done, h->stream), "cudaEventRecord");
        cu(cudaEventSynchronize(h->done), "crop");
        return 0;
    } catch (const std::exception& x) {
        cudaStreamSynchronize(h->stream);  // the caller writes to `out` next
        g_err = x.what();
        return -1;
    }
}
}
