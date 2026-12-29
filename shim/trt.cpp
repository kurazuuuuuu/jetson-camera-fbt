// Minimal C ABI over the TensorRT 8.5 runtime. Static shapes, float32 or half I/O.
// Half bindings are those of NVDLA engines, in its layout: 16 channels interleaved per pixel. The
// NVDLA works on the host buffers directly, which gives the same results and saves two copies.
//
// Every engine has one or more slots, each with its own buffers, so that one inference can be
// prepared or read while another one runs. Inferences run in the order they were submitted.
#include <NvInferRuntime.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nvinfer1;

namespace {
struct Logger : ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::fprintf(stderr, "[trt] %s\n", msg);
    }
} g_logger;

// Slots are submitted and awaited on different threads, each of which reads its own errors.
thread_local std::string g_err;

struct Io {
    std::string name;
    std::vector<int32_t> dims;
    size_t bytes = 0;
    bool input = false, half = false;
    std::vector<void*> host, dev;  // one per slot
};

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T> struct Destroy { void operator()(T* p) const { if (p) p->destroy(); } };
template <class T> using Ptr = std::unique_ptr<T, Destroy<T>>;
}  // namespace

struct FbtEngine {
    Ptr<IRuntime> rt;
    Ptr<ICudaEngine> engine;
    Ptr<IExecutionContext> ctx;
    cudaStream_t stream = nullptr;
    std::vector<Io> io;
    std::vector<std::vector<void*>> bindings;  // per slot
    std::vector<cudaEvent_t> done;             // per slot
    std::mutex submitting;

    void load(const char* path, int slots) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open engine file");
        std::vector<char> blob((std::istreambuf_iterator<char>(f)), {});
        // Sleep instead of spinning while the GPU works. Only a hint: it fails if somebody
        // configured the device before, and the events below block in any case.
        cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        cu(cudaSetDevice(0), "cudaSetDevice");
        rt.reset(createInferRuntime(g_logger));
        if (!rt) throw std::runtime_error("createInferRuntime failed");
        // Must come before deserialising. Changes nothing for engines built for the GPU.
        rt->setDLACore(0);
        engine.reset(rt->deserializeCudaEngine(blob.data(), blob.size()));
        if (!engine) throw std::runtime_error("deserializeCudaEngine failed");
        ctx.reset(engine->createExecutionContext());
        if (!ctx) throw std::runtime_error("createExecutionContext failed");
        cu(cudaStreamCreate(&stream), "cudaStreamCreate");
        bindings.resize(slots);
        for (int s = 0; s < slots; ++s) {
            done.push_back(nullptr);
            cu(cudaEventCreateWithFlags(&done.back(), cudaEventBlockingSync | cudaEventDisableTiming), "cudaEventCreate");
        }
        for (int i = 0; i < engine->getNbBindings(); ++i) {
            io.emplace_back();
            Io& b = io.back();
            b.name = engine->getBindingName(i);
            b.input = engine->bindingIsInput(i);
            const DataType type = engine->getBindingDataType(i);
            b.half = type == DataType::kHALF;
            if (type != DataType::kFLOAT && !b.half)
                throw std::runtime_error("binding is neither float32 nor half: " + b.name);
            Dims d = engine->getBindingDimensions(i);
            if (b.half && d.nbDims != 4) throw std::runtime_error("half binding is not NCHW: " + b.name);
            b.bytes = b.half ? 2 : sizeof(float);
            for (int k = 0; k < d.nbDims; ++k) {
                if (d.d[k] <= 0) throw std::runtime_error("dynamic shape: " + b.name);
                b.dims.push_back(d.d[k]);
                b.bytes *= b.half && k == 1 ? (d.d[k] + 15) / 16 * 16 : d.d[k];
            }
            for (int s = 0; s < slots; ++s) {
                b.host.push_back(nullptr);
                cu(cudaMallocHost(&b.host.back(), b.bytes), "cudaMallocHost");
                std::memset(b.host.back(), 0, b.bytes);
                b.dev.push_back(nullptr);
                if (b.half) {
                    bindings[s].push_back(b.host.back());
                    continue;
                }
                cu(cudaMalloc(&b.dev.back(), b.bytes), "cudaMalloc");
                bindings[s].push_back(b.dev.back());
            }
        }
        // The first inference on the GPU takes long. Not on the NVDLA: a signal may still end the
        // process at once, and in the middle of an inference that hangs the NVDLA. build.sh gives
        // engines for it, and only those, half-float inputs and outputs.
        bool nvdla = false;
        for (auto& b : io) nvdla |= b.half;
        if (!nvdla) {
            submit(0);
            wait(0);
        }
    }

    // Returns as soon as the work is queued behind the inferences already submitted.
    void submit(int s) {
        std::lock_guard<std::mutex> l(submitting);
        cu(cudaSetDevice(0), "cudaSetDevice");
        for (auto& b : io)
            if (b.input && !b.half) cu(cudaMemcpyAsync(b.dev[s], b.host[s], b.bytes, cudaMemcpyHostToDevice, stream), "h2d");
        if (!ctx->enqueueV2(bindings[s].data(), stream, nullptr)) throw std::runtime_error("enqueueV2 failed");
        for (auto& b : io)
            if (!b.input && !b.half) cu(cudaMemcpyAsync(b.host[s], b.dev[s], b.bytes, cudaMemcpyDeviceToHost, stream), "d2h");
        cu(cudaEventRecord(done[s], stream), "cudaEventRecord");
    }

    void wait(int s) {
        cu(cudaSetDevice(0), "cudaSetDevice");
        cu(cudaEventSynchronize(done[s]), "sync");
    }

    ~FbtEngine() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto& b : io) {
            for (void* p : b.host) if (p) cudaFreeHost(p);
            for (void* p : b.dev) if (p) cudaFree(p);
        }
        for (cudaEvent_t e : done) if (e) cudaEventDestroy(e);
        if (stream) cudaStreamDestroy(stream);
    }
};

extern "C" {
// Returns null on allocation failure only; check fbt_error() after loading. Errors are those of
// the calling thread's last call.
FbtEngine* fbt_load(const char* path, int slots) {
    auto* e = new (std::nothrow) FbtEngine;
    if (!e) return nullptr;
    g_err.clear();
    try { e->load(path, slots); } catch (const std::exception& x) { g_err = x.what(); }
    return e;
}
void fbt_free(FbtEngine* e) { delete e; }
const char* fbt_error() { return g_err.empty() ? nullptr : g_err.c_str(); }
int fbt_io_count(const FbtEngine* e) { return static_cast<int>(e->io.size()); }
const char* fbt_io_name(const FbtEngine* e, int i) { return e->io[i].name.c_str(); }
int fbt_io_is_input(const FbtEngine* e, int i) { return e->io[i].input; }
int fbt_io_ndims(const FbtEngine* e, int i) { return static_cast<int>(e->io[i].dims.size()); }
const int32_t* fbt_io_dims(const FbtEngine* e, int i) { return e->io[i].dims.data(); }
int fbt_io_is_half(const FbtEngine* e, int i) { return e->io[i].half; }
size_t fbt_io_bytes(const FbtEngine* e, int i) { return e->io[i].bytes; }
void* fbt_io_host(const FbtEngine* e, int i, int slot) { return e->io[i].host[slot]; }
int fbt_submit(FbtEngine* e, int slot) {
    try { e->submit(slot); return 0; } catch (const std::exception& x) { g_err = x.what(); return -1; }
}
int fbt_wait(FbtEngine* e, int slot) {
    try { e->wait(slot); return 0; } catch (const std::exception& x) { g_err = x.what(); return -1; }
}
}
