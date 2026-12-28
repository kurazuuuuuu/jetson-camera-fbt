// Loads the native driver build in a fake vrserver, replays an HMD track, records tracker poses.
#include "../openvr/openvr_driver.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>
using namespace vr;
static std::vector<std::vector<float>> track;
static std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
static std::map<uint32_t, ITrackedDeviceServerDriver *> devs;
static std::map<uint32_t, int> updates;
static double errSum; static int errN; static double lagSec = 0;
static double phase = 0;

// Known camera-to-raw transform (Unity axes): yaw 130 deg + offset.
static void truth(const float *p, float *o) {
    const double y = 130 * M_PI / 180, c = cos(y), s = sin(y);
    o[0] = c * p[0] + s * p[2] + 0.5; o[1] = p[1] + 0.2; o[2] = -(c * p[2] - s * p[0] - 1.0);
}
static const float *row(double t) { long i = (long)(t * 30); if (i < 0) i = 0; return track[i % track.size()].data(); }

struct LogImpl : IVRDriverLog { void Log(const char *m) override { printf("%s\n", m); } } g_log;
struct Settings : IVRSettings {
    const char *GetSettingsErrorNameFromEnum(EVRSettingsError) override { return ""; }
    void SetBool(const char *, const char *, bool, EVRSettingsError *) override {}
    void SetInt32(const char *, const char *, int32_t, EVRSettingsError *) override {}
    void SetFloat(const char *, const char *, float, EVRSettingsError *) override {}
    void SetString(const char *s, const char *k, const char *v, EVRSettingsError *) override { printf("set %s %s=%s\n", s, k, v); }
    bool GetBool(const char *, const char *, EVRSettingsError *) override { return false; }
    int32_t GetInt32(const char *, const char *, EVRSettingsError *e) override { *e = VRSettingsError_None; return 39600; }
    float GetFloat(const char *, const char *, EVRSettingsError *) override { return 0; }
    void GetString(const char *, const char *, char *v, uint32_t n, EVRSettingsError *e) override { *e = VRSettingsError_None; const char *h = getenv("FBT_HOST"); snprintf(v, n, "%s", h ? h : "127.0.0.1"); }
    void RemoveSection(const char *, EVRSettingsError *) override {}
    void RemoveKeyInSection(const char *, const char *, EVRSettingsError *) override {}
} g_settings;
struct Props : IVRProperties {
    ETrackedPropertyError ReadPropertyBatch(PropertyContainerHandle_t c, PropertyRead_t *r, uint32_t n) override {
        // Device 3 is the right controller, 5 the left one; everything else is a tracker.
        for (uint32_t i = 0; i < n; ++i) {
            const bool cls = r[i].prop == Prop_DeviceClass_Int32;
            const int32_t v = cls ? (c == 3 || c == 5 ? TrackedDeviceClass_Controller : TrackedDeviceClass_GenericTracker)
                                  : (c == 3 ? TrackedControllerRole_RightHand : TrackedControllerRole_LeftHand);
            std::memcpy(r[i].pvBuffer, &v, sizeof v);
            r[i].unTag = k_unInt32PropertyTag; r[i].unRequiredBufferSize = sizeof v; r[i].eError = TrackedProp_Success;
        }
        return TrackedProp_Success;
    }
    ETrackedPropertyError WritePropertyBatch(PropertyContainerHandle_t, PropertyWrite_t *, uint32_t) override { return TrackedProp_Success; }
    const char *GetPropErrorNameFromEnum(ETrackedPropertyError) override { return ""; }
    PropertyContainerHandle_t TrackedDeviceToPropertyContainer(TrackedDeviceIndex_t i) override { return i; }
} g_props;
struct Host : IVRServerDriverHost {
    bool TrackedDeviceAdded(const char *s, ETrackedDeviceClass c, ITrackedDeviceServerDriver *d) override {
        uint32_t id = devs.size() + 1; devs[id] = d; printf("%.1fs added %s class %d\n", now(), s, c); d->Activate(id); return true;
    }
    void TrackedDevicePoseUpdated(uint32_t id, const DriverPose_t &p, uint32_t n) override {
        if (n != sizeof(p)) printf("BAD SIZE\n");
        if (!p.poseIsValid) return;
        updates[id]++;
        const auto &q = p.qRotation; double l = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
        if (std::fabs(l - 1) > 1e-3) printf("BAD QUAT\n");
        if (id == 1) {  // hip: columns 4..6
            float o[3]; truth(row(now() + phase) + 3, o);
            errSum += std::sqrt(std::pow(o[0] - p.vecPosition[0], 2) + std::pow(o[1] - p.vecPosition[1], 2) + std::pow(o[2] - p.vecPosition[2], 2)); errN++;
        }
    }
    void VsyncEvent(double) override {}
    void VendorSpecificEvent(uint32_t, EVREventType, const VREvent_Data_t &, double) override {}
    bool IsExiting() override { return false; }
    bool PollNextEvent(VREvent_t *, uint32_t) override { return false; }
    void GetRawTrackedDevicePoses(float, TrackedDevicePose_t *a, uint32_t) override {
        float o[3]; truth(row(now() + phase), o);
        if (std::isnan(o[0])) return;
        for (int i = 0; i < 3; ++i) { a[0].mDeviceToAbsoluteTracking.m[i][i] = 1; a[0].mDeviceToAbsoluteTracking.m[i][3] = o[i]; }
        a[0].bPoseIsValid = true; a[0].eTrackingResult = TrackingResult_Running_OK;
        for (int d : {3, 4, 5}) {  // controllers and a tracker beside the head, turned by 90 deg about y
            a[d] = a[0]; auto &m = a[d].mDeviceToAbsoluteTracking.m;
            m[0][0] = m[2][2] = 0; m[0][2] = 1; m[2][0] = -1; m[0][3] += d;
        }
    }
    void RequestRestart(const char *, const char *, const char *, const char *) override {}
    uint32_t GetFrameTimings(Compositor_FrameTiming *, uint32_t) override { return 0; }
    void SetDisplayEyeToHead(uint32_t, const HmdMatrix34_t &, const HmdMatrix34_t &) override {}
    void SetDisplayProjectionRaw(uint32_t, const HmdRect2_t &, const HmdRect2_t &) override {}
    void SetRecommendedRenderTargetSize(uint32_t, uint32_t, uint32_t) override {}
} g_host;
struct Ctx : IVRDriverContext {
    void *GetGenericInterface(const char *n, EVRInitError *e) override {
        if (e) *e = VRInitError_None; std::string s(n);
        if (s == IVRServerDriverHost_Version) return &g_host;
        if (s == IVRSettings_Version) return &g_settings;
        if (s == IVRProperties_Version) return &g_props;
        if (s == IVRDriverLog_Version) return &g_log;
        printf("unprovided interface %s\n", n); if (s == IVRDriverManager_Version || s == IVRResources_Version) return &g_log;  // never called by the driver
        return nullptr;
    }
    DriverHandle_t GetDriverHandle() override { return 1; }
} g_ctx;

int main(int, char **v) {  // driver.so track.txt seconds phase
    std::ifstream f(v[2]); std::vector<float> r(6); std::string w; int k = 0;
    while (f >> w) { r[k++] = std::stof(w); if (k == 6) { track.push_back(r); k = 0; } }
    phase = atof(v[4]);
    void *h = dlopen(v[1], RTLD_NOW); if (!h) { puts(dlerror()); return 1; }
    int rc = 0; auto fac = (void *(*)(const char *, int *))dlsym(h, "HmdDriverFactory");
    auto *p = (IServerTrackedDeviceProvider *)fac(IServerTrackedDeviceProvider_Version, &rc);
    if (!p || p->Init(&g_ctx) != VRInitError_None) { puts("init failed"); return 1; }
    while (now() < atof(v[3])) { p->RunFrame(); std::this_thread::sleep_for(std::chrono::milliseconds(3)); }
    for (auto &u : updates) printf("device %u: %d poses\n", u.first, u.second);
    if (errN) printf("hip error mean %.3f m\n", errSum / errN);
    p->Cleanup();
}
