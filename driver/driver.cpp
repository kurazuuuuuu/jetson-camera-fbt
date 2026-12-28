// SteamVR driver: exchanges poses with the Jetson over UDP.
// The PC always speaks first, so no address setup or inbound firewall rule is needed.
#include "openvr/openvr_driver.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#ifndef SIO_UDP_CONNRESET
#define SIO_UDP_CONNRESET _WSAIOW(IOC_VENDOR, 12)
#endif
#define EXPORT extern "C" __declspec(dllexport)
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#define EXPORT extern "C" __attribute__((visibility("default")))
using SOCKET = int;
constexpr SOCKET INVALID_SOCKET = -1;
static int closesocket(SOCKET s) { return close(s); }
#endif

using namespace vr;
using Clock = std::chrono::steady_clock;

// From driver/VERSION, by build.sh.
#ifndef FBT_VERSION
#error "build with driver/build.sh"
#endif

namespace {

/// "1.2.3" as 0x010203.
uint32_t VersionNumber() {
    unsigned a = 0, b = 0, c = 0;
    std::sscanf(FBT_VERSION, "%u.%u.%u", &a, &b, &c);
    return a << 16 | b << 8 | c;
}

// Wire format, little endian. Keep in sync with src/steamvr.rs.
constexpr uint32_t kMagicPoses = 0x50544246;     // "FBTP"
constexpr uint32_t kMagicTrackers = 0x54544246;  // "FBTT"
constexpr uint32_t kMaxTrackers = 8;
// Head and hands, 0 to 3 of them: only what is tracked right now.
struct PosePacket {
    uint32_t magic, version, count;
    struct {
        uint32_t what;  // 0 HMD, 1 left controller, 2 right controller
        float pos[3], rot[4];  // OpenVR raw space; quaternion x y z w
    } p[3];
};
struct TrackerPose {
    uint32_t id, valid;
    float pos[3], rot[4];  // OpenVR raw space; quaternion x y z w
};
struct TrackerPacket {
    uint32_t magic, count;
    TrackerPose t[kMaxTrackers];
};
static_assert(sizeof(PosePacket) == 12 + 3 * 32 && sizeof(TrackerPose) == 36, "wire layout");

struct Role {
    const char *serial, *role, *controller;
};
const Role kRoles[kMaxTrackers] = {
    {"FBT-1", "TrackerRole_Waist", "vive_tracker_waist"},
    {"FBT-2", "TrackerRole_Chest", "vive_tracker_chest"},
    {"FBT-3", "TrackerRole_LeftFoot", "vive_tracker_left_foot"},
    {"FBT-4", "TrackerRole_RightFoot", "vive_tracker_right_foot"},
    {"FBT-5", "TrackerRole_LeftKnee", "vive_tracker_left_knee"},
    {"FBT-6", "TrackerRole_RightKnee", "vive_tracker_right_knee"},
    {"FBT-7", "TrackerRole_LeftElbow", "vive_tracker_left_elbow"},
    {"FBT-8", "TrackerRole_RightElbow", "vive_tracker_right_elbow"},
};

void Log(const std::string &s) { VRDriverLog()->Log(("[fbt] " + s).c_str()); }

class Tracker final : public ITrackedDeviceServerDriver {
public:
    explicit Tracker(const Role &r) : role_(r) {
        pose_.qWorldFromDriverRotation.w = 1;
        pose_.qDriverFromHeadRotation.w = 1;
        pose_.qRotation.w = 1;
        pose_.deviceIsConnected = true;
        pose_.result = TrackingResult_Running_OutOfRange;
    }

    EVRInitError Activate(uint32_t id) override {
        id_ = id;
        auto *p = VRProperties();
        auto c = p->TrackedDeviceToPropertyContainer(id);
        p->SetStringProperty(c, Prop_TrackingSystemName_String, "fbt");
        p->SetStringProperty(c, Prop_ManufacturerName_String, "fbt");
        p->SetStringProperty(c, Prop_ModelNumber_String, "fbt camera tracker");
        p->SetStringProperty(c, Prop_SerialNumber_String, role_.serial);
        p->SetStringProperty(c, Prop_DriverVersion_String, FBT_VERSION);
        p->SetStringProperty(c, Prop_RenderModelName_String, "{htc}vr_tracker_vive_1_0");
        p->SetStringProperty(c, Prop_InputProfilePath_String, "{htc}/input/vive_tracker_profile.json");
        p->SetStringProperty(c, Prop_ControllerType_String, role_.controller);
        p->SetInt32Property(c, Prop_ControllerRoleHint_Int32, TrackedControllerRole_OptOut);
        p->SetBoolProperty(c, Prop_WillDriftInYaw_Bool, false);
        p->SetBoolProperty(c, Prop_NeverTracked_Bool, false);
        return VRInitError_None;
    }
    void Deactivate() override { id_ = k_unTrackedDeviceIndexInvalid; }
    void EnterStandby() override {}
    void *GetComponent(const char *) override { return nullptr; }
    void DebugRequest(const char *, char *buf, uint32_t n) override {
        if (n) buf[0] = 0;
    }
#if defined(__MINGW32__)
    DriverPose_t *GetPose(DriverPose_t *ret) override {
        *ret = pose_;
        return ret;
    }
#else
    DriverPose_t GetPose() override { return pose_; }
#endif

    void Update(const TrackerPose *t) {
        pose_.poseIsValid = t != nullptr;
        pose_.result = t ? TrackingResult_Running_OK : TrackingResult_Running_OutOfRange;
        if (t) {
            for (int i = 0; i < 3; ++i) pose_.vecPosition[i] = t->pos[i];
            pose_.qRotation = {t->rot[3], t->rot[0], t->rot[1], t->rot[2]};
            seen_ = Clock::now();
        }
        if (id_ != k_unTrackedDeviceIndexInvalid)
            VRServerDriverHost()->TrackedDevicePoseUpdated(id_, pose_, sizeof(pose_));
    }
    void ExpireIfStale() {
        if (pose_.poseIsValid && Clock::now() - seen_ > std::chrono::milliseconds(500)) Update(nullptr);
    }

private:
    const Role &role_;
    uint32_t id_ = k_unTrackedDeviceIndexInvalid;
    DriverPose_t pose_{};
    Clock::time_point seen_{};
};

class Provider final : public IServerTrackedDeviceProvider {
public:
    EVRInitError Init(IVRDriverContext *ctx) override {
        VR_INIT_SERVER_DRIVER_CONTEXT(ctx);
#ifdef _WIN32
        WSADATA w;
        if (WSAStartup(MAKEWORD(2, 2), &w) != 0) return VRInitError_Driver_Failed;
#endif
        // Several addresses may be listed (USB cable, LAN); whichever answers is used.
        char host[256] = "";
        EVRSettingsError err = VRSettingsError_None;
        VRSettings()->GetString("driver_fbt", "host", host, sizeof(host), &err);
        if (err != VRSettingsError_None || !host[0]) std::strcpy(host, "192.168.55.1");
        int32_t port = VRSettings()->GetInt32("driver_fbt", "port", &err);
        if (err != VRSettingsError_None || port <= 0 || port > 65535) port = 39600;

        for (const char *p = host; *p;) {
            const size_t skip = std::strspn(p, ", "), len = std::strcspn(p + skip, ", ");
            const std::string h(p + skip, len);
            p += skip + len;
            if (h.empty()) continue;
            Host a{};
            a.name = h;
            a.addr.sin_family = AF_INET;
            a.addr.sin_port = htons(static_cast<uint16_t>(port));
            if (inet_pton(AF_INET, h.c_str(), &a.addr.sin_addr) == 1)
                hosts_.push_back(a);
            else
                Log("ignoring invalid host: " + h);
        }
        if (hosts_.empty()) return VRInitError_Driver_Failed;
        sock_ = socket(AF_INET, SOCK_DGRAM, 0);
        if (sock_ == INVALID_SOCKET) return VRInitError_Driver_Failed;
#ifdef _WIN32
        u_long nb = 1;
        ioctlsocket(sock_, FIONBIO, &nb);
        // Otherwise an unreachable address makes recvfrom fail for the reachable one too.
        BOOL off = FALSE;
        DWORD n = 0;
        WSAIoctl(sock_, SIO_UDP_CONNRESET, &off, sizeof(off), nullptr, 0, &n, nullptr, nullptr);
#else
        fcntl(sock_, F_SETFL, O_NONBLOCK);
#endif
        Log("version " FBT_VERSION);
        Log(std::string("waiting for tracker at ") + host + ":" + std::to_string(port));
        return VRInitError_None;
    }

    void Cleanup() override {
        if (sock_ != INVALID_SOCKET) closesocket(sock_);
        sock_ = INVALID_SOCKET;
        hosts_.clear();
        active_ = -1;
#ifdef _WIN32
        WSACleanup();
#endif
        VR_CLEANUP_SERVER_DRIVER_CONTEXT();
    }
    const char *const *GetInterfaceVersions() override { return k_InterfaceVersions; }

    void RunFrame() override {
        const auto now = Clock::now();
        if (now - sent_ >= std::chrono::milliseconds(10)) {
            sent_ = now;
            SendPoses();
        }
        Receive();
        for (auto &t : trackers_)
            if (t) t->ExpireIfStale();
    }
    bool ShouldBlockStandbyMode() override { return false; }
    void EnterStandby() override {}
    void LeaveStandby() override {}

private:
    struct Host {
        std::string name;
        sockaddr_in addr;
    };

    /// 0 HMD, 1 left controller, 2 right controller, -1 anything else.
    static int What(uint32_t device) {
        if (device == k_unTrackedDeviceIndex_Hmd) return 0;
        auto *props = VRProperties();
        const auto c = props->TrackedDeviceToPropertyContainer(device);
        ETrackedPropertyError err = TrackedProp_Success;
        const int32_t cls = props->GetInt32Property(c, Prop_DeviceClass_Int32, &err);
        if (err != TrackedProp_Success || cls != TrackedDeviceClass_Controller) return -1;
        const int32_t role = props->GetInt32Property(c, Prop_ControllerRoleHint_Int32, &err);
        if (err != TrackedProp_Success) return -1;
        return role == TrackedControllerRole_LeftHand ? 1 : role == TrackedControllerRole_RightHand ? 2 : -1;
    }

    static void Quaternion(const float (&m)[3][4], float (&q)[4]) {
        const auto half = [](float v) { return std::sqrt(v > 0.f ? v : 0.f) / 2.f; };
        q[3] = half(1 + m[0][0] + m[1][1] + m[2][2]);
        q[0] = std::copysign(half(1 + m[0][0] - m[1][1] - m[2][2]), m[2][1] - m[1][2]);
        q[1] = std::copysign(half(1 - m[0][0] + m[1][1] - m[2][2]), m[0][2] - m[2][0]);
        q[2] = std::copysign(half(1 - m[0][0] - m[1][1] + m[2][2]), m[1][0] - m[0][1]);
    }

    void SendPoses() {
        TrackedDevicePose_t poses[k_unMaxTrackedDeviceCount]{};
        VRServerDriverHost()->GetRawTrackedDevicePoses(0.f, poses, k_unMaxTrackedDeviceCount);
        PosePacket p{};
        p.magic = kMagicPoses;
        p.version = VersionNumber();
        bool sent[3] = {};
        for (uint32_t i = 0; i < k_unMaxTrackedDeviceCount; ++i) {
            const auto &d = poses[i];
            if (!d.bPoseIsValid || d.eTrackingResult != TrackingResult_Running_OK) continue;
            const int what = What(i);
            if (what < 0 || sent[what]) continue;
            sent[what] = true;
            auto &o = p.p[p.count++];
            o.what = what;
            for (int k = 0; k < 3; ++k) o.pos[k] = d.mDeviceToAbsoluteTracking.m[k][3];
            Quaternion(d.mDeviceToAbsoluteTracking.m, o.rot);
        }
        const int size = static_cast<int>(12 + p.count * sizeof(p.p[0]));
        // Also sent when nothing is tracked: it tells the Jetson where to reply.
        // Ask everywhere until one answers, and again when it falls silent (cable unplugged).
        const bool lost = Clock::now() - heard_ > std::chrono::seconds(2);
        for (int i = 0; i < static_cast<int>(hosts_.size()); ++i)
            if (lost || i == active_)
                sendto(sock_, reinterpret_cast<const char *>(&p), size, 0,
                       reinterpret_cast<const sockaddr *>(&hosts_[i].addr), sizeof(sockaddr_in));
    }

    void Receive() {
        // Bounded so that a flood cannot stall vrserver.
        for (int n = 0; n < 16; ++n) {
            TrackerPacket p;
            sockaddr_in from{};
            socklen_t flen = sizeof(from);
            const auto got = recvfrom(sock_, reinterpret_cast<char *>(&p), sizeof(p), 0,
                                      reinterpret_cast<sockaddr *>(&from), &flen);
            if (got <= 0) break;
            int src = -1;
            for (int i = 0; i < static_cast<int>(hosts_.size()); ++i)
                if (from.sin_addr.s_addr == hosts_[i].addr.sin_addr.s_addr && from.sin_port == hosts_[i].addr.sin_port)
                    src = i;
            if (src < 0 || got < 8 || p.magic != kMagicTrackers ||
                p.count > kMaxTrackers || static_cast<size_t>(got) != 8 + p.count * sizeof(TrackerPose))
                continue;
            if (src != active_) {
                if (active_ >= 0 && Clock::now() - heard_ < std::chrono::seconds(1)) continue;
                active_ = src;
                Log("receiving from " + hosts_[src].name);
            }
            heard_ = Clock::now();
            for (uint32_t i = 0; i < p.count; ++i) Apply(p.t[i]);
        }
    }

    void Apply(const TrackerPose &t) {
        if (t.id < 1 || t.id > kMaxTrackers) return;
        auto &slot = trackers_[t.id - 1];
        if (!slot) {
            if (!t.valid) return;
            const Role &r = kRoles[t.id - 1];
            // Assign the body role so the user does not have to in SteamVR's settings.
            VRSettings()->SetString(k_pch_Trackers_Section, (std::string("/devices/fbt/") + r.serial).c_str(), r.role);
            slot = std::make_unique<Tracker>(r);
            if (!VRServerDriverHost()->TrackedDeviceAdded(r.serial, TrackedDeviceClass_GenericTracker, slot.get()))
                Log(std::string("could not add ") + r.serial);
        }
        slot->Update(t.valid ? &t : nullptr);
    }

    SOCKET sock_ = INVALID_SOCKET;
    std::vector<Host> hosts_;
    int active_ = -1;  // index into hosts_
    Clock::time_point heard_{};
    Clock::time_point sent_{};
    std::unique_ptr<Tracker> trackers_[kMaxTrackers];
};

Provider g_provider;
}  // namespace

EXPORT void *HmdDriverFactory(const char *name, int *ret) {
    if (std::strcmp(name, IServerTrackedDeviceProvider_Version) == 0) return &g_provider;
    if (ret) *ret = VRInitError_Init_InterfaceNotFound;
    return nullptr;
}
