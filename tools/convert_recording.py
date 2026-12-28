#!/usr/bin/env python3
"""Turns recordings of before 2026-12-28, single .txt files, into folders for `fbt replay`.

usage: convert_recording.py [--config fbt.conf] FILE.txt...

A folder is made next to each file; the files stay. They did not say with which settings they were
made, so today's are taken from --config and from the body.conf and lens.conf next to it.
"""
import argparse
import datetime
import os
import re

# The columns of src/record.rs.
JOINTS = """nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow
right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle
left_big_toe left_small_toe left_heel right_big_toe right_small_toe right_heel""".split()
POSE = "x_m y_m z_m qx qy qz qw".split()
POSES = "frame t_s camera_t_s submitted_t_s ready_t_s crop_x0_px crop_y0_px crop_step".split()
POSES += [f"{j}_{v}" for j in JOINTS for v in ("u_px", "v_px", "z_m", "score")]
DEVICES = ["frame", "t_s"] + [f"{d}_{v}" for d in ("hmd", "left", "right") for v in POSE]
EVENTS = ["frame", "t_s", "event", "detail"]
# How many words the lines of the old form have.
WORDS = {"F": 3 + 4 * len(JOINTS), "H": 5, "P": 10}

# Today's settings, or guesses: the start from the date of the file, the size of the picture from the
# program's usual camera mode.
ESTIMATED = "started picture_size user_height hfov elbows cam_height cam_pitch body lens".split()
UNKNOWN = """camera thr min_cutoff beta depth_cutoff depth_beta commit source network detector input
mode slots jpeg rate""".split()
MISSING = """trackers.csv submitted_t_s ready_t_s crop_x0_px crop_y0_px crop_step, frames without a
person, events and messages"""


def seconds(t):
    return f"{float(t):.9f}"


def pose_row(frame, words):
    t, camera_t, *k = words
    depth = any(float(z) for z in k[2::4])  # The network for the NVDLA has none and wrote zeros.
    for i in range(0, len(k), 4):
        k[i + 2] = k[i + 2] if depth else ""
    return [frame, seconds(t), camera_t, *[""] * 5, *k]


def device_row(frame, t, devices):
    return [frame, seconds(t), *(v for d in devices for v in d or [""] * 7)]


def read(path):
    """The rows of poses.csv and devices.csv, the last time, and how many lines were damaged."""
    poses, devices, waiting, damaged, last = [], [], [], 0, "0"
    with open(path) as f:
        for line in f:
            kind, *words = line.split() or [""]
            if not line.endswith("\n") or len(words) + 1 != WORDS.get(kind):
                damaged += 1
                continue
            last = words[0]
            if kind == "F":
                # A packet belongs to the frame for which the tracker took it in, the next one.
                devices += [device_row(len(poses), *p) for p in waiting]
                waiting = []
                poses.append(pose_row(len(poses), words))
            elif kind == "H":
                # Here z pointed the other way. The rotation follows in a P, if it was recorded.
                x, y, z = words[1:]
                z = z[1:] if z.startswith("-") else "-" + z
                hmd = None if x == "NaN" else [x, y, z, "", "", "", ""]
                waiting.append((words[0], [hmd, None, None]))
            elif waiting:
                waiting[-1][1][int(words[1])] = words[2:]
    return poses, devices, float(last), damaged


def conf(path):
    """The lines name=value of a settings file, without the spaces that it may have around them."""
    try:
        with open(path) as f:
            pairs = [l.partition("=") for l in f if "=" in l and not l.strip().startswith("#")]
    except FileNotFoundError:
        return []
    return [f"{name.strip()}={value.strip()}" for name, _, value in pairs]


def settings(config):
    folder = os.path.dirname(config)
    out = conf(config) + ["body." + l for l in conf(os.path.join(folder, "body.conf"))]
    lens = os.path.join(folder, "lens.conf")
    if os.path.exists(lens):
        with open(lens) as f:
            out.append("lens=" + " ".join(f.read().split()))
    return out


def write(path, columns, rows):
    with open(path, "w") as f:
        for r in [columns, *rows]:
            f.write(",".join(map(str, r)) + "\n")


def convert(path, config):
    poses, devices, last, damaged = read(path)
    # The file was last written when its last line was.
    end = datetime.datetime.fromtimestamp(os.path.getmtime(path)).astimezone()
    started = end - datetime.timedelta(seconds=last)
    name = os.path.splitext(os.path.basename(path))[0]
    memo = re.sub(r"^\d{4}-\d\d-\d\d-?", "", name)
    folder = started.strftime("%Y-%m-%d_%H%M%S") + (memo and "_" + memo)
    folder = os.path.join(os.path.dirname(path), folder)
    limits = "missing: " + " ".join(MISSING.split())
    limits += "; rounded to 0.1 ms, 0.1 mm, 0.1 px, 0.01 of a score"
    if damaged:
        limits += f"; damaged lines left out: {damaged}"
    os.mkdir(folder)
    with open(os.path.join(folder, "session.conf"), "w") as f:
        lines = [
            "format=1",
            f"started={started.isoformat(timespec='milliseconds')}",
            f"memo={memo}",
            f"converted_from={os.path.basename(path)}",
            "estimated=" + ",".join(ESTIMATED),
            "unknown=" + ",".join(UNKNOWN),
            f"limits={limits}",
            *settings(config),
        ]
        f.write("\n".join(lines) + "\n")
    write(os.path.join(folder, "poses.csv"), POSES, poses)
    write(os.path.join(folder, "devices.csv"), DEVICES, devices)
    # Whether the program ended by itself is not known. Without an end, a recording counts as broken.
    events = [[0, seconds(0), "picture_size", "1280x720"]]
    events += [[len(poses), seconds(last), "end", "reason unknown"]]
    write(os.path.join(folder, "events.csv"), EVENTS, events)
    print(f"{folder}: {len(poses)} frames, {len(devices)} packets, {damaged} damaged lines")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    a.add_argument("--config", default="fbt.conf", help="today's settings (default: fbt.conf)")
    a.add_argument("files", nargs="+", metavar="FILE.txt")
    a = a.parse_args()
    for p in a.files:
        convert(p, a.config)
