#!/usr/bin/env python3
"""Tests convert_recording.py on made-up data: python3 tools/test_convert_recording.py"""
import csv
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import convert_recording as c


def frame(t, z):
    """A line for one frame. Joint n is at (n, 10 n)."""
    return f"F {t} {t} " + " ".join(f"{n}.0 {10 * n}.0 {z} 0.50" for n in range(23)) + "\n"


OLD = (
    "H 1.0000 0.1000 1.5000 -0.2000\n"
    "P 1.0000 0 0.1000 1.5000 0.2000 0.0000 1.0000 0.0000 0.0000\n"
    "P 1.0000 2 0.4000 1.1000 0.3000 0.0000 0.0000 0.0000 1.0000\n"
    + frame("1.5000", "0.000")
    + "H 2.0000 NaN NaN NaN\n"
    "H 2.1000 0.1000 1.5000 0.2000\n"
    + frame("2.5000", "0.125")
    # Two lines in one, after an error of the disk.
    + "F 2.6 2.6 5.0 5.0 F 2.7 2.7\n"
    + frame("3.5000", "0.125")
    # Came after the last frame.
    + "H 4.0000 0.1000 1.5000 0.2000\n"
    "H 4.2000 0.10"
)


class Convert(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old = self.write("2026-01-02-sitting.txt", OLD)
        # Ten o'clock.
        os.utime(self.old, (1767348000, 1767348000))
        self.write("fbt.conf", "user_height = 1.5\n# hfov=1\nhfov=60\n")
        self.write("body.conf", "# made up\n  thigh = 0.2\nshin=0.3 \n")
        self.write("lens.conf", "1280 720 700 700\n640 360 0 0 0 0\n")

    def write(self, name, text):
        path = os.path.join(self.temp.name, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def convert(self):
        tool = os.path.join(HERE, "convert_recording.py")
        config = os.path.join(self.temp.name, "fbt.conf")
        command = [sys.executable, tool, "--config", config, self.old]
        env = dict(os.environ, TZ="UTC")
        return subprocess.run(command, env=env, capture_output=True, text=True)

    def read(self, name):
        with open(os.path.join(self.temp.name, "2026-01-02_095956_sitting", name)) as f:
            return f.read()

    def rows(self, name):
        return list(csv.DictReader(self.read(name).splitlines()))

    def test_frames(self):
        self.assertEqual(self.convert().returncode, 0)
        rows = self.rows("poses.csv")
        self.assertEqual([r["frame"] for r in rows], ["0", "1", "2"])
        self.assertEqual([r["t_s"] for r in rows], ["1.500000000", "2.500000000", "3.500000000"])
        r = rows[1]
        self.assertEqual((r["right_heel_u_px"], r["right_heel_v_px"]), ("22.0", "220.0"))
        self.assertEqual((r["nose_z_m"], r["nose_score"]), ("0.125", "0.50"))
        self.assertEqual(rows[0]["nose_z_m"], "")
        for column in ("submitted_t_s", "ready_t_s", "crop_x0_px", "crop_y0_px", "crop_step"):
            self.assertEqual(r[column], "")

    def test_packets_belong_to_the_next_frame(self):
        self.convert()
        rows = self.rows("devices.csv")
        self.assertEqual([r["frame"] for r in rows], ["0", "1", "1"])
        self.assertEqual([r["hmd_z_m"] for r in rows], ["0.2000", "", "-0.2000"])
        self.assertEqual([r["hmd_qy"] for r in rows], ["1.0000", "", ""])
        self.assertEqual((rows[0]["left_x_m"], rows[0]["right_x_m"]), ("", "0.4000"))

    def test_session_says_what_is_not_certain(self):
        self.convert()
        conf = dict(l.split("=", 1) for l in self.read("session.conf").splitlines())
        want = {
            "started": "2026-01-02T09:59:56.000+00:00",
            "memo": "sitting",
            "converted_from": "2026-01-02-sitting.txt",
            "user_height": "1.5",
            "hfov": "60",
            "body.thigh": "0.2",
            "body.shin": "0.3",
            "lens": "1280 720 700 700 640 360 0 0 0 0",
        }
        self.assertEqual({k: conf.get(k) for k in want}, want)
        for name in ("started", "picture_size", "user_height", "hfov", "elbows", "body", "lens"):
            self.assertIn(name, conf["estimated"].split(","))
        for name in ("trackers.csv", "submitted_t_s", "ready_t_s", "crop_step"):
            self.assertIn(name, conf["limits"])
        self.assertIn("damaged lines left out: 2", conf["limits"])
        events = [(r["frame"], r["event"]) for r in self.rows("events.csv")]
        self.assertEqual(events, [("0", "picture_size"), ("3", "end")])

    def test_nothing_is_overwritten(self):
        self.convert()
        before = self.read("poses.csv")
        self.assertNotEqual(self.convert().returncode, 0)
        self.assertEqual(self.read("poses.csv"), before)
        with open(self.old) as f:
            self.assertEqual(f.read(), OLD)

    def test_names_are_those_of_the_program(self):
        with open(os.path.join(HERE, "../src/record.rs")) as f:
            program = f.read()
        for name in c.JOINTS + c.POSE + c.POSES[:8] + ["u_px", "v_px", "z_m", "score"]:
            self.assertIn(f'"{name}"', program)


if __name__ == "__main__":
    unittest.main()
