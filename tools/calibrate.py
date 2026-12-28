#!/usr/bin/env python3
"""Lens calibration from the board shown at /board. Started by fbt; prints one JSON status per line.

usage: calibrate.py SNAPSHOT_URL OUTPUT_FILE   (URL "-": recompute from the views kept last time)
"""
import json, os, sys, time, urllib.request

import cv2
import numpy as np

COLS, ROWS = 9, 6  # inner corners; keep in sync with web/board.html
TIMEOUT = 600
ENOUGH, ENOUGH_TILTED = 10, 8  # what will do when time runs out
SKIP = 25  # seconds before a view that cannot be reached is put off
TILT = 35
CENTRE_SIGMA = 0.06  # how far the optical centre usually is from the image centre, per image width
OBJ = np.zeros((1, COLS * ROWS, 3), np.float64)
OBJ[0, :, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2)
# The printed pattern extends one square beyond the inner corners.
OUTER = np.array([[[-1, -1, 0], [COLS, -1, 0], [COLS, ROWS, 0], [-1, ROWS, 0]]], np.float64)


def say(state, **kw):
    print(json.dumps(dict(state=state, **kw), ensure_ascii=False), flush=True)


def find(gray):
    k = 2 if gray.shape[1] > 900 else 1
    small = cv2.resize(gray, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else gray
    # The classic detector can take many seconds on cluttered images; this one is bounded.
    ok, c = cv2.findChessboardCornersSB(small, (COLS, ROWS), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    c = (c.astype(np.float32) + 0.5) * k - 0.5
    pitch = np.linalg.norm(np.diff(c.reshape(ROWS, COLS, 2), axis=1), axis=2).min()
    if pitch < 8:
        return None
    r = int(np.clip(pitch / 3, 2, 9))
    cv2.cornerSubPix(gray, c, (r, r), (-1, -1), (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 0.01))
    return c.reshape(-1, 2).astype(np.float64)


def plan():
    """Views to take, as (column, row, tilt about x, tilt about y); tilts are what reveal the focal length."""
    top, bottom, right, left = (1, 0), (-1, 0), (0, 1), (0, -1)  # the side nearer the camera
    # Away from the centre only tilts that turn the board towards the camera; others leave it too slanted to detect.
    at = [(1, 1, (0, 0)), (1, 1, top), (1, 1, bottom), (1, 1, right), (1, 1, left), (0, 0, top), (1, 0, top), (2, 0, right),
          (2, 1, right), (2, 2, bottom), (1, 2, bottom), (0, 2, left), (0, 1, left)]
    return [(c, r, *t) for c, r, t in at]



def nominal(f, size):
    return np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])


def project(pts, R, t, K):
    return cv2.fisheye.projectPoints(pts, cv2.Rodrigues(R)[0], t.reshape(3, 1), K, np.zeros(4))[0][0]


def target(view, upright, K, size):
    """Pose and outline that the board should have for a planned view."""
    c, r, tx, ty = view
    R = cv2.Rodrigues(np.radians(TILT) * np.array([tx, ty, 0.0]))[0]
    if upright:
        R = R @ cv2.Rodrigues(np.array([0, 0, np.pi / 2]))[0]
    wh, z = np.array(size, float), 15.0
    p = wh * [(0.2, 0.5, 0.8)[c], (0.25, 0.5, 0.75)[r]]
    for _ in range(12):
        n = cv2.fisheye.undistortPoints(p[None, None], K, np.zeros(4))[0, 0]
        t = np.r_[n, 1.0] * z - R @ OBJ[0].mean(0)
        q = project(OUTER, R, t, K)
        lo, hi = q.min(0), q.max(0)
        z *= max((hi - lo) / (wh * [0.42, 0.55]))
        p += np.maximum(0.03 * wh - lo, 0) - np.maximum(hi - 0.97 * wh, 0)
    depth = (R @ OUTER[0].T).T[:, 2]
    near = int(np.argmin(depth + np.roll(depth, -1))) if tx or ty else None
    return R, q, near


def poses(c, K):
    """Possible board poses; a small planar board can look the same tilted either way."""
    n = cv2.fisheye.undistortPoints(c[None], K, np.zeros(4))
    _, rs, ts, _ = cv2.solvePnPGeneric(OBJ, n, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    out = []
    for r, t in zip(rs, ts):
        R = cv2.Rodrigues(r)[0]
        out.append((np.sqrt(((project(OBJ, R, t, K) - c) ** 2).sum(1).mean()), R, t.ravel()))
    out.sort(key=lambda o: o[0])
    return [o for o in out if o[0] < 1.5 * out[0][0] + 0.5]


def angle(A, B):
    """Degrees between the planes of two boards, whichever way round they are held."""
    return float(np.degrees(np.arccos(min(1.0, abs(A[:, 2] @ B[:, 2])))))


def advice(goal, q, found, K, size):
    """What to change to match the target, or None when it matches."""
    R, want, near = goal
    d = (want.mean(0) - q.mean(0)) / size[0]
    if np.hypot(*d) > 0.08:
        return "move", "矢印の方へ動かして、枠に重ねてください"
    area = lambda o: cv2.contourArea(o.astype(np.float32))
    k = np.sqrt(area(q) / area(want))
    if not 0.65 < k < 1.5:
        return "size", "カメラに近づけてください" if k < 1 else "カメラから離してください"
    if min(angle(R, P) for _, P, _ in found) > 16:
        if near is None:
            return "tilt", "傾けずに、カメラと正面から向き合わせてください"
        # The preview is mirrored, so sides are named as they appear on screen.
        m = (want[near] + want[(near + 1) % 4]) / 2 - want.mean(0)
        side = ("画面の左側" if m[0] > 0 else "画面の右側") if abs(m[0]) > abs(m[1]) else ("下側" if m[1] > 0 else "上側")
        return "tilt", f"{side}がカメラに近づくように傾けてください"
    return None


def initial(views, size):
    """Rough lens and board poses to start from."""
    best = None
    for scale in (0.35, 0.5, 0.65, 0.8):
        f = scale * size[0]
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        poses, err = [], []
        for v in views:
            n = cv2.fisheye.undistortPoints(v[None], K, np.zeros(4))
            ok, r, t = cv2.solvePnP(OBJ, n, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
            if not ok or t[2] <= 0:
                break
            poses.append(np.r_[r.ravel(), t.ravel()])
            err.append(((cv2.fisheye.projectPoints(OBJ, r, t, K, np.zeros(4))[0][0] - v) ** 2).sum(1).mean())
        else:
            if best is None or np.median(err) < best[0]:
                best = (np.median(err), f, poses)
    return best and best[1:]


def solve(views, size):
    """Least squares with square pixels (one focal length) and a weak prior on the optical centre.

    How far the screen stretches the pattern is solved for too; a few percent of it ruins the result.
    Returns the lens f, cx, cy, k1, k2, the RMS error per view, and the standard error of f relative to f.
    """
    start = initial(views, size)
    if start is None:
        return None
    centre = np.array([size[0] / 2, size[1] / 2])
    x = np.r_[start[0], centre, 0, 0, np.concatenate(start[1]), 1.0]
    n, m = len(x), len(views)

    def terms(x):
        K = np.array([[x[0], 0, x[1]], [0, x[0], x[2]], [0, 0, 1.0]])
        D = np.array([x[3], x[4], 0, 0])
        res, H, g = np.empty((m, OBJ.shape[1], 2)), np.zeros((n, n)), np.zeros(n)
        cost = 0.0
        obj = OBJ * [x[-1], 1, 1]
        for i, v in enumerate(views):
            p = x[5 + 6 * i : 11 + 6 * i]
            q, J = cv2.fisheye.projectPoints(obj, p[:3].reshape(3, 1), p[3:].reshape(3, 1), K, D)[:2]
            res[i] = q[0] - v
            # Columns: fx fy cx cy k1..k4 rotation translation skew
            A = np.c_[J[:, 0] + J[:, 1], J[:, 2:6], J[:, 8:14], (J[:, 11:14] @ cv2.Rodrigues(p[:3])[0][:, 0]) * np.repeat(OBJ[0, :, 0], 2)]
            r = res[i].reshape(-1)
            w = 1 / np.sqrt(1 + (res[i] ** 2).sum(1).mean() / scale**2)  # soften bad views
            cost += 2 * scale**2 * (1 / w - 1) * OBJ.shape[1]
            at = np.r_[0:5, 5 + 6 * i : 11 + 6 * i, n - 1]
            H[np.ix_(at, at)] += w * A.T @ A
            g[at] += w * A.T @ r
        # The corner errors within a view are not independent, hence a prior stronger than one corner's worth.
        pw = m * scale**2 / (CENTRE_SIGMA * size[0]) ** 2
        c = x[1:3] - centre
        H[[1, 2], [1, 2]] += pw
        g[1:3] += pw * c
        for k in (3, 4):  # keeps the distortion terms from trading off against each other
            kw = scale**2 / 0.2**2
            H[k, k] += kw
            g[k] += kw * x[k]
            cost += kw * x[k] ** 2
        aw = scale**2 / 0.05**2
        H[-1, -1] += aw
        g[-1] += aw * (x[-1] - 1)
        return cost + pw * (c @ c) + aw * (x[-1] - 1) ** 2, res, H, g

    scale, lam = 0.5, 1e-3
    cost, res, H, g = terms(x)
    for _ in range(200):
        step = np.linalg.solve(H + lam * np.diag(np.diag(H)), -g)
        y = x + step
        try:
            new = terms(y) if y[0] > 0 else (np.inf,)
        except cv2.error:
            new = (np.inf,)
        if np.isfinite(new[0]) and new[0] < cost:
            done = cost - new[0] < 1e-9 * cost
            x, lam = y, max(lam / 5, 1e-9)
            cost, res, H, g = new
            if done:
                break
        else:
            lam *= 5
            if lam > 1e9:
                break
    err = np.sqrt((res**2).sum(2).mean(1))
    # Per-view errors are correlated, so count views rather than corners.
    var = np.linalg.inv(H)[0, 0] * np.mean(err**2) * OBJ.shape[1] / 4
    return x[:5], err, float(np.sqrt(var) / x[0])


def calibrate(views, size):
    for _ in range(3):
        r = solve(views, size)
        if r is None:
            return None
        x, err, unsure = r
        keep = err < max(2.0 * np.median(err), 0.3)
        if keep.all() or keep.sum() < 9:
            break
        views = [v for v, k in zip(views, keep) if k]
    K = np.array([[x[0], 0, x[1]], [0, x[0], x[2]], [0, 0, 1.0]])
    return float(np.sqrt((err**2).mean())), K, np.array([x[3], x[4], 0, 0]), unsure


def hfov(K, D, w):
    """Horizontal field of view in degrees, or None where the distortion model folds over."""
    t = np.linspace(0, 1.5, 3000)
    td = t * (1 + D[0] * t**2 + D[1] * t**4)
    if (np.diff(td) <= 0).any():
        t, td = t[: np.argmax(np.diff(td) <= 0) + 1], td[: np.argmax(np.diff(td) <= 0) + 1]
    edges = [K[0, 2] / K[0, 0], (w - K[0, 2]) / K[0, 0]]
    if max(edges) > td[-1]:
        return None
    return float(np.degrees(sum(np.interp(e, td, t) for e in edges)))


def main():
    url, out = sys.argv[1:3]
    if url == "-":  # recompute from the views kept last time
        d = np.load(out + ".views.npz")
        return finish(list(d["views"]), tuple(int(v) for v in d["size"]), out)
    todo, views, tilted, prev, size, f = plan(), [], 0, None, None, None
    total = len(todo)
    start = since = time.time()
    shown = False  # whether the board was seen since the current outline came up
    upright, guide, msg, step = True, {}, "模様をカメラに映してください", "find"
    while todo:
        now = time.time()
        if now - start > TIMEOUT:
            if len(views) >= ENOUGH and tilted >= ENOUGH_TILTED:
                break
            return say("failed", msg="時間切れです。明るい場所で、模様を大きく映してやり直してください。")
        if now - since > SKIP and shown:
            if len(views) >= total - 2:  # a few awkward ones are not worth insisting on
                break
            todo.append(todo.pop(0))
            since, shown = now, False
        say("collecting", n=len(views), need=total, step=step, msg=msg, **guide)
        try:
            data = urllib.request.urlopen(url, timeout=5).read()
        except OSError:
            msg = "カメラの映像を待っています"
            time.sleep(1)
            continue
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = gray.shape[::-1]
        f = f or 0.6 * size[0]
        K = nominal(f, size)
        c = find(gray)
        if c is not None:
            g = c.reshape(ROWS, COLS, 2)
            along = g[:, -1].mean(0) - g[:, 0].mean(0)
            upright = bool(abs(along[1]) > abs(along[0]))
        goal = target(todo[0], upright, K, size)
        norm = lambda q: (q / size).round(4).tolist()
        guide = dict(target=norm(goal[1]), near=goal[2])
        if c is None:
            prev, step, msg = None, "find", "模様全体が映るようにしてください"
            continue
        shown = True
        found = poses(c, K)
        q = project(OUTER, found[0][1], found[0][2], K)
        guide["seen"] = norm(q)
        moved = np.inf if prev is None else np.linalg.norm(c - prev, axis=1).mean()
        prev = c
        todo_next = advice(goal, q, found, K, size)
        if todo_next:
            step, msg = todo_next
            continue
        if moved > 0.003 * size[0]:
            step, msg = "hold", "そのまま止めてください"
            continue
        views.append(c)
        tilted += goal[2] is not None
        todo.pop(0)
        since, shown, step, msg = time.time(), False, "next", "撮れました。次の枠へ"
        if len(views) % 5 == 0:  # the outlines get truer as the lens becomes known
            r = solve(views, size)
            if r and 0.3 < r[0][0] / size[0] < 1.5 and r[2] < 0.1:
                f = r[0][0]
    finish(views, size, out)


def finish(views, size, out):
    say("computing", msg="計算しています")
    # Kept so that a doubtful result can be examined or recomputed.
    np.savez(out + ".views.npz", views=np.array(views), size=size)
    r = calibrate(views, size)
    if r is None or r[0] > 1.0:
        return say("failed", msg="うまく測れませんでした。" + (f"(誤差 {r[0]:.2f} px)" if r else "") + "ゆっくり動かしてやり直してください。")
    rms, K, D, unsure = r
    if unsure > 0.03:
        return say("failed", msg="傾きが足りず、画角を決められませんでした。模様をもっと大きく傾けてやり直してください。")
    v = [size[0], size[1], K[0, 0], K[1, 1], K[0, 2], K[1, 2], *D]
    with open(out + ".tmp", "w") as f:
        f.write(" ".join(f"{x:.8g}" for x in v) + "\n")
    os.replace(out + ".tmp", out)
    fov = hfov(K, D, size[0])
    say("done", rms=round(rms, 3), hfov=fov and round(fov, 1), msg="完了しました")


if __name__ == "__main__":
    main()
