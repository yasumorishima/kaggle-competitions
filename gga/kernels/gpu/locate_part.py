# ---- [ours] v9gpu: find the controlled character by testing the movement keys (idea: alexchilton) ----------
# At the start of a game and after every reload inside it, the actor presses the movement keys named in the controls
# in a short random order mixed with idle steps (about 12 grid points, ~2.5 s), keeps one small frame per grid point,
# and finds the place whose change follows the key presses (mean change after a press minus mean change after an idle
# step). Its position in each probe frame (what differs from most other frames there) gives the shift each key
# causes; it counts as the character only when two keys move it in different, repeatable ways. The position is
# then tracked from frame to frame by template matching, and the actor and the coach get one line: where the character is on the 0-999 grid
# and what each key does to it. Pure numpy; any failure turns the part off for the game (patch.py wraps every call).
# patch.py pastes this text into the agent cell (numpy as np, PIL Image and hashlib are imported there).
import random as _loc_random

LOCATE = True              # the part's switch (patch.py --locate pastes it)
LOC_W, LOC_H = 160, 90     # working frame (RGB, 0..1): ~10 px cells on a 1600x900 page
LOC_HOLD_MS = 150          # one press per grid point (200 ms), released before the next one
LOC_REPEAT = 2             # presses of each key in one probe
LOC_IDLE = 3               # idle grid points in one probe (the baseline for motion the keys do not cause)
LOC_MAX_PROBES = 4         # per game: the start and up to 3 reloads
LOC_TRIES = 2              # per screen: a failed probe is tried once more LOC_RETRY_S later
LOC_RETRY_S = 20.0
LOC_MIN_LEFT_S = 20.0      # no probe in the last seconds of a game
LOC_GAP_S = 0.45           # a longer gap between two probe steps (menu step, slow frame) spoils the probe
LOC_MIN_PEAK = 0.02        # mean RGB change (0..1) the key-driven place must show
LOC_MAX_SPREAD = 0.06      # ... and it must be local: share of cells above half the peak
LOC_PATCH = 3              # half side (cells) of the matched patch
LOC_PATH_R = 6             # radius (cells) around the character's path inside which key-driven change is its own
LOC_WIN = 16               # half side (cells) of the window around the key-driven place
LOC_TRACK_R = 14           # search radius (cells) when tracking between actor steps
LOC_TRACK_MSE = 0.012      # tracking accepts a match below this mean squared error ...
LOC_TRACK_RATIO = 0.6      # ... and below this share of the median error in the search window
LOC_STALE_S = 30.0         # after this long without a match the line says "last seen"

_LOC_ARROWS = ('ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown')
_LOC_WASD = ('a', 'd', 'w', 's')


def loc_keys(text):
    """Movement keys the controls name: the arrow keys, else WASD, else none (no probe)."""
    t = str(text or '')
    if re.search(r'arrow', t, re.I):
        return _LOC_ARROWS
    if re.search(r'\bWASD\b|\bW\s*[,/]?\s*A\s*[,/]?\s*S\s*[,/]?\s*D\b', t, re.I):
        return _LOC_WASD
    return ()


def loc_plan(keys, seed):
    """Each key LOC_REPEAT times and LOC_IDLE idle steps (None), shuffled with a fixed seed."""
    seq = [k for k in keys for _ in range(LOC_REPEAT)] + [None] * LOC_IDLE
    _loc_random.Random(seed).shuffle(seq)
    return seq


def loc_small(img):
    return np.asarray(img.convert('RGB').resize((LOC_W, LOC_H), Image.BILINEAR), dtype=np.float32) / 255.0


def _loc_box3(a):
    p = np.pad(a, 1, mode='edge')
    return sum(p[dy:dy + a.shape[0], dx:dx + a.shape[1]] for dy in range(3) for dx in range(3)) / 9.0


def _loc_clip(c, h=LOC_PATCH):
    return (int(_clamp(c[0], h, LOC_H - 1 - h)), int(_clamp(c[1], h, LOC_W - 1 - h)))


def loc_match(tpl, B, c, R):
    """Best shift (dy, dx) of the patch tpl (centred at cell c) inside frame B within radius R, its mean squared
    error, the error at zero shift and the median error over the window."""
    h = LOC_PATCH
    y, x = c
    errs = {}
    for dy in range(-R, R + 1):
        yy = y + dy
        if yy - h < 0 or yy + h >= LOC_H:
            continue
        for dx in range(-R, R + 1):
            xx = x + dx
            if xx - h < 0 or xx + h >= LOC_W:
                continue
            d = B[yy - h:yy + h + 1, xx - h:xx + h + 1] - tpl
            errs[(dy, dx)] = float((d * d).mean()) + 1e-6 * (dy * dy + dx * dx)   # ties: the smaller shift
    if not errs:
        return (0, 0), 1.0, 1.0, 1.0
    best = min(errs, key=errs.get)
    vals = sorted(errs.values())
    return best, errs[best], errs.get((0, 0), errs[best]), vals[len(vals) // 2]


def _loc_patch(A, c):
    h = LOC_PATCH
    return A[c[0] - h:c[0] + h + 1, c[1] - h:c[1] + h + 1]


def loc_analyse(F, plan, size):
    """F: the small frames of one probe, one per grid point (len(plan) + 2 of them); plan[t] the key pressed at grid
    point t (None = idle). Its effect shows in the change F[t+1] -> F[t+2] (lag 1: a reply takes effect at the next
    grid point, whose image is drawn before it); lag 2 is also tried for games that react a frame late.
    Returns {'ok', 'cell', 'pos' (frame px), 'keys' {key: (dx, dy) frame px}, 'tpl', 'fs', 'lag', 'peak', 'spread'}."""
    A = np.stack(F)
    m = np.abs(np.diff(A, axis=0)).mean(-1)            # m[j]: change F[j] -> F[j+1]
    fw, fh = size
    sx, sy = fw / LOC_W, fh / LOC_H
    best = None
    for lag in (1, 2):
        mv = [m[t + lag] for t, a in enumerate(plan) if a and t + lag < len(m)]
        idl = [m[t + lag] for t, a in enumerate(plan) if not a and t + lag < len(m)]
        if len(mv) < 3:
            continue
        S = _loc_box3(np.mean(mv, 0) - (np.mean(idl, 0) if idl else 0.0))
        c = np.unravel_index(int(np.argmax(S)), S.shape)
        peak = float(S[c])
        spread = float((S > 0.5 * peak).mean()) if peak > 0 else 1.0
        if best is None or peak * (spread <= LOC_MAX_SPREAD) > best[0] * (best[3] <= LOC_MAX_SPREAD):
            best = (peak, lag, (int(c[0]), int(c[1])), spread, S)
    res = {'ok': False, 'peak': 0.0, 'spread': 1.0, 'fs': size}
    if best is None:
        return res
    peak, lag, c, spread, S = best
    res.update(peak=peak, spread=spread, lag=lag)
    if peak < LOC_MIN_PEAK or spread > LOC_MAX_SPREAD:
        return res
    # where the character is in frame i: what differs between frame i and the other frames in which something
    # changed near the key-driven place (its spot in frame i lights up in nearly all those differences, a spot it
    # had in other frames only in the few taken there): the local centre of the brightest part of their median
    y0, y1 = max(0, c[0] - LOC_WIN), min(LOC_H, c[0] + LOC_WIN + 1)
    x0, x1 = max(0, c[1] - LOC_WIN), min(LOC_W, c[1] + LOC_WIN + 1)
    win = A[:, y0:y1, x0:x1]
    near = _loc_box3((S[y0:y1, x0:x1] >= 0.2 * peak).astype(np.float32)) > 0   # where the keys moved things
    pos = []
    for i in range(len(win)):
        maps = [_loc_box3(np.abs(win[i] - win[j]).mean(-1)) * near for j in range(len(win)) if j != i]
        maps = [d for d in maps if float(d.max()) >= LOC_MIN_PEAK]
        if len(maps) < 3:
            pos.append(None)
            continue
        M = np.median(maps, 0)
        cy, cx = np.unravel_index(int(np.argmax(M)), M.shape)
        top = float(M[cy, cx])
        if top < LOC_MIN_PEAK:
            pos.append(None)
            continue
        ly0, lx0 = max(0, cy - 3), max(0, cx - 3)
        loc = M[ly0:cy + 4, lx0:cx + 4]
        w = np.where(loc >= 0.5 * top, loc, 0.0)
        yy, xx = np.mgrid[ly0:ly0 + loc.shape[0], lx0:lx0 + loc.shape[1]]
        pos.append((y0 + float((w * yy).sum() / w.sum()), x0 + float((w * xx).sum() / w.sum())))
    keys, consistent = {}, 0
    for k in dict.fromkeys(a for a in plan if a):
        ds = [(pos[t + lag + 1][1] - pos[t + lag][1], pos[t + lag + 1][0] - pos[t + lag][0])
              for t, a in enumerate(plan) if a == k and t + lag + 1 < len(pos)
              and pos[t + lag] is not None and pos[t + lag + 1] is not None]
        if not ds:
            continue
        mdx, mdy = float(np.median([v[0] for v in ds])), float(np.median([v[1] for v in ds]))
        keys[k] = (mdx * sx, mdy * sy)
        if len(ds) >= 2 and max(abs(v[0] - mdx) + abs(v[1] - mdy) for v in ds) <= 1.5:
            consistent += 1
    # it is the character only if the keys move it in different, repeatable ways (a thing that moves on its own
    # moves the same whatever the key): two keys whose shifts differ by a cell or more, each repeatable
    vec = [(dx / sx, dy / sy) for dx, dy in keys.values()]
    differ = any(abs(u[0] - v[0]) + abs(u[1] - v[1]) >= 1.0 for i, u in enumerate(vec) for v in vec[i + 1:])
    # and only if it is the one place the keys move: no other strong key-driven change away from its path
    # (a scrolling world or a row of look-alike things fails here, and the actor gets no line)
    yy, xx = np.mgrid[0:LOC_H, 0:LOC_W]
    off = np.ones_like(S, dtype=bool)
    for p in pos:
        if p is not None:
            off &= (yy - p[0]) ** 2 + (xx - p[1]) ** 2 > LOC_PATH_R ** 2
    other = float(S[off].max()) if off.any() else 0.0
    res.update(consistent=consistent, other=other)
    if not differ or consistent < 2 or pos[-1] is None or other > 0.5 * peak:
        return res
    cl = _loc_clip((int(round(pos[-1][0])), int(round(pos[-1][1]))))
    res.update(ok=True, cell=cl, keys=keys, tpl=_loc_patch(A[-1], cl).copy(),
               pos=((pos[-1][1] + 0.5) * sx, (pos[-1][0] + 0.5) * sy))
    return res


def loc_track(L, small, el):
    """Follow the character to the new frame; True when the match is good (position and time updated)."""
    s, e, _, med = loc_match(L['tpl'], small, L['cell'], LOC_TRACK_R)
    if e > LOC_TRACK_MSE or e > LOC_TRACK_RATIO * med:
        return False
    fw, fh = L['fs']
    c = _loc_clip((L['cell'][0] + s[0], L['cell'][1] + s[1]))
    L['cell'], L['seen_t'] = c, el
    L['pos'] = ((c[1] + 0.5) * fw / LOC_W, (c[0] + 0.5) * fh / LOC_H)
    return True


def loc_text(L, box, el):
    """The prompt line, on the 0-999 grid over box (frame px) = what the actor sees; '' when nothing to say."""
    if not L or not L.get('ok'):
        return ''
    fw, fh = L['fs']
    x0, y0, x1, y1 = box if box else (0, 0, fw, fh)
    bw, bh = max(1.0, x1 - x0 - 1), max(1.0, y1 - y0 - 1)
    gx, gy = round((L['pos'][0] - x0) * 999 / bw), round((L['pos'][1] - y0) * 999 / bh)
    if not (0 <= gx <= 999 and 0 <= gy <= 999):
        return ''
    age = el - L.get('seen_t', el)
    where = (f'now at about x={gx} y={gy}' if age < 1.5 else
             f'at about x={gx} y={gy} {age:.0f} s ago' if age <= LOC_STALE_S else
             f'last seen at about x={gx} y={gy} {age:.0f} s ago (lost since)')
    moves = []
    for k, (dx, dy) in L['keys'].items():
        gdx, gdy = round(dx * 999 / bw), round(dy * 999 / bh)
        parts = []
        if abs(gdx) >= 4:
            parts.append(f"{'right' if gdx > 0 else 'left'} {abs(gdx)}")
        if abs(gdy) >= 4:
            parts.append(f"{'down' if gdy > 0 else 'up'} {abs(gdy)}")
        moves.append(f"{k} {' and '.join(parts) if parts else 'no visible move'}")
    return ('YOUR CHARACTER (found by testing the keys: the thing that moves when you press them): '
            f'{where} on the grid. A short press ({LOC_HOLD_MS} ms) moved it: ' + '; '.join(moves) + '.')
