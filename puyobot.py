#!/usr/bin/env python3
import colorsys, ctypes, faulthandler, json, os, platform, random, signal, subprocess, sys, threading, time
import numpy as np

KEYS = {"left": "left", "right": "right", "down": "down", "cw": "x", "ccw": "z"}

# Search. More of anything = stronger and slower; THINK_MS is the hard limit.
THINK_MS = 110
SAMPLES = 64
WIDTH = 120
DEPTH = 12
AHEAD_MS = 50               # thinking while a piece falls: per possible hidden pair. 0 turns it off
THREADS = max(1, (os.cpu_count() or 4) - 2)

# Key timing and human-like extras
DELAY = 1.0                   # multiplies the key delays below: 0 = none, 2 = twice. F6 / F7 change it while running
DELAY_STEP = 0.25
REACTION = (0.015, 0.060)
HOLD = (0.025, 0.055)
GAP_SHORT = (0.018, 0.040)
GAP_LONG = (0.070, 0.130)
LONG_GAP_CHANCE = 0.08
PRE_DROP = (0.020, 0.070)
PRE_DROP_LONG = (0.10, 0.16)
PRE_DROP_LONG_CHANCE = 0.07
ROTATE_ALT_CHANCE = 0.20
OVERSHOOT_CHANCE = 0.10
CHORD_CHANCE = 0.35
CHORD_OVERLAP = (0.006, 0.020)

PANIC_CHANCE = 0.18
PANIC_SPINS = (1, 3)
PANIC_DANGER_MULT = 1.5
TAUNT_CHANCE = 0.35
TAUNT_SPINS = (4, 7)

# Game clock in seconds, used to judge how long an attack takes to land. Check against the real game.
CHAIN_STEP = 1.20           # one chain link
PIECE_TIME = 0.67           # one placement, so 18 placements fit in a 10-chain
WATCH_EVERY = 0.10          # how often the other boards are read
# Screen shake. Distances are in layout units (game scaled to 2383 px wide).
SHAKE_X, SHAKE_Y = 60, 40   # how far a board may jump and still be found
LOST_GRACE = 2.0            # seconds the board may be unreadable before the match counts as over
SETTLE_MAX = 0.25           # longest wait for my board to hold still before reading it
CLIMB = True                # cross full columns with kicks and quick turns; False if the game misses them
QUICK_TURN = 0.14           # wait after a quick turn before the next key

W, H, GARBAGE = 6, 12, 5
COL = [0xFFFF << (16 * x) for x in range(W)]
VISIBLE = sum(0x0FFF << (16 * x) for x in range(W))
DEATH = 1 << (16 * 2 + 11)
EMPTY = (0,) * 6
MOVES = [(x, r) for r in range(4) for x in range(W)
         if 0 <= x + (0, 1, 0, -1)[r] < W]


def bits(n):
    return bin(n).count("1")


def occupied(b):
    return b[0] | b[1] | b[2] | b[3] | b[4] | b[5]


def height(occ, x):
    return ((occ >> (16 * x)) & 0xFFFF).bit_length()


def near(m):
    return (m << 1) | (m >> 1) | (m << 16) | (m >> 16)


def poppers(m):
    u, d, l, r = m & (m >> 1), m & (m << 1), m & (m >> 16), m & (m << 16)
    ud, lr, uo, lo = u & d, l & r, u | d, l | r
    g = (ud & lo) | (lr & uo)
    two = ud | lr | (uo & lo)
    g |= two & near(two)
    if g:
        while True:
            n = (g | near(g)) & m
            if n == g: break
            g = n
    return g


def resolve(b):
    b, chain = list(b), 0
    while True:
        gone = 0
        for c in range(5):
            gone |= poppers(b[c] & VISIBLE)
        if not gone:
            return tuple(b), chain
        chain += 1
        gone |= near(gone) & b[GARBAGE] & VISIBLE
        while gone:
            i = gone.bit_length() - 1
            gone ^= 1 << i
            col = COL[i // 16]
            above = col & ~((2 << i) - 1)
            keep = ~(col & ~((1 << i) - 1))
            b = [(m & keep) | ((m & above) >> 1) for m in b]


def add(b, x, colour):
    y = height(occupied(b), x)
    if y >= 14: return None
    b = list(b)
    b[colour] |= 1 << (16 * x + y)
    return b


def place(board, pair, move):
    axis, child = pair
    x, r = move
    cx = x + (0, 1, 0, -1)[r]
    occ = occupied(board)
    for i in range(min(2, x, cx), max(2, x, cx) + 1):
        if i != 2 and height(occ, i) >= 12: return None
    order = [(x, axis), (cx, child)]
    if r == 2: order.reverse()
    b = board
    for col, colour in order:
        b = add(b, col, colour)
        if b is None: return None
    b, chain = resolve(b)
    if occupied(b) & DEATH: return None
    return b, chain


def shape(b):
    occ = occupied(b)
    hs = [height(occ, x) for x in range(W)]
    mean = sum(hs) / W
    want = (2, 0, -2, -2, 0, 2)
    bumps = sum(abs(h - mean - w) for h, w in zip(hs, want))
    links = sum(bits(m & (m << 1)) + bits(m & (m << 16)) for m in b[:5])
    danger = max(0, hs[2] - 8) ** 2
    return 25 * links - 15 * bumps - 150 * danger - 60 * bits(b[GARBAGE])


def triggers(b, most):
    occ = occupied(b)
    for x in range(W):
        y = height(occ, x)
        if any(height(occ, i) >= 12 for i in range(min(x, 2), max(x, 2) + 1)
               if i != 2): continue
        if x == 2 and y >= 12: continue
        for c in range(5):
            if not near(b[c]) & (1 << (16 * x + y)): continue
            t = b
            for need in range(1, most + 1):
                t = add(t, x, c)
                if t is None: break
                n = resolve(t)[1]
                if n:
                    yield n, need, y
                    break


def potential(b):
    found = sorted((n * n * 60 + n * 200 - need * 120 + y * 25
                    for n, need, y in triggers(b, 3)), reverse=True)
    return found[0] + 0.15 * sum(found[1:3]) if found else 0


def chain_ready(b):
    return max((t[0] for t in triggers(b, 2)), default=0)


def load_brain():
    """Build brain.cpp for this machine if needed. macOS and Linux builds never mix."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "brain.cpp")
    lib = os.path.join(here, "build", f"brain-{platform.system()}-{platform.machine()}.so".lower())
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        os.makedirs(os.path.dirname(lib), exist_ok=True)
        native = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
        cmd = ["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-pthread", src, "-o", lib]
        if subprocess.call(cmd + [native], stderr=subprocess.DEVNULL): subprocess.check_call(cmd)
    return ctypes.CDLL(lib)


brain = None
PLANS = ("BUILD", "MAIN CHAIN", "FINISH", "CANCEL", "PUNISH", "HARASS", "DESPERATE", "SAVE PARTNER", "DOOMED")


def engine():
    global brain
    if brain is None:
        brain = load_brain()
        if not CLIMB: brain.set_param(63, ctypes.c_double(0))
    return brain


def to_cells(b):
    return [(b[c] >> (16 * x)) & 0xFFFF for c in range(6) for x in range(W)]


def from_cells(v):
    return tuple(sum(v[c * 6 + x] << (16 * x) for x in range(W)) for c in range(6))


def rules_place(b, pair, move, free=False):
    """-> board, chain (-1 = illegal or dead), score"""
    v, s = (ctypes.c_int * 36)(*to_cells(b)), ctypes.c_int()
    n = (engine().rules_place_free if free else engine().rules_place)(v, pair[0], pair[1], move[0], move[1], ctypes.byref(s))
    return from_cells(v), n, s.value


def rules_resolve(b):
    v, s = (ctypes.c_int * 36)(*to_cells(b)), ctypes.c_int()
    n = engine().rules_resolve(v, ctypes.byref(s))
    return from_cells(v), n, s.value


def rules_garbage(b, n, seed=0):
    """-> board, garbage still waiting (-1 = dead)"""
    v = (ctypes.c_int * 36)(*to_cells(b))
    left = engine().rules_garbage(v, n, ctypes.c_uint(seed & 0xFFFFFFFF))
    return from_cells(v), left


def decide(board, pairs, incoming=0, turns=0, foes=(), mate=None, samples=SAMPLES, threads=THREADS,
           ms=THINK_MS, seed=None, width=WIDTH, depth=DEPTH, early=True, ahead=(), clears=(False, False)):
    """Pick a move. foes and mate are (board, garbage waiting for them, my pieces until their chain ends
    [, their next pairs]). ahead = my pairs 4-6 if already known: both players get the same sequence.
    -> (x, rotation), plan name, (chain fired, garbage sent, garbage expected from building on)"""
    data = to_cells(board) + [c for p in pairs for c in p] + [incoming, turns]
    for o in (list(foes[:2]) + [None, None])[:2] + [mate]:
        seen = [c for p in (o[3] if o is not None and len(o) > 3 else ()) for c in p][:6]
        data += [0] * 45 if o is None else [1] + to_cells(o[0]) + [int(o[1]), int(o[2])] + seen + [-1] * (6 - len(seen))
    seen = [c for p in ahead for c in p][:6]
    data += seen + [-1] * (6 - len(seen)) + [int(c) for c in clears]
    seed = random.getrandbits(31) if seed is None else seed
    out = (ctypes.c_int * 10)()
    move = engine().decide((ctypes.c_int * len(data))(*data),
                           (ctypes.c_int * 7)(samples, threads, ms, seed, width, depth, int(early)), out)
    return (move % 8, move // 8), PLANS[out[0]], tuple(out[1:])


def points_per_garbage(elapsed):
    """70, then falling once a match passes 96 s (margin time)."""
    return 70 if elapsed < 96 else max(1, int(70 * 0.75 * 0.5 ** ((elapsed - 96) // 16)))


class Pieces:
    """The pairs one player has been shown, read from their "next" box. Both players get the same sequence,
    so an opponent who is ahead shows me my own future."""

    def __init__(self): self.seen, self.last = [], None

    def saw(self, now):
        """now = 4 colours: next pair, then the one after. Call only when the box is steady."""
        if now is None or None in now or GARBAGE in now or now == self.last: return
        pairs = [tuple(now[:2]), tuple(now[2:])]
        if self.last is not None and tuple(self.last[2:]) != pairs[0]: self.seen = [None]    # missed one, or not a "next" box
        self.seen = self.seen + pairs[1:] if self.last is not None and self.seen[-1:] != [None] else self.seen + pairs
        self.last = tuple(now)

    def coming(self):
        """The piece in play and the two after it, if they are known."""
        p = self.seen[-3:]
        return p if len(p) == 3 and None not in p else ()

    def ahead(self, other):
        n = len(self.seen)
        if n < 4 or None in self.seen or None in other.seen or other.seen[:n] != self.seen: return ()
        return other.seen[n:n + 3]


class Ahead:
    """Thinks about the next move while the current piece falls. The pair after the next two is still hidden, so there
    is one answer for each pair it can be. Only used if the board is as expected and nobody has attacked since."""

    def __init__(self): self.thread, self.halt, self.answers, self.board, self.pairs = None, False, {}, None, None

    def stop(self):
        if self.thread is not None:
            self.halt = True
            self.thread.join()
            self.thread = None

    def start(self, board, pairs, colours, foes, mate, clears):
        self.stop()
        self.halt, self.answers, self.board, self.pairs = False, {}, board, list(pairs)
        hidden = [(a, b) for a in colours for b in colours if a < b] + [(a, a) for a in colours]     # likeliest first

        def work():
            for h in hidden:
                if self.halt: return
                self.answers[h] = decide(board, self.pairs + [h], 0, 0, foes, mate, ms=AHEAD_MS, clears=clears)

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def take(self, board, pairs):
        self.stop()
        return self.answers.get(tuple(sorted(pairs[2]))) if (board, list(pairs[:2])) == (self.board, self.pairs) else None


def quiet(incoming, foes, mate):
    """No attack under way anywhere."""
    return not incoming and not any(o[1] or o[2] for o in list(foes) + ([mate] if mate else []))


class Match:
    """Who has fired what, and what is still falling on whom.
    Player 0 is me. Garbage is worked out from the boards, not read from the tray."""

    def __init__(self, now=0.0):
        self.start = now
        self.boards, self.busy, self.pending, self.last = {}, {}, {}, {}
        self.clear, self.next = {}, {}                    # all-clear bonus waiting; next pairs of the others
        self.foes, self.has_mate = 0, False

    def side(self, p): return "us" if p in (0, "mate") else "them"

    def players(self): return [0] + (["mate"] if self.has_mate else []) + list(range(1, self.foes + 1))

    def waiting(self, p): return sum(a for a, _ in self.pending.get(p, ()))

    def clears(self): return self.clear.get(0, False), self.clear.get(1, False)

    def fired(self, p, score, chain, now, after=None):
        if self.clear.pop(p, False): score += 2100
        if after is not None and not occupied(after): self.clear[p] = True
        g = score // points_per_garbage(now - self.start)
        end = now + chain * CHAIN_STEP
        self.busy[p] = end
        mine = self.pending.setdefault(p, [])
        while g and mine:
            a, land = mine[0]
            use = min(a, g)
            g -= use
            if use == a: mine.pop(0)
            else: mine[0] = (a - use, land)
        if g:
            for q in self.players():
                if self.side(q) != self.side(p): self.pending.setdefault(q, []).append((g, end))

    def seen(self, p, board, now):
        """A fresh reading of someone else's board. Two equal readings in a row = nothing is moving."""
        steady, self.last[p] = board == self.last.get(p), board
        if not steady: return
        after, chain, score = rules_resolve(board)
        if chain and now >= self.busy.get(p, 0): self.fired(p, score, chain, now, after)
        elif chain: self.busy[p] = now + chain * CHAIN_STEP
        self.boards[p] = after
        if not chain:                                     # their garbage lands soon after the attack ends
            self.pending[p] = [e for e in self.pending.get(p, ()) if now < e[1] + PIECE_TIME]

    def landed(self, now):
        """After every placement, garbage whose attack has ended drops (30 at most), chain or not."""
        room, keep = 30, []
        for a, land in self.pending.get(0, ()):
            use = min(a, room) if land <= now else 0
            room -= use
            if a > use: keep.append((a - use, land))
        self.pending[0] = keep

    def view(self, now):
        """-> incoming, turns, foes, mate: what decide() wants."""
        info = lambda p: (self.boards[p], self.waiting(p),
                          max(0, -int(-(self.busy.get(p, 0) - now) // PIECE_TIME)), self.next.get(p, ()))
        mine = self.pending.get(0, [])
        turns = max(0, int((min(l for _, l in mine) - now) / PIECE_TIME)) if mine else 0
        return (self.waiting(0), turns, [info(p) for p in range(1, self.foes + 1) if p in self.boards],
                info("mate") if "mate" in self.boards else None)


LAYOUTS = {
    "1v1": {"board": (339, 199, 831, 1094),
            "enemies": [(1552, 199, 2044, 1094)],
            # mirror image of my "next" box; not checked against a screenshot. Wrong readings are ignored.
            "enemy_next": [(1451, 311, 80, 74), (1451, 238, 80, 74),
                           (1395, 455, 62, 56), (1395, 395, 62, 56)],
            "next": [(932, 311, 80, 74), (932, 238, 80, 74),
                     (988, 455, 62, 56), (988, 395, 62, 56)]},
    # 2v2: add "enemies": [rect, rect] and "mate": rect once measured from a screenshot.
    # Rects are (left, top, right, bottom) of the 6x12 field with the game scaled to 2383 px wide.
    "4p": {"board": (177, 300, 647, 1151),
           "next": [(592, 163, 54, 50), (592, 107, 54, 50),
                    (522, 198, 36, 32), (522, 165, 36, 32)]},
}
ANGLES = np.linspace(0, 2 * np.pi, 24, endpoint=False)
RING = [(r * np.cos(t), r * np.sin(t)) for r in (0.30, 0.37) for t in ANGLES]


def hsv(pixel):
    b, g, r = (int(v) / 255 for v in pixel[:3])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return h * 360, s, v


class Screen:
    def __init__(self, width, height, sct=None, image=None):
        self.sct, self.image = sct, image
        self.gw = min(width, height * 16 / 9)
        self.k = self.gw / 2383
        self.ox = (width - self.gw) / 2
        self.oy = (height - self.gw * 9 / 16) / 2
        self.screen_size = width, height
        self.top, self.ky = self.oy, self.k                 # vertical position and scale: fit() measures them
        self.box = self.area(1060)
        self.layout = None
        self.points = {}
        self.shift = (0, 0)                                  # how far my board is shaken right now

    def area(self, width):
        return {"left": int(self.ox), "top": int(self.top),
                "width": int(width * self.k), "height": int(1200 * self.ky)}

    def grab(self, box=None):
        box = box or self.box
        if self.image is not None:
            sc = self.image.shape[1] / self.full_width
            self.img = self.image[int(box["top"] * sc):int((box["top"] + box["height"]) * sc),
                                  int(box["left"] * sc):int((box["left"] + box["width"]) * sc)]
        else:
            self.img = np.asarray(self.sct.grab(box))
        self.scale = self.img.shape[1] / box["width"]

    def fit(self):
        """Finds the game between the black bars, so it may sit off centre or be a little stretched."""
        width, height = self.screen_size
        self.grab({"left": 0, "top": 0, "width": width, "height": height})
        rows = np.where(self.img[:, int(self.img.shape[1] * 0.05), :3].max(-1) > 30)[0]
        self.top, self.ky = self.oy, self.k
        if len(rows):
            tall = (rows[-1] + 1 - rows[0]) / self.scale
            if 0.9 < tall / (self.gw * 9 / 16) < 1.2:
                self.top, self.ky = rows[0] / self.scale, tall / (2383 * 9 / 16)
        self.box = self.area(1060)
        self.points = {}
        self.grab()

    def others(self):
        """-> [enemy boards], partner board or None. Empty if this layout has no positions for them."""
        self.foe_next = None
        rects = self.layout.get("enemies", [])
        mate = self.layout.get("mate")
        if not rects and not mate: return [], None
        self.grab(self.area(2383))

        def read(q):                                         # each board shakes on its own; None = hidden
            dx, dy, score = self.locate(q)
            return self.board(q, (dx, dy)) if score >= 0.40 else None

        out = [read(q) for q in rects], read(mate) if mate else None
        if "enemy_next" in self.layout: self.foe_next = self.preview("enemy_next")
        self.grab()
        return out

    def pixel(self, x, y):
        h, w = self.img.shape[:2]
        return hsv(self.img[min(h - 1, int(y * self.ky * self.scale)), min(w - 1, int(x * self.k * self.scale))])

    def locate(self, rect):
        """Finds a shaken board by its frame: dark just inside, bright just outside.
        -> (dx, dy, score), score 0..1. No movement wins a tie."""
        l, t, r, b = rect
        h, w = self.img.shape[:2]
        fx, fy = self.k * self.scale, self.ky * self.scale

        def bright(x, y):
            x = np.clip((x * fx).astype(int), 0, w - 1)
            y = np.clip((y * fy).astype(int), 0, h - 1)
            return self.img[y, x, :3].max(-1) >= 115         # value 0.45

        rows = t + (b - t) * (np.arange(32) + 0.5) / 32
        cols = l + (r - l) * (np.arange(24) + 0.5) / 24

        def sides(dx, dy):
            y = rows[None, :] + dy
            return np.concatenate([~bright(l + 4 + dx, y) & bright(l - 5 + dx, y),
                                   ~bright(r - 4 + dx, y) & bright(r + 5 + dx, y)], 1).mean(1)

        def top(dx, dy):
            x = cols[None, :] + dx
            return (~bright(x, t + 4 + dy) & bright(x, t - 5 + dy)).mean(1)

        def best(offsets, scores):
            good = offsets[scores >= scores.max() - 1e-9]
            if 0 in good: return 0
            return int(good[np.argmin(np.abs(good - np.median(good)))])

        xs, ys = np.arange(-SHAKE_X, SHAKE_X + 1), np.arange(-SHAKE_Y, SHAKE_Y + 1)
        dx = best(xs, sides(xs[:, None], 0))
        dy = best(ys, top(dx, ys[:, None]))
        dx = best(xs, sides(xs[:, None], dy))
        d = np.array([[dx]]), np.array([[dy]])
        score = (2 * sides(*d)[0] + top(*d)[0]) / 3
        return dx, dy, float(score)

    def detect(self):
        """-> layout name, or None. Also sets self.shift. A match already found is held to a looser test."""
        if self.layout is None: self.fit()
        for name, lay in sorted(LAYOUTS.items(), key=lambda item: item[1] is not self.layout):
            dx, dy, score = self.locate(lay["board"])
            if score >= (0.40 if lay is self.layout else 0.55):
                self.layout, self.shift = lay, (dx, dy)
                return name
        return None                                          # keep the layout: play() decides when the match is over

    def settled_board(self):
        """My board once two readings in a row agree and the shaking has stopped.
        If it never settles, each cell takes what most readings said."""
        reads, last, start = [], None, time.time()
        while True:
            if self.detect():
                now = self.board(), self.shift
                if now == last: return now[0]
                last = now
                reads.append(now[0])
            if time.time() - start >= SETTLE_MAX: break
            time.sleep(0.025)
            self.grab()
        if not reads: return self.board()
        out = [0] * 6
        for x in range(W):
            for y in range(H):
                bit = 1 << (16 * x + y)
                votes = [next((c for c in range(6) if b[c] & bit), -1) for b in reads]
                c = max(set(votes), key=votes.count)
                if c < 0: break
                out[c] |= bit
        return tuple(out)

    def cells(self, rects, need=18, most=48):
        """Colour of every (centre x, centre y, width, height) in one pass; -1 = empty."""
        key = (tuple(rects), self.img.shape, self.scale)
        if key not in self.points:
            f = self.k * self.scale
            h, w = self.img.shape[:2]
            q, ring = np.array(rects, float), np.array(RING)
            xs = (q[:, :1] + ring[:, 0] * q[:, 2:3]) * f
            ys = (q[:, 1:2] + ring[:, 1] * q[:, 3:]) * self.ky * self.scale
            self.points[key] = np.minimum(h - 1, ys.astype(int)), np.minimum(w - 1, xs.astype(int))
        px = self.img[self.points[key]][..., :3] / 255
        b, g, r = px[..., 0], px[..., 1], px[..., 2]
        v = px.max(-1)
        d = v - px.min(-1)
        safe = np.where(d == 0, 1, d)
        s = d / np.where(v == 0, 1, v)
        rc, gc, bc = (v - r) / safe, (v - g) / safe, (v - b) / safe
        hue = np.where(r == v, bc - gc, np.where(g == v, 2 + rc - bc, 4 + gc - rc)) / 6 % 1.0 * 360
        lit = v >= 0.45
        ok = lit & (s >= 0.25)                  # low enough for the washed-out reds of a Mac's wide-colour screen
        votes = np.stack([(ok & m).sum(-1) for m in (
            (hue < 20) | (hue >= 330), (hue >= 20) & (hue < 70), (hue >= 75) & (hue < 170),
            (hue >= 190) & (hue < 250), (hue >= 250) & (hue < 320))])
        best = votes.argmax(0)
        grey = (lit & (s < 0.2) & (v > 0.6)).sum(-1) >= 24
        got = np.where(votes.max(0) >= need, best, np.where(grey, GARBAGE, -1))
        return np.where(votes.max(0) > most, -1, got).tolist()    # too solid: bare background, not a puyo

    def preview(self, name="next"):
        return tuple(None if c < 0 else c for c in self.cells(self.layout[name], need=10, most=36))

    def board(self, rect=None, shift=None):
        l, t, r, b = rect or self.layout["board"]
        dx, dy = shift or self.shift
        l, t, r, b = l + dx, t + dy, r + dx, b + dy
        cw, ch = (r - l) / W, (b - t) / H
        got = self.cells([(l + (x + .5) * cw, b - (y + .5) * ch, cw, ch) for x in range(W) for y in range(H)])
        out = [0] * 6
        for x in range(W):
            for y in range(H):
                c = got[x * H + y]
                if c < 0 or (x, y) == (2, 11): break       # the red X marks this cell; a puyo there ends the game anyway
                out[c] |= 1 << (16 * x + y)
        return tuple(out)


def check(path):
    from PIL import Image
    img = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1]
    h, w = img.shape[:2]
    screen = Screen(w, h, image=img)
    screen.full_width = w
    screen.grab()
    name = screen.detect()
    print("layout:", name)
    if not name: return
    names = ["red", "yellow", "green", "blue", "purple", "garbage"]
    print("next:", [names[c] if c is not None else "?" for c in screen.preview()])
    foes, mate = screen.others()
    if not foes: print("(no opponent positions known for this layout)")
    print("shake offset:", screen.shift)
    for title, board in [("you", screen.board())] + [("opponent", f) for f in foes] + [("partner", mate)]:
        if board is None: continue
        print(title)
        for y in range(H - 1, -1, -1):
            print("".join(next((names[c][0].upper() for c in range(6)
                  if board[c] >> (16 * x + y) & 1), ".") for x in range(W)))


def overlay():
    import AppKit as A
    from PyObjCTools import AppHelper
    from Quartz import CGShieldingWindowLevel
    app = A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyAccessory)
    screen = A.NSScreen.screens()[0].frame()
    rect = A.NSMakeRect((screen.size.width - 300) / 2, 6, 300, 28)
    win = A.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        rect, A.NSWindowStyleMaskBorderless | A.NSWindowStyleMaskNonactivatingPanel,
        A.NSBackingStoreBuffered, False)
    win.setLevel_(CGShieldingWindowLevel() + 1)
    win.setCollectionBehavior_(A.NSWindowCollectionBehaviorCanJoinAllSpaces
                               | A.NSWindowCollectionBehaviorFullScreenAuxiliary)
    win.setIgnoresMouseEvents_(True)
    win.setHidesOnDeactivate_(False)
    label = A.NSTextField.labelWithString_("")
    label.setFrame_(A.NSMakeRect(0, 0, 300, 28))
    label.setAlignment_(A.NSTextAlignmentCenter)
    label.setFont_(A.NSFont.boldSystemFontOfSize_(16))
    label.setTextColor_(A.NSColor.whiteColor())
    label.setDrawsBackground_(True)
    win.contentView().addSubview_(label)

    def show(text):
        color = (A.NSColor.systemGreenColor() if text.startswith("PLAYING") else
                 A.NSColor.systemOrangeColor() if text.startswith("WAITING") else
                 A.NSColor.systemRedColor())
        label.setBackgroundColor_(color)
        label.setStringValue_(text)
        win.orderFrontRegardless()

    # The overlay must never outlive the bot. os._exit and the default signal actions don't depend on
    # AppKit's event loop, and macOS removes the window as soon as the process is gone.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_DFL)
    parent = os.getppid()

    def listen():
        for line in sys.stdin:
            AppHelper.callAfter(show, line.strip())
        os._exit(0)                                     # the bot closed the pipe or died

    def watchdog():
        while os.getppid() == parent: time.sleep(0.5)
        os._exit(0)                                     # the bot is gone, even if the pipe stayed open

    for target in (listen, watchdog):
        threading.Thread(target=target, daemon=True).start()
    app.run()


CW, CCW = "cw", "ccw"
ROT_STEP = {CW: 1, CCW: -1}


def rotation_taps(r, rng, panic=0.0, taunt=False):
    if not DELAY: return [[], [CW], [CW, CW], [CCW]][r]     # fastest: fewest presses, no extra spins
    taps = []
    net = 0

    def add(name):
        nonlocal net
        taps.append(name)
        net = (net + ROT_STEP[name]) % 4

    def flail(count, twirl=False):
        d = CW if rng.random() < 0.5 else CCW
        for _ in range(count):
            add(d if twirl else (CW if rng.random() < 0.5 else CCW))

    if taunt:
        flail(rng.randint(*TAUNT_SPINS), twirl=True)
    elif panic > 0 and rng.random() < panic:
        flail(rng.randint(*PANIC_SPINS))

    delta = (r - net) % 4
    if delta == 1:
        if rng.random() < ROTATE_ALT_CHANCE:
            add(CCW); add(CCW); add(CCW)
        else:
            add(CW)
    elif delta == 2:
        if rng.random() < 0.5:
            add(CW); add(CW)
        else:
            add(CCW); add(CCW)
    elif delta == 3:
        if rng.random() < ROTATE_ALT_CHANCE:
            add(CW); add(CW); add(CW)
        else:
            add(CCW)
    return taps


def press(h, pos, name):
    """One key on the falling pair above columns of height h. pos = (x, row, rotation, a turn was blocked)."""
    def free(x, y, r):
        cx, cy = x + (0, 1, 0, -1)[r], y + (1, 0, -1, 0)[r]
        return y <= 12 and all(0 <= i < W and h[i] <= j for i, j in ((x, y), (cx, cy)))
    x, y, r, blocked = pos
    if name in ("left", "right"):
        n = x + (1 if name == "right" else -1)
        return (n, y, r, False) if free(n, y, r) else pos
    n = (r + ROT_STEP[name]) % 4
    if free(x, y, n): return x, y, n, False
    kx, ky = x - (0, 1, 0, -1)[n], y - (1, 0, -1, 0)[n]
    if free(kx, ky, n): return kx, ky, n, False                 # kicked off a wall or the floor
    if r % 2: return pos                                        # only an upright pair can quick turn
    if not blocked or y + (r == 0) > 12: return x, y, r, True
    return x, y + (1 if r == 0 else -1), (r + 2) % 4, False     # second press in a narrow gap: quick turn


START = (2, 11, 0, False)


def lands(h, keys):
    pos = START
    for name in keys: pos = press(h, pos, name)
    return pos[0], pos[2]


def climb_path(h, x, r, same=False):
    """Shortest keys that take the pair to column x, rotation r, over full columns. None if there are none."""
    goals = {(x, r)}
    if same: goals.add((x + (0, 1, 0, -1)[r], (r + 2) % 4))
    seen, queue = {START}, [(START, [])]
    for pos, keys in queue:
        if (pos[0], pos[2]) in goals and not pos[3]: return keys
        for name in ("left", "right", CW, CCW):
            n = press(h, pos, name)
            if n not in seen:
                seen.add(n)
                queue.append((n, keys + [name]))
    return None


class HumanInput:
    def __init__(self, kb, keys):
        self.kb, self.keys = kb, keys
        self.rng = random.Random()

    def sleep(self, lo, hi):
        wait = self.rng.uniform(lo, hi) * DELAY
        # the game misses shorter presses: never hold or space keys below the fastest x1 timing
        if (lo, hi) == HOLD: wait = max(wait, HOLD[0])
        elif (lo, hi) in (GAP_SHORT, GAP_LONG): wait = max(wait, GAP_SHORT[0])
        if wait: time.sleep(wait)

    def tap(self, name):
        k = self.keys[name]
        self.kb.press(k)
        self.sleep(*HOLD)
        self.kb.release(k)
        if self.rng.random() < LONG_GAP_CHANCE:
            self.sleep(*GAP_LONG)
        else:
            self.sleep(*GAP_SHORT)

    def react(self):
        self.sleep(*REACTION)

    def pre_drop(self):
        if self.rng.random() < PRE_DROP_LONG_CHANCE:
            self.sleep(*PRE_DROP_LONG)
        else:
            self.sleep(*PRE_DROP)

    def move_to(self, x, board, down_key=None, room=True):
        dx = x - 2
        if dx == 0:
            return False

        step = 1 if dx > 0 else -1
        fwd = "right" if step > 0 else "left"
        back = "left" if step > 0 else "right"
        steps = [fwd] * abs(dx)

        over_col = x + step
        overshoot = (
            DELAY and room and 1 <= x <= 4
            and self.rng.random() < OVERSHOOT_CHANCE
            and height(occupied(board), over_col) < 12
        )
        if overshoot:
            steps.extend((fwd, back))

        for i, name in enumerate(steps):
            last = i == len(steps) - 1
            if (last and down_key is not None
                    and self.rng.random() < CHORD_CHANCE):
                k = self.keys[name]
                self.kb.press(k)
                self.sleep(*HOLD)
                self.kb.press(down_key)
                self.sleep(*CHORD_OVERLAP)
                self.kb.release(k)
                return True
            self.tap(name)

        return False


class MoveLog:
    """One JSON line per move in logs/. "landed" says whether the last piece ended up where it was meant to."""

    def __init__(self, folder=None):
        folder = folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(folder, exist_ok=True)
        self.file = open(os.path.join(folder, time.strftime("%Y%m%d-%H%M%S") + ".jsonl"), "a")

    def write(self, board, expect, pair, move, plan, incoming, turns, foes, think_ms, total_ms):
        landed = None
        if expect:                                        # garbage may have fallen on top; row 13 is not visible
            want, got = expect["board"], board
            landed = all((want[c] & VISIBLE) == (got[c] & VISIBLE) for c in range(5))
        self.file.write(json.dumps({"time": round(time.time(), 3), "board": to_cells(board), "pair": pair,
                                    "move": move, "plan": plan, "incoming": incoming, "turns": turns, "foes": foes,
                                    "think_ms": round(think_ms), "total_ms": round(total_ms), "landed": landed}) + "\n")
        self.file.flush()
        return landed

    def close(self): self.file.close()


def keep_hidden(seen, expect):
    """The 13th row is off screen: a puyo we put there still counts while the column under it looks the same."""
    if not expect or expect["chain"] > 0: return seen
    old, top = expect["board"], 0
    for x in range(W):
        column = 0x0FFF << (16 * x)
        if height(occupied(seen), x) == 12 and all(a & column == b & column for a, b in zip(seen, old)):
            top |= 1 << (16 * x + 12)
    return tuple(c | (e & top) for c, e in zip(seen, old))


def save_frame(img, folder, n):
    """Debugging only (PUYO_FRAMES=1): the picture move n was decided from, half size."""
    import mss.tools
    small = np.ascontiguousarray(img[::2, ::2, 2::-1])
    os.makedirs(folder, exist_ok=True)
    threading.Thread(target=mss.tools.to_png, args=(small.tobytes(), (small.shape[1], small.shape[0])),
                     kwargs={"output": os.path.join(folder, f"{n:03}.png")}).start()


def settings():
    """Written into every game log, so it says which version played."""
    import hashlib
    here, sums = os.path.dirname(os.path.abspath(__file__)), {}
    for name in ("puyobot.py", "brain.cpp", "matchlog.py"):
        with open(os.path.join(here, name), "rb") as f: sums[name] = hashlib.sha256(f.read()).hexdigest()[:12]
    return {"code": sums, "THINK_MS": THINK_MS, "SAMPLES": SAMPLES, "WIDTH": WIDTH, "DEPTH": DEPTH,
            "AHEAD_MS": AHEAD_MS, "THREADS": THREADS, "DELAY": DELAY}


def play():
    import matchlog
    import mss
    from pynput import keyboard
    decide(EMPTY, [(0, 1)] * 3)
    match, log, watched, expect = Match(time.time()), MoveLog(), 0.0, None
    me, them, foe_last, ponder = Pieces(), Pieces(), None, Ahead()
    sct = mss.mss()
    frames, shots = os.path.splitext(log.file.name)[0] + "-frames", 0
    mon = sct.monitors[1]
    screen = Screen(mon["width"], mon["height"], sct=sct)
    recorder = matchlog.Recorder(sys.modules[__name__], settings)
    kb = keyboard.Controller()
    key = {k: getattr(keyboard.Key, v, v) for k, v in KEYS.items()}
    human = HumanInput(kb, key)
    state = {"on": False, "quit": False}
    hud = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--overlay"],
                           stdin=subprocess.PIPE, text=True)
    shown = [None]

    def status(text):
        text = f"{text} - x{DELAY:g}"
        if text != shown[0] and hud.poll() is None:
            shown[0] = text
            try:
                hud.stdin.write(text + "\n")
                hud.stdin.flush()
            except OSError: pass                        # the overlay died; keep playing

    def hotkey(k):
        global DELAY
        if k in (keyboard.Key.f6, keyboard.Key.f7):
            step = DELAY_STEP if k == keyboard.Key.f7 else -DELAY_STEP
            DELAY = min(2.0, max(0.0, DELAY + step))
            print(f"Delay x{DELAY:g}")
        if k == keyboard.Key.f8:
            state["on"] = not state["on"]
            sound = "Glass" if state["on"] else "Basso"
            os.system(f"afplay /System/Library/Sounds/{sound}.aiff &")
            recorder.note("bot_on" if state["on"] else "bot_off")
        for name, result in (("f1", "win"), ("f2", "loss"), ("f3", "cancelled")):
            if k == getattr(keyboard.Key, name): recorder.correct(result)
        if k == keyboard.Key.f9:                        # not Esc: this listener hears every app, not just the terminal
            state["quit"] = True

    keyboard.Listener(on_press=hotkey).start()
    print("Open the game, then press F8 before the round starts. F6 / F7 = less / more delay. F9 or Ctrl+C quits.\n"
          "Games are logged to logs/games/. Wrong result on the last one? F1 = won, F2 = lost, F3 = cancelled.")

    def stop_signal(number, _): sys.exit(f"Stopped by {signal.Signals(number).name}")

    for name in ("SIGTERM", "SIGHUP"):                  # closing the terminal or VS Code: still clean up
        if hasattr(signal, name): signal.signal(getattr(signal, name), stop_signal)
    stable, changed, last, found = None, False, None, 0.0
    try:
        while not state["quit"]:
            if not state["on"]:
                status("PAUSED - press F8")
                expect = None
                kb.release(key["down"])
                stable, changed, last = None, False, None
                time.sleep(0.05); continue
            screen.grab()
            if screen.detect():
                found = time.time()
            elif time.time() - found < LOST_GRACE:          # flash or cut-in: wait, forget nothing
                kb.release(key["down"])
                time.sleep(0.008); continue
            else:
                screen.layout, screen.shift = None, (0, 0)
                status("WAITING for a match")
                kb.release(key["down"])
                stable, changed, last = None, False, None
                match, expect = Match(time.time()), None
                me, them, foe_last = Pieces(), Pieces(), None
                time.sleep(0.1); continue
            if not (shown[0] or "").startswith("PLAYING"):
                status("PLAYING")
            t = time.time()
            if t - watched >= WATCH_EVERY:
                watched = t
                foes, mate = screen.others()
                match.foes, match.has_mate = len(foes), mate is not None
                for i, b in enumerate(foes):
                    if b is not None: match.seen(i + 1, b, t)
                if len(foes) == 1:
                    if screen.foe_next == foe_last: them.saw(foe_last)
                    foe_last = screen.foe_next
                    match.next[1] = them.coming()
                if mate is not None: match.seen("mate", mate, t)
            now = screen.preview()
            same, last = now == last, now
            if stable is not None and now != stable:
                if not changed: changed, since = True, time.time()
                kb.release(key["down"])
            if not same or None in now or GARBAGE in now:
                time.sleep(0.008); continue
            # a new piece moves the second pair up into "next"; anything else is the box still sliding
            if changed and now[:2] != stable[2:] and time.time() - since < 0.3:
                time.sleep(0.008); continue
            if not me.seen: me.saw(now)
            if changed:
                pair, nxt = stable[:2], now[:2]
                t = time.time()
                mine = keep_hidden(screen.settled_board(), expect)
                if os.environ.get("PUYO_FRAMES") and shots < 60:
                    save_frame(screen.img, frames, shots)
                    shots += 1
                if expect: match.landed(expect["at"] + max(0, expect["chain"]) * CHAIN_STEP)
                incoming, turns, foes, mate = match.view(t)
                me.saw(now)
                pairs, calm = [tuple(pair), tuple(nxt), tuple(now[2:])], quiet(incoming, foes, mate)
                known = ponder.take(mine, pairs)
                move, plan, (chain, sent, *_) = known if known and calm else decide(
                    mine, pairs, incoming, turns, foes, mate, ahead=me.ahead(them), clears=match.clears())
                x, r = move
                ms = 1000 * (time.time() - t)
                defend = plan in ("CANCEL", "DESPERATE", "SAVE PARTNER", "DOOMED")
                status(f"PLAYING - {plan} {chain or ''} - {ms:.0f} ms")

                after, chain, score = rules_place(mine, pair, move)
                colours = sorted({c for p in me.seen if p for c in p})
                if AHEAD_MS and calm and chain == 0 and len(colours) == 4:
                    ponder.start(after, pairs[1:], colours, foes, mate, match.clears())
                human.react()
                taunt = plan == "FINISH" and human.rng.random() < TAUNT_CHANCE
                panic = PANIC_CHANCE * (PANIC_DANGER_MULT if defend else 1.0)
                taps = rotation_taps(r, human.rng, panic, taunt)
                tops = [height(occupied(mine), i) for i in range(W)]
                side = ["right" if x > 2 else "left"] * abs(x - 2)
                climb = climb_path(tops, x, r, pair[0] == pair[1]) if lands(tops, taps + side) != (x, r) else None
                if climb is not None:                           # the plain keys would get stuck: exact keys instead
                    pos = START
                    for name in climb:
                        human.tap(name)
                        turned, pos = pos[3], press(tops, pos, name)
                        if turned and name in ROT_STEP: time.sleep(QUICK_TURN)
                    down_started = False
                else:
                    for name in taps:
                        human.tap(name)
                    there_and_back = side + (["right", "left"] if x > 2 else ["left", "right"])
                    down_started = human.move_to(x, mine, key["down"], lands(tops, taps + there_and_back) == (x, r))
                if not down_started:
                    human.pre_drop()
                    kb.press(key["down"])

                done = time.time()
                if chain > 0: match.fired(0, score, chain, done, after)
                total = 1000 * (done - t)
                landed = log.write(mine, expect, pair, move, plan, incoming, turns, len(foes), ms, total)
                recorder.decision({"plan": plan, "move": move, "pair": matchlog.letters(pair), "incoming": incoming,
                                   "turns": turns, "think_ms": round(ms), "total_ms": round(total), "landed": landed})
                expect = {"board": after, "chain": chain, "at": done}
                changed = False
            stable = now
            time.sleep(0.008)
        print("Stopped: F9 was pressed.")
    except KeyboardInterrupt:
        print("Stopped: Ctrl+C.")
    finally:
        hud.kill()                                      # first, so nothing below can leave it on screen
        hud.wait()
        ponder.stop()
        kb.release(key["down"])
        log.close()
        recorder.close()


def selftest():
    """Run this first after pasting the files: compiles the engine, checks the rules and plays a short game."""
    import hashlib
    here, bad = os.path.dirname(os.path.abspath(__file__)), 0

    def report(name, ok, note=""):
        nonlocal bad
        bad += not ok
        print(("ok    " if ok else "FAIL  ") + name + (f"  ({note})" if note else ""))

    for name in ("brain.cpp", "puyobot.py"):                # ignores line endings and spaces at line ends
        text = open(os.path.join(here, name), encoding="utf-8").read()
        clean = "\n".join(l.rstrip() for l in text.split("\n")).strip()
        print(f"      {name}: checksum {hashlib.sha256(clean.encode()).hexdigest()[:12]}  <- compare with README.md")
        report(name + " is plain text", clean.isascii())
    try: engine()
    except Exception as e: return report("engine compiles", False, repr(e))
    report("engine compiles", True)

    def board(rows):                                        # top row first, "." empty, 0-4 colours, 5 garbage
        b = [0] * 6
        for y, row in enumerate(reversed(rows)):
            for x, c in enumerate(row):
                if c != ".": b[int(c)] |= 1 << (16 * x + y)
        return tuple(b)

    b, chain, score = rules_place(board(["000..."]), (0, 1), (3, 0))
    report("four in a row pop for 40 points", (chain, score) == (1, 40) and bits(occupied(b)) == 1)
    b, chain, score = rules_place(board(["1.....", "0.....", "0.....", "0111.."]), (0, 2), (1, 1))
    report("a two-link chain resolves", chain == 2, f"chain {chain}, {score} points")
    b, left = rules_garbage(EMPTY, 40)
    report("30 garbage at most per drop", bits(occupied(b)) == 30 and left == 10)
    rng, b, best, times = random.Random(3), EMPTY, 0, []
    q = [(rng.randrange(4), rng.randrange(4)) for _ in range(60)]
    for n in range(45):
        t = time.time()
        move, plan, _ = decide(b, q[n:n + 3], seed=n)
        times.append(1000 * (time.time() - t))
        b, chain, _ = rules_place(b, q[n], move)
        best = max(best, chain)
        if chain < 0 or chain >= 6: break
    report("builds a chain of 8 or more alone", best >= 8, f"{best} links")
    t = time.time()
    for n in range(10): decide(b, q[n:n + 3], foes=[(b, 0, 0, q[n:n + 3])], seed=n)
    slow = max(sorted(times)[int(len(times) * .95)], 100 * (time.time() - t))
    report("thinks within 200 ms", slow <= 200, f"{slow:.0f} ms, {THREADS} threads")
    print("All good." if not bad else f"{bad} problem(s). Paste the files again, then compare the checksums.")
    return bad


if __name__ == "__main__":
    faulthandler.enable()                               # a crash inside brain.cpp now says where it happened
    if "--selftest" in sys.argv: sys.exit(selftest())
    elif "--overlay" in sys.argv: overlay()
    elif "--check" in sys.argv: check(sys.argv[-1])
    elif "--sim" in sys.argv: print("The simulator moved: python arena.py --solo")
    else: play()