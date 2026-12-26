#!/usr/bin/env python3
"""Reads the game from the screen: finds the boards, tells what is in every cell and in the "next" boxes.
Knows nothing about keys or strategy. `python screen.py picture.png` shows what it sees in a screenshot."""
import colorsys, sys, time
import numpy as np

W, H, GARBAGE = 6, 12, 5
# Distances are in layout units: the game scaled to 2383 px wide.
SHAKE_X, SHAKE_Y = 60, 40   # how far a board may jump and still be found
SETTLE_MAX = 0.25           # longest wait for my board to hold still before reading it


# One entry per screen design. Boards from left to right: the 6x12 field as (left, top, right, bottom), its walls (where
# the picture turns from bright to dark), and its "next" box as (centre x, centre y, width, height): axis and other puyo of
# the next pair, then of the pair after it. Same team number = partners.
LAYOUTS = {
    "1v1": {"boards": [(339, 199, 831, 1094), (1552, 199, 2044, 1094)],
            "walls": [(338, 834.6), (1548.6, 2045.2)],
            "next": [[(932, 311, 80, 74), (932, 238, 80, 74), (988, 455, 62, 56), (988, 395, 62, 56)],
                     [(1451, 311, 80, 74), (1451, 238, 80, 74), (1395, 455, 62, 56), (1395, 395, 62, 56)]],
            "teams": (0, 1), "areas": [(0, 1060), (1323, 2383)]},
    "4p": {"boards": [(177, 300, 647, 1151), (696, 300, 1166, 1151), (1218, 300, 1688, 1151), (1737, 300, 2207, 1151)],
           "walls": [(177, 648.5), (695, 1166.5), (1216.5, 1688), (1734.5, 2206)],
           "next": [[(592 + d, 163, 54, 50), (592 + d, 107, 54, 50), (522 + d, 198, 36, 32), (522 + d, 165, 36, 32)]
                    for d in (0, 519, 1041, 1560)],
           "teams": (0, 0, 1, 1), "areas": [(0, 1060), (519, 1579), (1041, 2101), (1560, 2383)]},
}


def seat(name, i):
    """The layout as seen by the player on board i."""
    lay = LAYOUTS[name]
    teams, boards = lay["teams"], lay["boards"]
    foes = [j for j, t in enumerate(teams) if t != teams[i]]
    mates = [j for j, t in enumerate(teams) if t == teams[i] and j != i]
    return {"name": name, "side": i, "board": boards[i], "next": lay["next"][i], "area": lay["areas"][i],
            "enemies": [boards[j] for j in foes], "mate": boards[mates[0]] if mates else None,
            "enemy_next": lay["next"][foes[0]] if len(foes) == 1 else None}


SEATS = {name: [seat(name, i) for i in range(len(lay["boards"]))] for name, lay in LAYOUTS.items()}
ANGLES = np.linspace(0, 2 * np.pi, 24, endpoint=False)
RING = [(r * np.cos(t), r * np.sin(t)) for r in (0.30, 0.37) for t in ANGLES]


def hsv(pixel):
    b, g, r = (int(v) / 255 for v in pixel[:3])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return h * 360, s, v


class Screen:
    """Positions are in layout units. A unit is k x ky points of the screen; the game starts at (ox, top)."""

    def __init__(self, width, height, sct=None, image=None):
        self.sct, self.image = sct, image
        self.monitors, self.monitor = [m for m in getattr(sct, "monitors", [])[1:]], 0
        self.size(width, height)
        self.layout, self.side, self.side_sure, self.votes, self.two, self.locked = None, {}, False, {}, False, False      # see vote()
        self.points, self.at, self.name, self.whole = {}, (0.0, 0.0), None, None
        self.shift, self.score = (0, 0), 0.0                 # how far my board is shaken right now; how clearly it is seen
        self.looks, self.sure, self.known, self.fitted, self.off = [], False, False, 0.0, 0.0      # see fit() and detect()

    def size(self, width, height, left=0, top=0):
        """A new monitor: until the boards are found, guess that the game fills it."""
        self.screen_size, self.corner = (width, height), (left, top)
        gw = min(width, height * 16 / 9)
        self.k = self.ky = gw / 2383
        self.ox, self.top = (width - gw) / 2, (height - gw * 9 / 16) / 2
        self.box = self.area()

    def area(self, start=0, end=1060):
        """The part of the screen from start to end, all the way down to below the boards."""
        w, h = self.screen_size
        l, t = max(0, int(self.ox + start * self.k)), max(0, int(self.top))
        return {"left": l, "top": t, "width": min(w - l, int((end - start) * self.k)), "height": min(h - t, int(1200 * self.ky))}

    def grab(self, box=None):
        box = box or self.box
        if self.image is not None:
            sc = self.image.shape[1] / self.screen_size[0]
            self.img = self.image[int(box["top"] * sc):int((box["top"] + box["height"]) * sc),
                                  int(box["left"] * sc):int((box["left"] + box["width"]) * sc)]
        else:
            self.img = np.asarray(self.sct.grab({**box, "left": box["left"] + self.corner[0], "top": box["top"] + self.corner[1]}))
        self.scale, self.view = self.img.shape[1] / box["width"], box
        self.at = (self.ox - box["left"]) * self.scale, (self.top - box["top"]) * self.scale      # unit (0, 0) in the picture
        self.whole = None

    def grab_all(self): self.grab(self.area(0, 2383))

    def crop(self):
        """After grab_all(): go on with my part of that picture instead of taking another one."""
        whole, box, s = (self.img, self.view, self.at), self.box, self.scale
        x, y = round((box["left"] - self.view["left"]) * s), round((box["top"] - self.view["top"]) * s)
        self.img, self.view = self.img[y:y + round(box["height"] * s), x:x + round(box["width"] * s)], box
        self.at = (self.ox - box["left"]) * s, (self.top - box["top"]) * s
        self.whole = whole

    def px(self, x, y): return x * self.k * self.scale + self.at[0], y * self.ky * self.scale + self.at[1]

    def find(self):
        """Looks for the boards anywhere in a picture of the whole screen: tall walls, dark on the inside and bright on the
        outside, spaced like one of the layouts. The best few guesses are then checked against the whole outline of every board.
        -> (layout name, k, ox, [(ky, top, how well it fits) per board that does fit]) or None. All in points."""
        h, w = self.img.shape[:2]
        gap, step = max(1, w // 1200), max(1, h // 500)
        n, bright = 2 * gap + 1, self.img[::step, :, :3].max(-1) >= 115
        reach, spots = [], []
        for wall in (~bright[:, 2 * gap:] & bright[:, :-2 * gap], bright[:, 2 * gap:] & ~bright[:, :-2 * gap]):    # left, right
            run = np.cumsum(np.where(wall, np.float32(1), np.float32(-0.7)), 0)
            tall = np.zeros(w, np.float32)                   # per column: the longest wall standing there
            tall[gap:w - gap] = (run - np.minimum(0, np.minimum.accumulate(run, 0))).max(0)
            reach.append(np.lib.stride_tricks.sliding_window_view(np.pad(tall, n), 2 * n + 1).max(-1))
            top = np.where((tall == reach[-1]) & (tall >= 0.08 * len(bright)))[0]
            keep = []
            for x in top[np.argsort(-tall[top], kind="stable")]:
                if len(keep) == 40: break
                if all(abs(x - y) > n for y in keep):
                    lo = max(0, x - n)
                    keep.append(lo + float(np.where(tall[lo:x + n + 1] >= 0.9 * tall[x])[0].mean()) + 0.5)
            spots.append(np.array(keep))
        guesses = []
        left, right = np.meshgrid(*spots, indexing="ij")
        for name, lay in LAYOUTS.items():
            tall = lay["boards"][0][3] - lay["boards"][0][1]
            for a, b in lay["walls"]:                        # say these two walls are this board: do the others fit?
                k = (right - left) / (b - a)
                ox = left - a * k
                ok = (k * 2383 >= 0.25 * w) & (ox >= -0.01 * w) & (ox + 2383 * k <= 1.01 * w) & (0.75 * tall * k <= h)
                k, ox = k[ok], ox[ok]
                if not len(k): continue
                seen = sum(np.minimum(1, reach[i][np.clip((x * k + ox).astype(int), 0, w - 1)] * step / (tall * k))
                           for pair in lay["walls"] for i, x in enumerate(pair)) / (2 * len(lay["walls"]))
                seen = np.where(seen < 0.3, 0, seen + 0.5 * k * 2383 / w)       # window edges and stripes make small ones
                for i in np.argsort(-seen, kind="stable")[:3]:
                    if seen[i]: guesses.append((float(seen[i]), name, float(k[i]), float(ox[i])))
        best, tried = None, []
        for seen, name, k, ox in sorted(guesses, reverse=True):
            near = []                                        # all walls together measure more exactly than two
            for pair in LAYOUTS[name]["walls"]:
                for i, x in enumerate(pair):
                    y = spots[i][np.abs(spots[i] - (x * k + ox)).argmin()]
                    if abs(y - x * k - ox) <= max(n, 6 * k): near.append((x, y))
            if len(near) >= 3: k, ox = np.polyfit(*np.array(near).T, 1)
            k, ox = float(k) / self.scale, float(ox) / self.scale
            if any(name == t[0] and abs(k - t[1]) < 0.004 * k and abs(ox - t[2]) < 6 * k for t in tried): continue
            if len(tried) == 6: break
            tried.append((name, k, ox))
            fits = [self.frame(rect, k, ox) for rect in LAYOUTS[name]["boards"]]
            fits = [(ky, top, good * max(0.3, 1 - 2 * abs(ky / k - 1))) for ky, top, good in fits
                    if good >= 0.6 and 0.75 < ky / k < 1.35 and top > -20 * k]
            worth = sum(f[2] for f in fits) + 2383 * k * self.scale / w
            # More boards beat a better fit, as any board alone can look like one of another layout. Then the bigger one.
            if fits and (best is None or worth > best[0]): best = worth, (name, k, ox, fits)
        return best and best[1]

    def frame(self, rect, k=None, ox=None):
        """Measures one board in a picture of the whole screen by the lines on its left and right: dark inside,
        bright outside. -> (vertical scale, top of the game, how well it fits). Needs no black bars."""
        k, ox = k or self.k, self.ox if ox is None else ox
        l, t, r, b = rect
        h, w = self.img.shape[:2]
        best = 0.0, 0, 1
        for dx in range(-12, 13, 2):
            bright = lambda x: self.img[:, min(w - 1, max(0, int((ox + (x + dx) * k) * self.scale))), :3].max(-1) >= 115
            sides = (~bright(l + 4) & bright(l - 5)).astype(int) + (~bright(r - 4) & bright(r + 5))
            total = np.concatenate([[0], np.cumsum(np.choose(sides, (-2.0, 0.2, 1.0)))])
            end = int(np.argmax(total - np.minimum.accumulate(total)))      # the stretch of rows that fits best
            start = int(np.argmin(total[:end + 1]))
            if total[end] - total[start] > best[0]: best = float(total[end] - total[start]), start, end
        good, start, end = best
        ky = (end - start) / (b - t + 2) / self.scale
        return ky, start / self.scale - (t - 2) * ky, good / max(1, end - start)

    def fit(self):
        """Measures where the game is and how much it is stretched. One look can be wrong (a fade, a cut-in), so all
        looks are kept and the measurement most of them agree on wins; "sure" once two agree."""
        before, self.fitted = (self.k, self.ox, self.top, self.ky), time.time()
        if len(self.monitors) > 1 and not self.looks:        # not here: try the next monitor
            m = self.monitors[self.monitor % len(self.monitors)]
            self.monitor += 1
            self.size(m["width"], m["height"], m.get("left", 0), m.get("top", 0))
        width, height = self.screen_size
        self.grab({"left": 0, "top": 0, "width": width, "height": height})
        found = self.find()
        if found: self.looks += [(*fit, found[1], found[2]) for fit in found[3]]
        self.looks = self.looks[-12:]
        near = lambda a: [b for b in self.looks if abs(a[0] - b[0]) < 0.012 * a[3] and abs(a[1] - b[1]) < 12 * a[3]
                          and abs(a[3] - b[3]) < 0.006 * a[3] and abs(a[4] - b[4]) < 8 * a[3]]
        if self.looks:
            group = max(map(near, self.looks), key=lambda g: sum(b[2] for b in g))
            self.ky, self.top, _, self.k, self.ox = (float(np.median([b[i] for b in group])) for i in range(5))
            self.top = max(0.0, self.top)
            self.sure = self.known = len(group) >= 2
        elif not self.known:                                 # no board in sight: go by the black bars
            self.size(width, height, *self.corner)
            rows = np.where(self.img[:, int(self.img.shape[1] * 0.05), :3].max(-1) > 30)[0]
            if len(rows):
                tall = (rows[-1] + 1 - rows[0]) / self.scale
                if 0.9 < tall / (2383 * self.k * 9 / 16) < 1.2:
                    self.top, self.ky = rows[0] / self.scale, tall / (2383 * 9 / 16)
        if (self.k, self.ox, self.top, self.ky) != before: self.points = {}
        self.off = 0.0
        self.box = self.area(*(self.layout["area"] if self.layout else (0, 1060)))
        self.grab()

    def follow(self, other):
        """Takes over what another reader has measured, so that the logger never disagrees with the bot."""
        if not other.known: return False
        here = lambda s: (s.k, s.ox, s.top, s.ky, s.screen_size, s.corner, s.side.get("1v1"), s.side.get("4p"))
        if here(self) != here(other):
            self.k, self.ox, self.top, self.ky, self.screen_size, self.corner = here(other)[:6]
            self.side, self.points, self.layout = dict(other.side), {}, None
        self.known, self.sure, self.looks, self.off = True, True, list(other.looks), 0.0
        return True

    def sit(self, name, side=None):
        """Use this layout, with me on this board (default: where I was last time, or the left one)."""
        if side is not None: self.side[name] = side
        self.layout = SEATS[name][self.side.get(name, 0)]
        self.box = self.area(*self.layout["area"])

    def others(self):
        """-> [enemy boards], partner board or None. A hidden board is None too."""
        self.foe_next, mate = None, self.layout["mate"]
        if self.whole: (self.img, self.view, self.at), self.whole = self.whole, None      # just taken, see crop()
        else: self.grab_all()

        def read(q):                                         # each board shakes on its own; None = hidden
            dx, dy, score = self.locate(q)
            return self.board(q, (dx, dy)) if score >= 0.40 else None

        out = [read(q) for q in self.layout["enemies"]], read(mate) if mate else None
        if self.layout["enemy_next"]: self.foe_next = self.preview("enemy_next")
        if not self.side_sure or time.time() - self.voted > 1: self.vote()
        self.crop()
        return out

    voted = 0.0

    def marks(self):
        """In a picture of the whole game: the landing dots on every board, None where a board is hidden."""
        out = []
        for q in LAYOUTS[self.layout["name"]]["boards"]:
            dx, dy, score = self.locate(q)
            if score < 0.40: out.append(None); continue
            sure, _ = self.raw(q, (dx, dy))
            tops = [max((y + 1 for y in range(H) if sure[x * H + y] >= 0 and sure[x * H + max(0, y - 1)] >= 0), default=0)
                    for x in range(W)]
            air = [x for x in range(W) if tops[x] and -1 in sure[x * H:x * H + tops[x]]]     # a falling pair is above it
            for x in air: tops[x] = sure[x * H:x * H + H].index(-1)
            dots = {p: c for p, c in self.dots(tops, q, (dx, dy)).items() if sure[p[0] * H + p[1]] < 0}
            xs = sorted(x for x, _ in dots)
            out.append(dots if len(dots) == 2 and xs[1] - xs[0] <= 1 and all(y == tops[x] or xs[0] == xs[1] for x, y in dots) else {})
        return out

    def spawned(self):
        """The pair that has just appeared on my board and was not moved yet, read from its landing dots, or None."""
        sure, _ = self.raw()
        top = next((y for y in range(H) if sure[2 * H + y] < 0), H)
        if top > 9: return None
        tops = [top if x == 2 else H for x in range(W)]
        dots = self.dots(tops)
        return (dots[2, top], dots[2, top + 1]) if len(dots) == 2 and sure[2 * H + top + 1] < 0 else None

    def falling(self, marks):
        """The columns of the falling pair on every board: (2,) or (2, 3); None = not seen."""
        out = []
        for q, dots in zip(LAYOUTS[self.layout["name"]]["boards"], marks):
            if not dots and dots is not None:                # no dots: a few puyos with nothing under them
                _, maybe = self.raw(q, self.locate(q)[:2])
                dots = [(x, y) for x in range(W) for y in range(1, H)
                        if maybe[x * H + y] >= 0 and -1 in maybe[x * H:x * H + y]]
            xs = tuple(sorted({x for x, _ in dots or ()}))
            out.append(xs if len(dots or ()) <= 3 and (len(xs) == 1 or len(xs) == 2 and xs[1] - xs[0] == 1) else None)
        return out

    def seen(self):
        """Everything needed to read this picture again later."""
        return {"layout": self.layout and self.layout["name"], "side": self.layout and self.layout["side"],
                "k": round(self.k, 5), "ky": round(self.ky, 5), "scale": round(self.scale, 4),
                "at": [round(v, 2) for v in self.at], "shift": list(self.shift), "score": round(self.score, 2)}

    def vote(self):
        """The game marks where a pair will land, but only for the player whose keys move it. So the board with the dots
        is mine, provided that a pair without dots is falling on another one. Three looks in a row must say so.
        Dots on two boards = two people at one screen: only the keys can tell."""
        self.voted, name = time.time(), self.layout["name"]
        dots = self.marks()
        dotted = [i for i, d in enumerate(dots) if d]
        self.two = self.two or len(dotted) > 1
        if self.locked or self.two or not dotted: return
        if not any(xs and not d for xs, d in zip(self.falling(dots), dots)): return
        i, pair = dotted[0], tuple(sorted(dots[dotted[0]].values()))
        look = i if self.side_sure else (i, pair)            # sparks can look like dots, but not for long
        self.votes = {look: self.votes.get(look, 0) + 1}
        if self.votes[look] >= (6 if self.side_sure else 3):
            self.side_sure = True
            if i != self.layout["side"]: self.sit(name, i)

    def pixel(self, x, y):
        h, w = self.img.shape[:2]
        x, y = self.px(x, y)
        return hsv(self.img[min(h - 1, int(y)), min(w - 1, int(x))])

    def locate(self, rect):
        """Finds a shaken board by its frame: dark just inside, bright just outside.
        -> (dx, dy, score), score 0..1. No movement wins a tie."""
        l, t, r, b = rect
        h, w = self.img.shape[:2]
        def bright(x, y):
            x, y = self.px(x, y)
            x, y = np.clip(x.astype(int), 0, w - 1), np.clip(y.astype(int), 0, h - 1)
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
        if abs(self.off) > 12: self.looks, self.sure = [], False      # always off the same way: measured wrong
        fresh = self.layout is None
        if fresh and not self.known or not self.sure and time.time() - self.fitted > 1: self.fit()
        if fresh: self.grab_all()
        here = [] if fresh else [self.layout]
        for lay in here + [SEATS[n][self.side.get(n, 0)] for n in LAYOUTS if fresh or n != self.layout["name"]]:
            dx, dy, score = self.locate(lay["board"])
            if score >= (0.40 if lay is self.layout else 0.55):
                if lay["name"] != self.name: self.side_sure, self.votes, self.two = self.locked, {}, False
                self.name = lay["name"]
                self.shift, self.score = (dx, dy), score
                if fresh or lay is not self.layout:
                    self.sit(lay["name"])
                    self.grab()
                self.off += (dy - self.off) / 60
                return lay["name"]
        if fresh and time.time() - self.fitted > 1: self.looks, self.sure = [], False     # the window may have moved
        return None                                          # keep the layout: play() decides when the match is over

    def settled(self, last=None):
        """My cells (see raw) once two readings in a row agree and the shaking has stopped. last = (cells, shift) of the look before.
        If it never settles, each cell takes what most readings said."""
        reads, start = [], time.time()
        while True:
            if self.detect():
                raw = self.raw()
                now = raw[0], self.shift
                if now == last: return raw
                last = now
                reads.append(raw)
            if time.time() - start >= SETTLE_MAX: break
            time.sleep(0.015)
            self.grab()
        if not reads: return self.raw()
        vote = lambda k: [max(set(v), key=v.count) for v in zip(*(r[k] for r in reads))]
        return vote(0), vote(1)

    def rests(self, want):
        """Are these puyos ({(column, row): colour}) really there, not just their dots? One of the two may be unreadable."""
        l, t, r, b = self.layout["board"]
        (dx, dy), cw, ch = self.shift, (r - l) / W, (b - t) / H
        got = self.cells([(l + dx + (x + .5) * cw, b + dy - (y + .5) * ch, cw, ch) for x, y in want])
        return any(g == c for g, c in zip(got, want.values())) and all(g in (c, -1) for g, c in zip(got, want.values()))

    def dots(self, tops, rect=None, shift=None):
        """The two small dots that show where the falling pair will land: {(column, row): colour}."""
        l, t, r, b = rect or self.layout["board"]
        dx, dy = shift or self.shift
        l, r, t, b = l + dx, r + dx, t + dy, b + dy
        cw, ch, f = (r - l) / W, (b - t) / H, self.k * self.scale
        h, w = self.img.shape[:2]
        found = {}
        for x in range(W):
            for y in range(tops[x], min(tops[x] + 2, H)):
                if (x, y) == (2, 11): continue
                cx, cy = (int(v) for v in self.px(l + (x + .5) * cw, b - (y + .5) * ch))
                n = max(1, int(0.07 * cw * f))
                spot = self.img[max(0, cy - n):min(h, cy + n + 1), max(0, cx - n):min(w, cx + n + 1), :3]
                if not spot.size: continue
                hue, sat, val = hsv(np.median(spot.reshape(-1, 3), 0))
                if val < 0.5 or sat < 0.35: continue
                c = next((i for i, (lo, hi) in enumerate(((-30, 20), (20, 70), (75, 170), (190, 250), (250, 330)))
                          if lo <= (hue - 360 if hue >= 330 else hue) < hi), None)
                if c is not None: found[x, y] = c
        return found

    def cells(self, rects, need=18, most=48, weak=0):
        """Colour of every (centre x, centre y, width, height) in one pass; -1 = empty.
        With weak: also a second list, the likeliest colour of cells that only just failed."""
        key = (tuple(rects), self.img.shape, self.scale, self.at)
        if key not in self.points:
            if len(self.points) > 600: self.points = {}
            h, w = self.img.shape[:2]
            q, ring = np.array(rects, float), np.array(RING)
            xs, ys = self.px(q[:, :1] + ring[:, 0] * q[:, 2:3], q[:, 1:2] + ring[:, 1] * q[:, 3:])
            self.points[key] = np.clip(ys.astype(int), 0, h - 1), np.clip(xs.astype(int), 0, w - 1)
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
        got = np.where(votes.max(0) > most, -1, got)              # too solid: bare background, not a puyo
        if not weak: return got.tolist()
        dim = ((v >= 0.38) & (s < 0.25)).sum(-1) >= 20            # garbage goes dark while a board shakes or loses
        return got.tolist(), np.where(got >= 0, got, np.where(votes.max(0) >= weak, best, np.where(dim, GARBAGE, -1))).tolist()

    def preview(self, name="next"):
        return tuple(None if c < 0 else c for c in self.cells(self.layout[name], need=10, most=36))

    def raw(self, rect=None, shift=None):
        """Every cell from the bottom up, column by column: sure readings, and the same with unsure ones filled in."""
        l, t, r, b = rect or self.layout["board"]
        dx, dy = shift or self.shift
        l, t, r, b = l + dx, t + dy, r + dx, b + dy
        cw, ch = (r - l) / W, (b - t) / H
        return self.cells([(l + (x + .5) * cw, b - (y + .5) * ch, cw, ch) for x in range(W) for y in range(H)], weak=9)

    def board(self, rect=None, shift=None, raw=None):
        sure, maybe = raw or self.raw(rect, shift)
        out = [0] * 6
        for x in range(W):
            for y in range(H):
                c = sure[x * H + y]
                if c < 0 and y + 1 < H and sure[x * H + y + 1] >= 0: c = maybe[x * H + y]     # something rests on it
                if c < 0 or (x, y) == (2, 11): break       # the red X marks this cell; a puyo there ends the game anyway
                out[c] |= 1 << (16 * x + y)
        return tuple(out)


def again(img, seen, step=1):
    """A Screen set to read a saved picture. seen = Screen.seen() from when it was taken."""
    if not seen["layout"]: return None
    s = Screen(100, 100, image=img)
    s.img, s.k, s.ky, s.shift, s.score = img, seen["k"], seen["ky"], tuple(seen["shift"]), seen["score"]
    s.scale, s.at, s.known, s.sure = seen["scale"] / step, tuple(v / step for v in seen["at"]), True, True
    s.layout = SEATS[seen["layout"]][seen["side"]]
    return s


def check(path):
    """Prints what the bot would see in a screenshot of the whole screen."""
    from PIL import Image
    img = np.asarray(Image.open(path).convert("RGB"))[:, :, ::-1]
    screen = Screen(img.shape[1], img.shape[0], image=img)
    name = screen.detect()
    print("layout:", name, "" if screen.sure else "(not sure)")
    if not name: return
    print(f"the game is {2383 * screen.k:.0f} x {2383 * 9 / 16 * screen.ky:.0f} pixels, starting at ({screen.ox:.0f}, {screen.top:.0f})")
    screen.grab_all()
    dots = [i for i, d in enumerate(screen.marks()) if d]
    if len(dots) == 1: screen.sit(name, dots[0])
    screen.grab()
    screen.detect()
    print("my board: number", screen.layout["side"] + 1, "from the left,", "it has the landing dots" if len(dots) == 1 else "a guess: no landing dots to go by")
    names = ["red", "yellow", "green", "blue", "purple", "garbage"]
    print("next:", [names[c] if c is not None else "?" for c in screen.preview()], " shaken by", screen.shift)
    mine = screen.board()
    foes, mate = screen.others()
    for title, board in [("you", mine)] + [("opponent", f) for f in foes] + ([("partner", mate)] if screen.layout["mate"] else []):
        print(title if board is not None else title + ": hidden")
        for y in range(H - 1, -1, -1) if board is not None else ():
            print("".join(next((names[c][0].upper() for c in range(6)
                  if board[c] >> (16 * x + y) & 1), ".") for x in range(W)))


if __name__ == "__main__": check(sys.argv[-1])