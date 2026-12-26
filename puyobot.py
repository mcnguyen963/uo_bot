#!/usr/bin/env python3
import collections, ctypes, faulthandler, json, os, platform, random, signal, subprocess, sys, threading, time
from screen import GARBAGE, H, LAYOUTS, SEATS, Screen, W, check

KEYS = {"left": "left", "right": "right", "down": "down", "cw": "x", "ccw": "z"}

# Search. More of anything = stronger and slower; THINK_MS is the hard limit.
THINK_MS = 110
SAMPLES = 8
WIDTH = 120
DEPTH = 12
PLAYOUT_MS = 400            # close calls (1 move in 5) are played out while the piece before falls. 0 turns it off
AHEAD_MS = 50               # thinking while a piece falls: per possible hidden pair. 0 turns it off
LOOK_AHEAD = 0.8            # seconds before the end of my own chain when that thinking starts
THREADS = max(1, (os.cpu_count() or 4) - 2)

# Key timing and human-like extras
DELAY = 1.0                   # multiplies the key delays below: 0 = none, 5 = five times (max). F6 / F7 change it while running
DELAY_STEP = 0.25
REACTION = (0.015, 0.060)
HOLD = (0.025, 0.055)
GAP_SHORT = (0.026, 0.044)     # the game looks at the keys once per 1/60 s: shorter gaps get lost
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
# Measured in 60 real games (24 Dec 2026): 1.37 s per link; a piece takes the CPU 0.94 s and the bot 1.08 s.
CHAIN_STEP = 1.37           # one chain link
PIECE_TIME = 1.00           # one placement, so about 14 placements fit in a 10-chain
WATCH_EVERY = 0.10          # how often the other boards are read
LOST_GRACE = 2.0            # seconds the board may be unreadable before the bot looks for it again
HIDDEN_WAIT = 0.8           # longest wait for a flash over my board to pass before deciding from memory
LOST_AFTER = 12.0           # seconds until it also forgets the match
SIDE_WAIT = 0.6             # longest look at the landing dots to see which board is mine, before trying a key
IDLE_AFTER = 4.0            # no new piece for this long (chains not counted): check the screen again
CLIMB = True                # cross full columns with kicks and quick turns; False if the game misses them
TAP = 0.026                 # at delay 0: a key is held, then left alone, this long (the game looks once per 1/60 s)
LAND_HOLD = 0.08            # keep pressing down this long after the piece is seen on the ground, so that it locks
CHECK_AFTER = 0.07          # seconds from the last key until the landing dots show the result
QUICK_TURN = 0.14           # wait after a quick turn before the next key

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
        new = f"{lib}.{os.getpid()}"            # another run never sees a half-written file
        native = "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native"
        cmd = ["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-pthread", src, "-o", new]
        if subprocess.call(cmd + [native], stderr=subprocess.DEVNULL): subprocess.check_call(cmd)
        os.replace(new, lib)
    return ctypes.CDLL(lib)


brain = None
PLANS = ("BUILD", "MAIN CHAIN", "FINISH", "CANCEL", "PUNISH", "HARASS", "DESPERATE", "SAVE PARTNER", "DOOMED")


def engine():
    global brain
    if brain is None:
        brain = load_brain()
        brain.set_param(28, ctypes.c_double(CHAIN_STEP / PIECE_TIME))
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
           ms=THINK_MS, seed=None, width=WIDTH, depth=DEPTH, early=True, line=(0, ()), clears=(False, False),
           playouts=0, hidden=False, build_only=False, behind=False):
    """Pick a move. foes and mate are (board, garbage waiting for them, my pieces until their chain ends
    [, their next pairs]). line = what Pieces.line() returns: the pairs both players get, as far as either has seen them.
    playouts = ms for playing out a close call; hidden = the third pair is not known yet (its value is ignored);
    behind = the opponent still places a piece before I do.
    -> (x, rotation), plan name, (chain fired, garbage sent, garbage expected from building on, .., was it a close call)"""
    data = to_cells(board) + [c for p in pairs for c in p] + [incoming, turns]
    for o in (list(foes[:2]) + [None, None])[:2] + [mate]:
        seen = [c for p in (o[3] if o is not None and len(o) > 3 else ()) for c in p][:6]
        data += [0] * 45 if o is None else [1] + to_cells(o[0]) + [int(o[1]), int(o[2])] + seen + [-1] * (6 - len(seen))
    lead, coming = line
    more = [c for p in coming[3:6] for c in p] if lead >= 0 else []             # my pairs 4-6
    data += more + [-1] * (6 - len(more)) + [int(c) for c in clears]
    data += [lead, len(coming)] + [c for p in coming for c in p] + [-1] * (36 - 2 * len(coming))
    seed = random.getrandbits(31) if seed is None else seed
    out = (ctypes.c_int * 11)()
    move = engine().decide((ctypes.c_int * len(data))(*data),
                           (ctypes.c_int * 8)(samples, threads, ms, seed, width, depth, int(early) + 2 * (not playouts)
                                              + 4 * hidden + 8 * build_only + 16 * behind + 32 * (len(coming) > 0), playouts), out)
    return (move % 8, move // 8), PLANS[out[0]], tuple(out[1:])


def settle(ready, think):
    """The decision for this piece. Playing out a close call takes too long once the piece is on screen, so that is done
    one piece early: `ready` is that decision (or None). think(build_only) decides quickly from what is visible now."""
    got = think(False)
    if ready is None or not got[2][-1] or not ready[2][-1]: return got        # not a close call: no need
    if ready[1] != "BUILD": return ready
    return got if got[1] == "BUILD" else think(True)


def points_per_garbage(elapsed):
    """70, then falling once a match passes 96 s (margin time)."""
    return 70 if elapsed < 96 else max(1, int(70 * 0.75 * 0.5 ** ((elapsed - 96) // 16)))


class Pieces:
    """The pairs one player has been shown, read from their "next" box. Both players get the same sequence,
    so an opponent who is ahead shows me my own future."""

    def __init__(self): self.seen, self.last = [], None

    def saw(self, now, placed=1):
        """now = 4 colours: next pair, then the one after. Call only when the box is steady.
        placed = pairs this player has placed since the box last changed, as far as the board or the clock can tell."""
        if now is None or None in now or GARBAGE in now or now == self.last: return
        pairs = [tuple(now[:2]), tuple(now[2:])]
        if self.last is not None:
            if tuple(self.last[2:]) == pairs[0]: del pairs[0]
            elif placed > 2: self.seen = self.seen + [None] * min(placed - 2, 9)    # pairs nobody saw; 2 = only a look missed
        self.seen, self.last = self.seen + pairs, tuple(now)

    def again(self):
        """One more pair was placed, but the box looks the same: three equal pairs in a row."""
        if self.last: self.seen = self.seen + [tuple(self.last[2:])]

    def coming(self):
        """The piece in play and the two after it, if they are known."""
        p = self.seen[-3:]
        return p if len(p) == 3 and None not in p else ()

    def line(self, other, placed=0):
        """Both draw from one line of pairs. -> how many pairs the other player is ahead of me, and that line as far as it is
        known, from the pair in play of whoever is behind. placed = count this many of my coming pairs as placed.
        If some of theirs were missed it ends there, and the lead is a guess until I have passed them."""
        a, b, end = self.seen[-60:], other.seen[-60:], None
        while None in a: a = a[a.index(None) + 1:]
        while True:                                         # b[start:end] was seen without a gap, the newest part first
            end = len(b) if end is None else end
            start = max([i + 1 for i in range(end) if b[i] is None], default=0)
            best = 2, 0
            for k in range(start + 3 - len(a), end - 2):    # a[i] is b[i + k]: the longest overlap whose newest pairs agree
                low, high = max(0, start - k), min(len(a), end - k)
                new = max(low, high - 8)
                if high - low > best[0] and a[new:high] == b[new + k:high + k]: best = high - low, k
            if best[0] > 2: break
            end = start - 1
            while end > 0 and b[end - 1] is None: end -= 1
            if end < 3: return 0, []
        k, mine, theirs = best[1], best[1] + len(a) - 3 + placed, len(b) - 3
        if end < len(b) and theirs < mine: return 0, []
        return theirs - mine, [b[i] if start <= i < end else a[i - k] for i in range(min(mine, theirs), max(k + len(a), end))][:18]


class Ahead:
    """Thinks about the next move while the current piece falls. First a close call is played out (see settle), then
    the move is worked out for each pair the hidden third one can be. Only used if things went as expected."""

    def __init__(self): self.thread, self.quit, self.ready, self.answers, self.guess, self.force = None, False, None, {}, None, None

    def stop(self):
        if self.thread is not None:
            self.quit = True
            engine().halt(1)
            self.thread.join()
            engine().halt(0)
            self.thread = None

    def start(self, board, pairs, colours, view, clears, line=(0, [])):
        """view = Match.view at the time the next piece appears. line: see Pieces.line, once this piece is placed."""
        self.stop()
        self.quit, self.ready, self.answers, self.guess = False, None, {}, (board, list(pairs), view)
        hidden = [(a, b) for a in colours for b in colours if a < b] + [(a, a) for a in colours]     # likeliest first
        third = line[0] >= 0 and len(line[1]) > 2           # the opponent has already shown it
        if third: hidden = [tuple(sorted(line[1][2]))]
        real = line[1][2:3] if third else pairs[:1]
        incoming, turns, foes, mate = view

        def work():
            if PLAYOUT_MS and len(foes) == 1 and not mate:
                self.ready = decide(board, pairs + real, incoming, turns, foes, mate, clears=clears, line=line,
                                    playouts=PLAYOUT_MS, hidden=not third, behind=True)
            if len(foes) > 1 or mate:                       # only for the two dots
                one = [decide(board, pairs + pairs[:1], incoming, turns, [f], samples=1, threads=4, ms=5, width=8, depth=1)[2]
                       for f in foes]
                if one: self.force = min(((*o[5:9], max(o[3:5]) / 1000) for o in one), key=lambda o: o[4])
            for h in hidden:
                if self.quit: return
                self.answers[h] = settle(self.ready, lambda only: decide(
                    board, pairs + [h], incoming, turns, foes, mate, ms=AHEAD_MS, clears=clears, line=line, build_only=only))

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def take(self, board, pairs, view):
        """-> the finished decision or None, the played-out close call or None"""
        self.stop()
        if self.guess is None or (board, list(pairs[:2])) != self.guess[:2]: return None, None
        numbers = lambda v: [v[0], v[1]] + [o[2] for o in v[2] + ([v[3]] if v[3] else [])]
        new, old = numbers(view), numbers(self.guess[2])
        if len(new) != len(old) or new[0] != old[0] or any(abs(p - q) > 1 for p, q in zip(new, old)): return None, None
        return self.answers.get(tuple(sorted(pairs[2]))) if new == old else None, self.ready


class Match:
    """Who has fired what, and what is still falling on whom.
    Player 0 is me. Garbage is worked out from the boards, not read from the tray."""

    def __init__(self, now=0.0):
        self.start = now
        self.boards, self.busy, self.pending, self.last = {}, {}, {}, {}
        self.at = {}                                      # when each board was last visible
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

    def state(self): return dict(self.busy), {p: list(v) for p, v in self.pending.items()}, dict(self.clear)

    def redo(self, state, p, score, chain, at, after):
        """The last piece landed somewhere else: take back what it was meant to do."""
        self.busy, self.pending, self.clear = state
        if chain > 0: self.fired(p, score, chain, at, after)

    def seen(self, p, board, now):
        """A fresh reading of someone else's board. Two equal readings in a row = nothing is moving."""
        self.at[p] = now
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
        here = lambda p: p in self.boards and now - self.at.get(p, now) < 3      # gone = defeated
        mine = self.pending.get(0, [])
        turns = max(0, int((min(l for _, l in mine) - now) / PIECE_TIME)) if mine else 0
        return (self.waiting(0), turns, [info(p) for p in range(1, self.foes + 1) if here(p)],
                info("mate") if here("mate") else None)


LIGHTS = {"green": (64, 200, 110), "yellow": (255, 200, 50), "red": (255, 75, 70), "white": (240, 242, 246),
          "grey": (150, 155, 165), "purple": (170, 120, 255), "blue": (80, 150, 255)}


def ring(now, soon, need):
    """How loaded I am, in percent of what buries the other one: (within the 3 pairs I can see, in 6 pairs)."""
    a, b = (min(100, max(0, round(100 * v / max(6, need)))) for v in (now, soon))
    return a, max(a, b)


class Pace:
    """Seconds a player needs per pair, from when their "next" box moved. Waits for chains and garbage do not count."""

    def __init__(self): self.count, self.at, self.gaps = 0, None, []

    def placed(self, now):
        """How many pairs since the last one I know of?"""
        return round((now - self.at) / (self.secs() or 0.85)) if self.at else 1

    def saw(self, count, now):
        if count == self.count: return
        if count == self.count + 1 and self.at and now - self.at < 2.2: self.gaps = (self.gaps + [now - self.at])[-12:]
        self.count, self.at = count, now

    def secs(self): return sum(self.gaps) / len(self.gaps) if len(self.gaps) >= 4 else None


def lights(plan, incoming, force, rooms, chains=(False, False), sent=0, faster=False, win=None):
    """What the two dots show, each as (dot colour, ring colour, percent, dim percent).
    Left: what I am doing, and how loaded I am. Right: a warning, and my chance to win (0..1).
    force = my attack within 3 pairs and in 6; rooms = garbage that buries me / them; chains = whose is running;
    faster = they build faster than I do."""
    left = incoming - force[0]                              # what I could not cancel
    if chains[0]: me = "white"
    elif plan in ("DESPERATE", "DOOMED") or incoming and left >= rooms[0]: me = "red"
    else: me = "green" if plan == "BUILD" else "yellow"
    warn = "red" if incoming and left >= 12 else "yellow" if incoming else "blue" if faster else "grey"
    mine = ring(sent, sent, rooms[1]) if chains[0] and sent else ring(force[0], force[1], rooms[1])
    luck = 0 if win is None else max(1, round(100 * win))
    return (me, "green", *mine), (warn, "green" if luck > 55 else "red" if luck < 45 else "white", luck, luck)


def overlay():
    """Two dots at the top right, left of the orange recording dot. Reads one JSON line per change."""
    import AppKit as A
    from PyObjCTools import AppHelper
    from Quartz import CGShieldingWindowLevel
    app = A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyAccessory)
    frame, wide, high = A.NSScreen.screens()[0].frame(), 74, 34
    rect = A.NSMakeRect(frame.size.width - 31 - wide, frame.size.height - high, wide, high)
    win = A.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        rect, A.NSWindowStyleMaskBorderless | A.NSWindowStyleMaskNonactivatingPanel,
        A.NSBackingStoreBuffered, False)
    win.setLevel_(CGShieldingWindowLevel() + 1)
    win.setCollectionBehavior_(A.NSWindowCollectionBehaviorCanJoinAllSpaces
                               | A.NSWindowCollectionBehaviorFullScreenAuxiliary)
    win.setIgnoresMouseEvents_(True)
    win.setHidesOnDeactivate_(False)
    win.setOpaque_(False)
    win.setBackgroundColor_(A.NSColor.clearColor())
    # drawn = what is on screen now; it glides toward want. A dot keeps its colour for a moment, so it can be seen.
    want, drawn = ([["grey", "green", 0, 0], ["grey", "white", 0, 0]] for _ in range(2))
    since, note = [0.0, 0.0], ["", 0.0]
    paint = lambda c, dim=0.0: A.NSColor.colorWithSRGBRed_green_blue_alpha_(
        *(((1 - dim) * v + dim * 22) / 255 for v in c), 1.0)

    class Dots(A.NSView):
        def drawRect_(self, _):
            A.NSColor.colorWithSRGBRed_green_blue_alpha_(0.07, 0.08, 0.1, 0.88).setFill()
            A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(A.NSMakeRect(0, 0, wide, high), 17, 17).fill()
            if time.time() < note[1]:
                A.NSString.stringWithString_(note[0]).drawAtPoint_withAttributes_(A.NSMakePoint(16, 8), {
                    A.NSFontAttributeName: A.NSFont.boldSystemFontOfSize_(14),
                    A.NSForegroundColorAttributeName: A.NSColor.whiteColor()})
                return
            for x, (dot, colour, now, soon) in zip((20, 54), drawn):
                for part, shade in ((100, paint((40, 43, 50))), (soon, paint(LIGHTS[colour], 0.73)), (now, paint(LIGHTS[colour]))):
                    if part < 1: continue
                    path = A.NSBezierPath.bezierPath()      # clockwise from the top; a full turn needs a hair less than 360
                    path.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_clockwise_(
                        A.NSMakePoint(x, 17), 10.4, 90, 90 - 3.599 * part, True)
                    path.setLineWidth_(3.2)
                    shade.setStroke()
                    path.stroke()
                paint(LIGHTS[dot]).setFill()
                A.NSBezierPath.bezierPathWithOvalInRect_(A.NSMakeRect(x - 5.2, 11.8, 10.4, 10.4)).fill()

    view = Dots.alloc().initWithFrame_(A.NSMakeRect(0, 0, wide, high))
    win.setContentView_(view)

    def tick():
        t, moved = time.time(), time.time() < note[1] + 0.2
        for i, (dot, colour, now, soon) in enumerate(want):
            if colour != drawn[i][1]: drawn[i][1], moved = colour, True
            if dot != drawn[i][0] and t - since[i] > 0.7: drawn[i][0], since[i], moved = dot, t, True
            for k, v in ((2, now), (3, soon)):
                if drawn[i][k] != v:
                    drawn[i][k] = v if abs(v - drawn[i][k]) < 1 else drawn[i][k] + (v - drawn[i][k]) * 0.25
                    moved = True
        if moved: view.setNeedsDisplay_(True)
        AppHelper.callLater(0.04, tick)

    hidden = [False]

    def show(line):
        try: data = json.loads(line)
        except ValueError: return
        if "hidden" in data: hidden[0] = data["hidden"]
        for i, dot in enumerate(data.get("dots", [])): want[i] = dot
        if data.get("note"): note[:] = data["note"], time.time() + 1.5
        if hidden[0]: win.orderOut_(None)
        else: win.orderFrontRegardless()

    # The overlay must never outlive the bot. os._exit and the default signal actions don't depend on
    # AppKit's event loop, and macOS removes the window as soon as the process is gone.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_DFL)
    parent = os.getppid()
    tick()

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


def woven(taps, side):
    """The order in which HumanInput.combo presses the keys."""
    return [k for pair in zip(side, taps) for k in pair] + side[len(taps):] + taps[len(side):]


def new_piece(stable, now, since, clock):
    """The "next" box looked different for a moment. yes = the second pair moved up; no = just a flicker;
    maybe = the board has to tell; wait = it is still moving."""
    if now != stable and now[:2] == stable[2:]: return "yes"
    if now == stable: return "maybe" if stable[:2] == stable[2:] else "no"
    return "maybe" if clock - since >= 0.3 else "wait"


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

    def combo(self, taps, side, down):
        """Delay 0: turn and move at the same time, each key held and rested for TAP. Drops with the last key."""
        plan = sorted([(2 * TAP * i, 0, name) for i, name in enumerate(side)] +
                      [(2 * TAP * i + TAP * 0.7, 1, name) for i, name in enumerate(taps)])
        todo = sorted([(t, 1, n) for t, _, n in plan] + [(t + TAP, 0, n) for t, _, n in plan])
        start = time.time()
        for t, on, name in todo:
            time.sleep(max(0.0, start + t - time.time()))
            (self.kb.press if on else self.kb.release)(self.keys[name])
        self.kb.press(down)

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


LETTERS = "RYGBP#"


def text(cells): return "".join("." if c is None or c < 0 else LETTERS[c] for c in cells)


def explain(plan, out, incoming, turns):
    """One line for the log: why this move."""
    chain, sent, _, fire, wait = out[:5]
    odds = (f": win {fire / 10:.0f}% now, " if fire else ": win ") + f"{wait / 10:.0f}% by building on" if fire or wait else ""
    if plan == "DOOMED": return f"cannot survive {incoming} garbage"
    if incoming and chain > 0: return f"{chain}-chain against {incoming} garbage due in {turns} pairs{odds}"
    if chain > 0: return f"fire {chain}-chain, {sent} garbage{odds}"
    if plan == "BUILD": return f"build on{odds}"
    return f"no chain yet, preparing {plan}{odds}"


class MoveLog:
    """logs/SESSION/moves.jsonl: one JSON line per move, with what the screen said and what the brain was asked, so that
    `python matchlog.py --replay` can do it all again. Lines with "e" are events. "landed" = did the last piece end up
    where it was meant to."""

    def __init__(self, folder=None):
        self.folder = os.path.join(folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs"),
                                   time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(self.folder, exist_ok=True)
        self.file, self.moves = open(os.path.join(self.folder, "moves.jsonl"), "a"), 0
        self.event("session", clock=time.strftime("%Y-%m-%d %H:%M:%S"), system=f"{platform.system()} {platform.release()} {platform.machine()}", python=sys.version.split()[0],
                   **settings())

    def line(self, data):
        self.file.write(json.dumps({"time": round(time.time(), 3), **data}) + "\n")
        self.file.flush()

    def event(self, kind, **data): self.line({"e": kind, **data})

    def write(self, board, expect, pair, move, plan, incoming, turns, foes, think_ms, total_ms, **more):
        """fixed = keys corrected on the last piece; misfit = how badly the screen matched a legal board (null = it did not)."""
        landed = None
        if expect:                                        # garbage may have fallen on top; row 13 is not visible
            want, got = expect["board"], board
            landed = all((want[c] & VISIBLE) == (got[c] & VISIBLE) for c in range(5))
        self.moves += 1
        self.line({"n": self.moves, "board": to_cells(board), "pair": pair, "move": move, "plan": plan, "incoming": incoming,
                   "turns": turns, "foes": foes, "think_ms": round(think_ms), "total_ms": round(total_ms), "landed": landed, **more})
        return landed

    def close(self): self.file.close()


def spots(tops, pair, x, r):
    """Where the two puyos of a pair come to rest: {(column, row): colour}"""
    (a, c), cx = pair, x + (0, 1, 0, -1)[r]
    if cx != x: return {(x, tops[x]): a, (cx, tops[cx]): c}
    return {(x, tops[x] + (r == 2)): a, (x, tops[x] + (r == 0)): c}


def track(raw, before, pair, move, coming=(), landed=False):
    """What the screen shows, matched against every way the last piece can have landed. One unreadable puyo then no
    longer hides the column above it, and a missed key is noticed.
    -> (board, move that really happened, how badly it fits); move None = the piece is still in the air, which cannot be
    if the "next" box has moved up (landed)."""
    sure, maybe = raw
    # a short run with nothing under it, in the colours of a falling pair, is that pair (coming = the new one)
    air = {(2, y) for y in range(9, H)}
    for x in range(W):
        y = max((y for y in range(H) if sure[x * H + y] >= 0 and (x, y) not in air), default=-1)
        run = []
        while y >= 0 and sure[x * H + y] >= 0:
            run.append((x, y))
            y -= 1
        if y >= 0 and len(run) <= 3 and {sure[x * H + j] for _, j in run} <= set(pair) | (set(coming) if x == 2 else set()):
            air.update(run)
    # everything below the highest puyo of a column is filled, readable or not
    full = [max((y + 1 for y in range(H) if sure[x * H + y] >= 0 and (x, y) not in air), default=0) for x in range(W)]
    options, seen = [], set()
    for m in [tuple(move)] + MOVES + ([] if landed else [None]):
        b, chain = (before, 0) if m is None else rules_place(before, pair, m, True)[:2]
        if chain < 0 or (b in seen and m is not None): continue
        seen.add(b)
        cost, junk = 0.0 if m == tuple(move) else 0.6, 0
        cell = [-1] * (W * H)
        for c in range(6):
            for x in range(W):
                col = b[c] >> (16 * x) & 0xFFF
                for y in range(H):
                    if col >> y & 1: cell[x * H + y] = c
        for x in range(W):
            if x == 2 and coming:                            # the new pair may already sit right on top of column 3
                y = next((y for y in range(H) if cell[x * H + y] < 0), H)
                fresh = {(2, y), (2, y + 1)} if sure[x * H + y:x * H + y + 2] == list(coming[:2]) and y < H else set()
            else: fresh = set()
            open_top = True                                  # garbage may have landed on top since
            for y in range(H):
                i = x * H + y
                want, got = cell[i], sure[i]
                if want == got or (x, y) == (2, 11): continue
                if want < 0:
                    if (x, y) in air or (x, y) in fresh: continue
                    if GARBAGE in (got, maybe[i]) and open_top: junk |= 1 << (16 * x + y)
                    elif got >= 0: cost += 0.5 if got == GARBAGE else 2.0
                    else: open_top = False
                elif got >= 0: cost += 1.5
                else: cost += 0.4 if maybe[i] == want or y < full[x] else 0.8 if maybe[i] >= 0 else 2.0
        options.append((cost, len(options), b[:5] + (b[5] | junk,), m, cell))
    cost, _, b, m, cell = min(options, key=lambda o: o[:2])
    if cost <= 3.0:                                          # a puyo that is read clearly beats what I remember
        b = list(b)
        for i, c in enumerate(cell):
            if c >= 0 and sure[i] >= 0 and sure[i] != c:
                bit = 1 << (16 * (i // H) + i % H)
                b[c] &= ~bit
                b[sure[i]] |= bit
        return tuple(b), m, cost
    b = [0] * 6                                              # nothing fits: the screen, with its holes filled in
    for x in range(W):
        for y in range(full[x]):
            i = x * H + y
            b[next((c for c in (sure[i], cell[i], maybe[i]) if c >= 0), GARBAGE)] |= 1 << (16 * x + y)
    return tuple(b), tuple(move), cost


def keep_hidden(seen, expect):
    """The 13th row is off screen: a puyo we put there still counts while the column under it looks the same."""
    if not expect or expect["chain"] > 0: return seen
    old, top = expect["board"], 0
    for x in range(W):
        column = 0x0FFF << (16 * x)
        if height(occupied(seen), x) == 12 and all(a & column == b & column for a, b in zip(seen, old)):
            top |= 1 << (16 * x + 12)
    return tuple(c | (e & top) for c, e in zip(seen, old))


def settings():
    """Written into every game log, so it says which version played."""
    import hashlib
    here, sums = os.path.dirname(os.path.abspath(__file__)), {}
    for name in ("puyobot.py", "screen.py", "brain.cpp", "matchlog.py"):
        if not os.path.exists(os.path.join(here, name)): continue
        with open(os.path.join(here, name), "rb") as f: sums[name] = hashlib.sha256(f.read()).hexdigest()[:12]
    return {"code": sums, "THINK_MS": THINK_MS, "SAMPLES": SAMPLES, "WIDTH": WIDTH, "DEPTH": DEPTH,
            "AHEAD_MS": AHEAD_MS, "THREADS": THREADS, "DELAY": DELAY,
            "VS": sys.argv[sys.argv.index("--vs") + 1] if "--vs" in sys.argv[:-1] else None}


def play():
    try: import matchlog
    except ImportError: matchlog = None                 # optional: only writes the detailed game logs
    import mss
    from pynput import keyboard
    decide(EMPTY, [(0, 1)] * 3)
    match, log, watched, expect, later = Match(time.time()), MoveLog(), 0.0, None, None
    me, them, foe_last, foe_size, ponder = Pieces(), Pieces(), None, None, Ahead()
    sct = mss.mss()
    mon = sct.monitors[1]
    screen = Screen(mon["width"], mon["height"], sct=sct)
    class Silent:
        def __getattr__(self, name): return lambda *a: None

    recorder = matchlog.Recorder(sys.modules[__name__], settings, log.folder, screen) if matchlog else Silent()
    kb = keyboard.Controller()
    key = {k: getattr(keyboard.Key, v, v) for k, v in KEYS.items()}
    human = HumanInput(kb, key)
    state = {"on": False, "quit": False}
    hud = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--overlay"],
                           stdin=subprocess.PIPE, text=True)
    shown, pace, trend = [None], (Pace(), Pace()), [0.0, 0.5, None]     # trend: their lead in building, win chance

    def tell(**data):
        if hud.poll() is not None: return
        try:
            hud.stdin.write(json.dumps(data) + "\n")
            hud.stdin.flush()
        except OSError: pass                            # the overlay died; keep playing

    def status(mine, right="grey"):
        """Colours only, or the full story from lights()."""
        dots = [(d, "white", 0, 0) if isinstance(d, str) else d for d in (mine, right)]
        if dots != shown[0]:
            shown[0] = dots
            tell(dots=dots)

    def glow(now):
        """The dots while playing. In 2v2 they are about the enemy I do worst against."""
        if trouble: return status("purple", "purple")
        if not doing: return status("green")
        there = [p for p in range(1, match.foes + 1) if p in match.boards]
        room = lambda b: 6 * max(1, 12 - height(occupied(b), 2))
        force, win = doing["force"], doing["win"]
        if len(there) > 1 or match.has_mate: *force, win = ponder.force or (0, 0, 0, 0, None)
        if doing is not trend[2]:                           # a new decision: average over the last few
            a, b = pace[0].secs(), pace[1].secs()           # what they have by the time I placed 6 pairs
            quick = min(1.6, max(0.6, a / b)) if a and b else 1.0
            theirs = force[2] + (force[3] - force[2]) * max(0.0, 2 * quick - 1)
            trend[0] += (theirs - 1.15 * force[1] - trend[0]) * 0.3
            if win is not None: trend[1] += (win - trend[1]) * 0.4
            trend[2] = doing
        status(*lights(doing["plan"], match.waiting(0), force,
                       (room(doing["board"]), min([room(match.boards[p]) for p in there], default=72)),
                       (match.busy.get(0, 0) > now, any(match.busy.get(p, 0) > now for p in there)), doing["sent"],
                       trend[0] > 6, None if win is None else trend[1]))

    def hotkey(k):
        global DELAY
        if k in (keyboard.Key.f6, keyboard.Key.f7):
            step = DELAY_STEP if k == keyboard.Key.f7 else -DELAY_STEP
            DELAY = min(5.0, max(0.0, DELAY + step))
            print(f"Delay x{DELAY:g}")
            tell(note=f"x{DELAY:g}")
        if k == keyboard.Key.f8:
            state["on"] = not state["on"]
            sound = "Glass" if state["on"] else "Basso"
            os.system(f"afplay /System/Library/Sounds/{sound}.aiff &")
            recorder.note("bot_on" if state["on"] else "bot_off")
        # not F2-F4: the Steam version of the game has hidden commands on them, and on F5 (the computer player loses at
        # once). F5 is used here only because keep_from_game() holds it back from the game (macOS).
        if k == keyboard.Key.f10: state["swap"] = True
        if k == keyboard.Key.f1: recorder.correct()
        if k == keyboard.Key.f9:                        # not Esc: this listener hears every app, not just the terminal
            state["quit"] = True

    def released(k):                                    # on release: holding F5 down toggles only once
        if k == keyboard.Key.f5:
            state["hidden"] = not state.get("hidden", False)
            tell(hidden=state["hidden"])

    def keep_from_game(kind, event):
        """macOS: swallow F5 (the listener above still sees it). Every other key passes."""
        import Quartz
        code = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
        return None if code == keyboard.Key.f5.value.vk else event

    keyboard.Listener(on_press=hotkey, on_release=released, darwin_intercept=keep_from_game).start()
    print("Open the game, then press F8 before the round starts. F6 / F7 = less / more delay. F5 = hide / show the dots. F9 or Ctrl+C quits.\n"
          "If it plays the wrong board: F10 = next board. Wrong result on the last game? F1: once = won, twice = lost, 3x = cancelled.")

    def stop_signal(number, _): sys.exit(f"Stopped by {signal.Signals(number).name}")

    for name in ("SIGTERM", "SIGHUP"):                  # closing the terminal or VS Code: still clean up
        if hasattr(signal, name): signal.signal(getattr(signal, name), stop_signal)
    stable, changed, last, found = None, False, None, 0.0
    spot = down_at = None                                   # where the piece should come to rest; since when it does
    opening = 0.0                                           # since when I look for the first pair
    glance = None                                           # my board at the first look after the "next" box changed
    loose = False                                           # let go of "down" without seeing the piece land
    since, holding, aim, past = 0.0, False, None, None      # aim: the landing spot still to be checked; past: last piece

    def correct(now):
        """Compares the landing dots with the plan while the piece falls, and fixes a key the game missed."""
        nonlocal aim, holding
        if now < aim["from"]: return
        if now > aim["until"]: aim = None; return
        dots = screen.dots(aim["tops"])
        if dots == aim["want"]: aim = None; return
        real = next((m for m in MOVES if spots(aim["tops"], aim["pair"], *m) == dots), None)
        again, aim["seen"] = real is not None and real == aim["seen"], real
        if not again: return                                # two equal readings, so not a key still on its way
        (x, r), (x0, r0) = aim["move"], real
        kb.release(key["down"])
        turn = [[], [CW], [CW, CW], [CCW]][(r - r0) % 4]
        human.combo(turn, ["right" if x > x0 else "left"] * abs(x - x0), key["down"])
        aim["fixes"] += 1
        fixed.append((real, aim["move"]))
        if aim["fixes"] >= 2: aim = None
        else: aim.update({"from": time.time() + CHECK_AFTER, "until": time.time() + 0.6, "seen": None})

    def next_box(now, board):
        """The opponent's next box was just read. Two equal looks in a row count."""
        nonlocal foe_last, foe_size
        if matchlog:                                        # its thread looks 20 times a second and misses nothing
            while recorder.fresh:
                box = recorder.fresh.popleft()
                if box == them.last: them.again()
                else: them.saw(box, max(3, pace[1].placed(now)))
        elif screen.foe_next == foe_last and foe_last != them.last:
            size = bits(occupied(board)) if board else None         # two puyos more for every pair they placed
            more = (size - foe_size) // 2 if size and foe_size is not None else 0
            them.saw(foe_last, more if more > 0 else pace[1].placed(now))
            foe_size = size
        foe_last = screen.foe_next
        match.next[1] = them.coming()
        pace[1].saw(len(them.seen), now)

    def forget():
        """The match or the round is over: nothing seen so far counts any more."""
        nonlocal stable, changed, last, holding, aim, past, match, expect, later, me, them, foe_last, foe_size, doing
        kb.release(key["down"])                             # or the first pair of the new round shoots down
        stable, changed, last, holding, aim, past = None, False, None, False, None, None
        match, expect, later = Match(time.time()), None, None
        me, them, foe_last, foe_size, doing = Pieces(), Pieces(), None, None, None
        if matchlog: recorder.fresh.clear()
        trend[:] = 0.0, 0.5, None

    def which_side():
        """Mine is the board my keys move. Mostly the landing dots tell. If two boards have them (two people at one
        screen) or none, nudge the pair to the right and back and see which one follows. -> did I change seats?"""
        was, until, how = screen.layout, time.time() + SIDE_WAIT, "dots"
        while not screen.side_sure and not screen.two and time.time() < until:
            screen.grab_all()
            screen.vote()
            time.sleep(0.05)
        for _ in range(2):
            if screen.side_sure: break
            fall = lambda: (screen.grab_all(), screen.falling(screen.marks()))[1]
            how, follow, before = "nudge", collections.Counter(), fall()
            for name, step in (("right", 1), ("left", -1)):
                human.tap(name)
                time.sleep(0.08)
                after = fall()
                follow.update(i for i, (a, b) in enumerate(zip(before, after)) if a and b == tuple(x + step for x in a))
                before = after
            both = [i for i, n in follow.items() if n == 2]
            if len(both) == 1:
                screen.sit(was["name"], both[0])
                screen.side_sure = True
        screen.grab()
        log.event("side", side=screen.layout["side"], sure=screen.side_sure, how=how)
        return screen.layout is not was

    def problem(kind, **data):
        """Something went wrong: note it, and keep the pictures from just before until just after."""
        nonlocal snap
        log.event(kind, **data)
        if snap is None: snap = kind, time.time() + 0.3

    fixed, looked, dropped, trouble, doing = [], 0.0, False, False, None
    album, snap, asked, odd, astray, gone = collections.deque(maxlen=5), None, 0, 0, 0, None
    try:
        while not state["quit"]:
            if not state["on"]:
                status("grey")
                expect = aim = past = None
                kb.release(key["down"])
                stable, changed, last, holding = None, False, None, False
                time.sleep(0.05); continue
            if state.pop("swap", False) and screen.layout:
                name, i = screen.layout["name"], screen.layout["side"] + 1
                screen.locked = screen.side_sure = True
                screen.sit(name, i % len(SEATS[name]))
                forget()
                tell(note=f"board {screen.layout['side'] + 1}")
                log.event("side", side=screen.layout["side"], sure=True, how="F10")
            due = screen.layout and time.time() - watched >= (WATCH_EVERY if not aim else 3 * WATCH_EVERY)
            if due:                                         # one picture for both boards
                screen.grab_all()
                screen.crop()
            else: screen.grab()
            blind = not screen.detect()
            if screen.layout and (not album or time.time() - album[-1][0] > 0.12):
                album.append((time.time(), screen.img, screen.seen()))
            if snap and time.time() >= snap[1]:
                recorder.frames(snap[0], log.moves, list(album))
                snap = None
            if blind and gone is None: gone = time.time()
            if not blind:
                if gone and expect and time.time() - gone > 0.5: problem("blind", secs=round(time.time() - gone, 2))
                gone = None
                found = time.time()
                if dropped and holding and not changed and screen.preview() == stable and not (spot and screen.rests(spot)):
                    kb.press(key["down"])
                dropped = False
            else:                                           # flash or cut-in: the "next" box is often still readable
                away = time.time() - found
                if away > 0.3:
                    kb.release(key["down"])
                    dropped = True
                if away > LOST_AFTER: forget()
                if away > LOST_GRACE:
                    screen.layout, screen.shift = None, (0, 0)
                    status("purple", "purple") if expect else status("green")
                    time.sleep(0.1); continue
                if stable is None:
                    time.sleep(0.008); continue
            t = time.time()
            still = not changed and screen.preview() == stable       # the piece I played is the one on screen, not the next
            if aim and still: correct(t)
            # let go as soon as the piece has landed, or the next one shoots down before it can be moved
            if expect and (holding or loose) and still and t - expect["at"] > 0.1:
                dots = screen.dots(tops)                    # where it falls to, or two whole puyos once it is there
                if spot and screen.rests(spot) or len(dots) == 2 and screen.rests(dots): ground = 1
                else: ground = 0 if dots else 2             # 2 = no sign of it: out of sight above the board?
                if loose and ground == 0:                   # no, it is still falling
                    kb.press(key["down"])
                    holding, loose, down_at = True, False, None
                if ground == 1 or ground and t - expect["at"] > 0.4: down_at = down_at or t
                if holding and down_at and t - down_at >= LAND_HOLD:
                    kb.release(key["down"])
                    holding, loose = False, ground == 2
            if due:
                watched, sat = t, screen.layout
                foes, mate = screen.others()
                if screen.layout is not sat:                 # the dots say that I am on another board
                    log.event("side", side=screen.layout["side"], sure=True, how="dots")
                    forget()
                    continue
                match.foes, match.has_mate = len(foes), mate is not None
                for i, b in enumerate(foes):
                    if b is not None: match.seen(i + 1, b, t)
                if len(foes) == 1:
                    next_box(t, foes[0])
                if mate is not None: match.seen("mate", mate, t)
                glow(t)
            # Nothing new for too long: the screen may be measured wrong, or three equal pairs hid the change.
            if expect and not changed and t - max(expect["at"] + max(0, expect["chain"]) * CHAIN_STEP, looked) > IDLE_AFTER:
                looked, screen.looks, screen.sure = t, [], False
                screen.fit()
                recorder.note("bot_idle")
                problem("idle", next=text(now) if now else None, stable=text(stable) if stable else None)
                trouble = True
                if stable and stable[:2] == stable[2:]: changed, since = True, t - 1
                last = None
                continue
            if later and t >= later[0]:                         # my chain is nearly over: think about the next piece
                ponder.start(*later[1], match.view(later[0] + LOOK_AHEAD), match.clears(), me.line(them, 1))
                later = None
            now = screen.preview()
            same, last = now == last, now
            if stable is not None and now != stable:
                if not changed: changed, since = True, time.time()
                kb.release(key["down"])
                aim = None
                if not same: glance = None if blind else (screen.raw()[0], screen.shift)     # saves a look, see settled()
            if not same or None in now or GARBAGE in now:
                time.sleep(0.008); continue
            # Equal pairs in the box: it looks the same after moving up. New dots at the start tell that a pair has come.
            if expect and not changed and not holding and not blind and now == stable and now[:2] == now[2:] \
                    and t - expect["at"] > 0.25 + max(0, expect["chain"]) * CHAIN_STEP and screen.spawned() == now[:2]:
                changed, since = True, t - 1
            sign = new_piece(stable, now, since, time.time()) if changed else None
            if sign == "maybe" and now == stable and expect and since < expect["at"] + 0.8 * expect["chain"] * CHAIN_STEP:
                sign = "no"                                 # my chain is still going off: no pair can have come
            if sign == "wait" or blind and sign != "yes":
                time.sleep(0.008); continue
            if sign == "no":                                # only a flicker: the piece is still falling
                changed = False
                if holding: kb.press(key["down"])
                continue
            if stable is None:                              # just started: a pair that is already there can still be played
                pair = screen.spawned()
                if pair: stable, changed, since, sign = pair + now[:2], True, time.time(), "yes"
                else:
                    if time.time() - opening > 5: opening = time.time()
                    if time.time() - opening < 0.5: time.sleep(0.008); continue        # one bad look must not cost the first pair
            if changed and not screen.side_sure and asked < 3:
                asked += 1
                if which_side():
                    forget()
                    continue
            if not me.seen: me.saw(now)
            if changed:
                pair, nxt = stable[:2], now[:2]
                t = time.time()
                raw, glance = screen.settled(glance), None
                hidden = past and not screen.detect()
                while hidden and time.time() - t < HIDDEN_WAIT:         # a flash covers my board: give it a moment
                    time.sleep(0.015)
                    screen.grab()
                    if screen.detect(): raw, hidden = screen.settled(), False
                # an empty board where there should be a full one: a new round began
                if past and not hidden and sum(c >= 0 for c in raw[0]) <= 4 and bits(occupied(expect["board"])) >= 10:
                    forget()
                    if sign != "yes": continue              # its first pair is not there yet, or gets read from its dots
                mine, really, misfit = track(raw, *past, pair, sign == "yes") if past and not hidden else (None, None, None)
                if hidden:                                  # still covered: the plan, plus the garbage that was due
                    due = sum(a for a, land in match.pending.get(0, ()) if land <= t)
                    mine, really = rules_garbage(expect["board"], min(30, due))[0], tuple(past[2])
                if mine is not None and really is None:
                    if sign == "maybe" and t - expect["at"] < 2.0:      # nothing landed: a flicker as well
                        changed = False
                        if holding: kb.press(key["down"])
                        continue
                    mine = None
                if really is not None and really != tuple(past[2]):
                    out = rules_place(*past[:2], really, True)
                    match.redo(undo, 0, out[2], out[1], expect["at"], out[0])
                mine = keep_hidden(screen.board(raw=raw) if mine is None else mine, expect)
                look = screen.seen()
                if expect: match.landed(expect["at"] + max(0, expect["chain"]) * CHAIN_STEP)
                view = incoming, turns, foes, mate = match.view(t)
                if expect and now == me.last: me.again()
                else: me.saw(now)
                pace[0].saw(len(me.seen), t)
                pairs = [tuple(pair), tuple(nxt), tuple(now[2:])]
                known, ready = ponder.take(mine, pairs, view)
                ask = {"line": me.line(them), "clears": match.clears()}
                out = known or settle(ready, lambda only: decide(mine, pairs, *view, **ask, build_only=only))
                move, plan, (chain, sent, *_) = out
                x, r = move
                ms = 1000 * (time.time() - t)
                defend = plan in ("CANCEL", "DESPERATE", "SAVE PARTNER", "DOOMED")
                chances, force = _[1:3], _[3:7]
                after, chain, score = rules_place(mine, pair, move)
                odd = odd + 1 if (misfit or 0) > 3 or hidden else 0       # the screen makes no sense twice in a row: say so
                trouble, doing = odd > 1, {"plan": plan, "force": force, "board": after, "sent": 0,
                                         "win": max(chances) / 1000}
                if chain > 0: doing["sent"] = score // points_per_garbage(t - match.start)
                colours = sorted({c for p in me.seen if p for c in p})
                later = None
                if AHEAD_MS and len(colours) == 4:
                    if chain > 0: later = t + PIECE_TIME + chain * CHAIN_STEP - LOOK_AHEAD, (after, pairs[1:], colours)
                    elif chain == 0: ponder.start(after, pairs[1:], colours, match.view(t + PIECE_TIME), match.clears(), me.line(them, 1))
                if DELAY: human.react()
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
                elif not DELAY and lands(tops, woven(taps, side)) == (x, r):
                    human.combo(taps, side, key["down"])
                    down_started = True
                else:
                    for name in taps:
                        human.tap(name)
                    there_and_back = side + (["right", "left"] if x > 2 else ["left", "right"])
                    down_started = human.move_to(x, mine, key["down"], lands(tops, taps + there_and_back) == (x, r))
                if not down_started:
                    human.pre_drop()
                    kb.press(key["down"])

                done = time.time()
                holding, before, past, down_at, loose = True, past, (mine, pair, move), None, False
                want = spots(tops, pair, x, r)
                spot = want if climb is None and max(y for _, y in want) < H - 1 else None
                aim = None if climb is not None or max(y for _, y in want) >= H or (2, 11) in want else {
                    "tops": tops, "pair": pair, "move": (x, r), "want": want, "from": done + CHECK_AFTER,
                    "until": done + 0.6, "seen": None, "fixes": 0}
                undo = match.state()
                if chain > 0: match.fired(0, score, chain, done, after)
                total = 1000 * (done - t)
                landed = log.write(mine, expect, pair, move, plan, incoming, turns, len(foes), ms, total,
                                   fixed=len(fixed), misfit=misfit, why=explain(plan, out[2], incoming, turns), brain=out[2],
                                   raw=[text(c) for c in raw], next=text(now), look=look, hidden=bool(hidden), sign=sign,
                                   waited_ms=round(1000 * (t - since)), prepared=bool(known), really=really,
                                   ask={"pairs": pairs, "foes": foes, "mate": mate, **ask, "clock": round(t - match.start, 1)})
                astray = astray + 1 if really is not None and really != tuple(before[2]) else 0
                if astray >= 5 and not screen.locked:           # do my keys move this board at all?
                    screen.side_sure, screen.two, asked, astray = False, True, 0, 0
                if really is not None and really != tuple(before[2]): problem("missed", want=before[2], got=really)
                elif hidden or (misfit or 0) > 2.5: problem("unclear", misfit=misfit, hidden=bool(hidden))
                elif ms > 700: problem("slow", ms=round(ms))
                fixed.clear()
                recorder.decision({"move_n": log.moves, "plan": plan, "move": move, "pair": "".join("RYGBP#"[c] for c in pair), "incoming": incoming,
                                   "turns": turns, "think_ms": round(ms), "total_ms": round(total), "landed": landed,
                                   "win": chances, "force": force, "secs_per_pair": [pace[0].secs(), pace[1].secs()]})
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

    for name in ("brain.cpp", "puyobot.py", "screen.py", "matchlog.py"):      # ignores line endings and spaces at line ends
        if not os.path.exists(os.path.join(here, name)): print(f"      {name}: missing, so no logs"); continue
        lines = open(os.path.join(here, name), encoding="utf-8").read().split("\n")
        clean = "\n".join(l.rstrip() for l in lines).strip()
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