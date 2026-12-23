#!/usr/bin/env python3
import colorsys, ctypes, os, random, subprocess, sys, time
import numpy as np

KEYS = {"left": "left", "right": "right", "down": "down", "cw": "x", "ccw": "z"}
TARGET_CHAIN = 4
MAX_CHAIN = 7
BEAM = 18
DEPTH = 9
BUDGET = 1.0

DEFEND_HEIGHT = 7
DEFEND_COUNT = 38
SAFE_HEIGHT = 5
SAFE_COUNT = 28

THINK_TIME = (0.70, 1.00)
DEFEND_TIME = (0.30, 0.50)
BUILD_TIME = (1.00, 1.50)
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
    here = os.path.dirname(os.path.abspath(__file__))
    src, lib = os.path.join(here, "brain.cpp"), os.path.join(here, "brain.so")
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        subprocess.check_call(["c++", "-std=c++17", "-O3", "-shared", "-fPIC",
                               "-pthread", src, "-o", lib])
    return ctypes.CDLL(lib)


brain = None


def think(board, pairs, target=TARGET_CHAIN, budget=BUDGET, defend=False):
    global brain
    if brain is None: brain = load_brain()
    cells = (ctypes.c_uint16 * 36)(*[(board[c] >> (16 * x)) & 0xFFFF
                                     for c in range(6) for x in range(W)])
    seq = (ctypes.c_int * 6)(*[c for p in pairs for c in p])
    move = brain.think(cells, seq, target, int(defend), int(budget * 1000),
                       ctypes.c_uint(random.getrandbits(32)), BEAM, DEPTH)
    return move % 8, move // 8


class Strategy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.count = 0
        self.defending = False

    def in_danger(self, mine):
        occ = occupied(mine)
        hs = [height(occ, x) for x in range(W)]
        count, junk = bits(occ), bits(mine[GARBAGE])
        center = hs[2]
        side = max(hs[1], hs[3])
        edge = max(hs[0], hs[5])
        danger = (center >= DEFEND_HEIGHT or count >= DEFEND_COUNT
                  or side >= 10 or edge >= 11 or junk >= 6)
        if self.defending:
            self.defending = (center > SAFE_HEIGHT or count > SAFE_COUNT
                              or side >= 8 or junk >= 4 or edge >= 10)
        else:
            self.defending = danger
        return self.defending

    def plan(self, mine, theirs=None):
        firing = False
        if theirs is not None:
            count = bits(occupied(theirs))
            firing = self.count - count >= 4
            self.count = count
        occ = occupied(mine)
        hs = [height(occ, x) for x in range(W)]
        mine_count = bits(occ)
        junk = bits(mine[GARBAGE])
        ours = min(chain_ready(mine), MAX_CHAIN)
        danger = self.in_danger(mine)
        panic = hs[2] >= 10 or mine_count >= 52 or max(hs[1], hs[3]) >= 11 or junk >= 10

        if theirs is not None:
            tocc = occupied(theirs)
            his = chain_ready(theirs)
            his_count = bits(tocc)
            his_junk = bits(theirs[GARBAGE])
            his_threat = (his >= 3 or height(tocc, 2) >= 8 or his_count >= 42 or his_junk >= 10)
        else:
            his = 0
            his_count = 0
            his_junk = 0
            his_threat = False

        if panic:
            if ours >= 2:
                return min(ours, 3), "PANIC FIRE", True
            return 1, "PANIC", True
        if danger:
            if ours >= 2 and (junk >= 4 or mine_count >= 34 or hs[2] >= 7):
                return min(ours, 3), "DEFEND FIRE", True
            return 1 if ours < 2 else 2, "DEFEND", True

        if theirs is not None:
            if firing and ours >= 2:
                return min(ours, 4), "COUNTER", False
            if ours >= 3 and (his_threat or his_junk >= 6):
                return min(ours, 4), "PUNISH", False
            if ours >= 2 and (height(occupied(theirs), 2) >= 9 or his_count >= 52 or his_junk >= 12):
                return min(ours, 3), "FINISH", False
            if his >= 4 and ours >= 4 and ours >= his - 1:
                return min(ours, 5), "STRIKE FIRST", False
            if his_threat and ours >= 2:
                return min(ours, 3), "PRESSURE", False

        if ours >= 4 and mine_count >= 34:
            return min(ours, 4), "FIRE", False
        if ours >= 3 and mine_count >= 28:
            return 3, "TEMPO", False
        if mine_count >= 24:
            return 3, "BUILD", False
        if mine_count >= 10:
            return 4, "BUILD", False
        return 3, "OPEN", False


LAYOUTS = {
    "1v1": {"board": (339, 199, 831, 1094),
            "enemy": (1552, 199, 2044, 1094),
            "next": [(932, 311, 80, 74), (932, 238, 80, 74),
                     (988, 455, 62, 56), (988, 395, 62, 56)]},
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
        self.box = self.area(1060)
        self.layout = None

    def area(self, width):
        return {"left": int(self.ox), "top": int(self.oy),
                "width": int(width * self.k), "height": int(1200 * self.k)}

    def grab(self, box=None):
        box = box or self.box
        if self.image is not None:
            sc = self.image.shape[1] / self.full_width
            self.img = self.image[int(box["top"] * sc):int((box["top"] + box["height"]) * sc),
                                  int(box["left"] * sc):int((box["left"] + box["width"]) * sc)]
        else:
            self.img = np.asarray(self.sct.grab(box))
        self.scale = self.img.shape[1] / box["width"]

    def enemy(self):
        if "enemy" not in self.layout: return None
        self.grab(self.area(2100))
        out = self.board(self.layout["enemy"])
        self.grab()
        return out

    def pixel(self, x, y):
        f = self.k * self.scale
        h, w = self.img.shape[:2]
        return hsv(self.img[min(h - 1, int(y * f)), min(w - 1, int(x * f))])

    def detect(self):
        for name, lay in LAYOUTS.items():
            l, t, r, b = lay["board"]
            hits = 0
            for i in range(8):
                y = t + (b - t) * (i + 0.5) / 8
                for inside, outside in ((l + 5, l - 11), (r - 5, r + 11)):
                    hits += self.pixel(inside, y)[2] < 0.45 < self.pixel(outside, y)[2]
            if hits >= 12:
                self.layout = lay
                return name
        self.layout = None

    def cell(self, x, y, w, h, need=18):
        votes = [0] * 6
        for dx, dy in RING:
            hue, s, v = self.pixel(x + dx * w, y + dy * h)
            if v < 0.45: continue
            if s < 0.2: votes[GARBAGE] += v > 0.6
            elif s < 0.4: continue
            elif hue < 20 or hue >= 330: votes[0] += 1
            elif hue < 70: votes[1] += 1
            elif 75 <= hue < 170: votes[2] += 1
            elif 190 <= hue < 250: votes[3] += 1
            elif 250 <= hue < 320: votes[4] += 1
        best = max(range(5), key=votes.__getitem__)
        if votes[best] >= need: return best
        if votes[GARBAGE] >= 24: return GARBAGE
        return None

    def preview(self):
        return tuple(self.cell(*p, need=10) for p in self.layout["next"])

    def board(self, rect=None):
        l, t, r, b = rect or self.layout["board"]
        cw, ch = (r - l) / W, (b - t) / H
        out = [0] * 6
        for x in range(W):
            for y in range(H):
                c = self.cell(l + (x + .5) * cw, b - (y + .5) * ch, cw, ch)
                if c is None: break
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
    for title, board in (("you", screen.board()), ("opponent", screen.enemy())):
        if board is None: continue
        print(title)
        for y in range(H - 1, -1, -1):
            print("".join(next((names[c][0].upper() for c in range(6)
                  if board[c] >> (16 * x + y) & 1), ".") for x in range(W)))


def overlay():
    import threading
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

    def listen():
        for line in sys.stdin:
            AppHelper.callAfter(show, line.strip())
        AppHelper.callAfter(app.terminate_, None)

    threading.Thread(target=listen, daemon=True).start()
    app.run()


CW, CCW = "cw", "ccw"
ROT_STEP = {CW: 1, CCW: -1}


def rotation_taps(r, rng, panic=0.0, taunt=False):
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


class HumanInput:
    def __init__(self, kb, keys):
        self.kb, self.keys = kb, keys
        self.rng = random.Random()

    def sleep(self, lo, hi):
        time.sleep(self.rng.uniform(lo, hi))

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

    def move_to(self, x, board, down_key=None):
        dx = x - 2
        if dx == 0:
            return False

        step = 1 if dx > 0 else -1
        fwd = "right" if step > 0 else "left"
        back = "left" if step > 0 else "right"
        steps = [fwd] * abs(dx)

        over_col = x + step
        overshoot = (
            1 <= x <= 4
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


def play():
    import mss
    from pynput import keyboard
    think(EMPTY, [(0, 1)] * 3)
    strategy = Strategy()
    sct = mss.mss()
    mon = sct.monitors[1]
    screen = Screen(mon["width"], mon["height"], sct=sct)
    kb = keyboard.Controller()
    key = {k: getattr(keyboard.Key, v, v) for k, v in KEYS.items()}
    human = HumanInput(kb, key)
    state = {"on": False, "quit": False}
    hud = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--overlay"],
                           stdin=subprocess.PIPE, text=True)
    shown = [None]

    def status(text):
        if text != shown[0] and hud.poll() is None:
            shown[0] = text
            hud.stdin.write(text + "\n")
            hud.stdin.flush()

    def hotkey(k):
        if k == keyboard.Key.f8:
            state["on"] = not state["on"]
            sound = "Glass" if state["on"] else "Basso"
            os.system(f"afplay /System/Library/Sounds/{sound}.aiff &")
        if k == keyboard.Key.esc:
            state["quit"] = True

    keyboard.Listener(on_press=hotkey).start()
    print("Open the game, then press F8 before the round starts.")
    stable, changed, last = None, False, None
    try:
        while not state["quit"]:
            if not state["on"]:
                status("PAUSED - press F8")
                kb.release(key["down"])
                stable, changed, last = None, False, None
                time.sleep(0.05); continue
            screen.grab()
            if not screen.detect():
                status("WAITING for a match")
                kb.release(key["down"])
                stable, changed, last = None, False, None
                strategy.reset()
                time.sleep(0.1); continue
            if not (shown[0] or "").startswith("PLAYING"):
                status("PLAYING")
            now = screen.preview()
            same, last = now == last, now
            if stable is not None and now != stable:
                changed = True
                kb.release(key["down"])
            if not same or None in now or GARBAGE in now:
                time.sleep(0.008); continue
            if changed:
                pair, nxt = stable[:2], now[:2]
                t = time.time()
                mine, theirs = screen.board(), screen.enemy()
                target, plan, defend = strategy.plan(mine, theirs)
                if defend or "PANIC" in plan:
                    window = DEFEND_TIME
                elif plan in ("BUILD", "OPEN") and bits(occupied(mine)) < 18:
                    window = BUILD_TIME
                else:
                    window = THINK_TIME
                budget = random.uniform(*window)
                x, r = think(mine, [pair, nxt, now[2:]], target, budget, defend)
                status(f"PLAYING - {plan} t{target} - {1000 * (time.time() - t):.0f} ms")

                human.react()
                taunt = plan == "FINISH" and human.rng.random() < TAUNT_CHANCE
                panic = PANIC_CHANCE * (PANIC_DANGER_MULT if defend else 1.0)
                for name in rotation_taps(r, human.rng, panic, taunt):
                    human.tap(name)

                down_started = human.move_to(x, mine, key["down"])
                if not down_started:
                    human.pre_drop()
                    kb.press(key["down"])

                changed = False
            stable = now
            time.sleep(0.008)
    finally:
        kb.release(key["down"])


def sim(games=5, turns=80, garbage=False):
    for g in range(games):
        random.seed(g)
        rnd = lambda: (random.randrange(4), random.randrange(4))
        board, q, chains, strategy = EMPTY, [rnd(), rnd(), rnd()], [], Strategy()
        for turn in range(turns):
            if garbage and turn % 10 == 9:
                for x in list(range(W)) * 2:
                    if height(occupied(board), x) < 12:
                        board = tuple(add(board, x, GARBAGE))
            target, _, defend = strategy.plan(board)
            move = think(board, q, target, BUDGET, defend)
            res = place(board, q.pop(0), move)
            if res is None:
                print("died at turn", turn); break
            board, chain = res
            if chain >= 2: chains.append(chain)
            q.append(rnd())
        print(f"game {g}: survived {turn + 1}, chains {chains}", flush=True)


if __name__ == "__main__":
    if "--overlay" in sys.argv: overlay()
    elif "--check" in sys.argv: check(sys.argv[-1])
    elif "--sim" in sys.argv: sim(garbage="--garbage" in sys.argv)
    else: play()