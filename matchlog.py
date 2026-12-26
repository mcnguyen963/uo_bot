#!/usr/bin/env python3
"""Watches both boards on its own thread and writes one log per game, so it sees the opponent
even while the bot is busy thinking or pressing keys. Format: see GUIDE below.

python matchlog.py --replay logs/SESSION.zip            what would the bot see and do today in that session?
python matchlog.py --case logs/SESSION.zip 17 NAME      move 17 becomes a test: tests/cases/NAME.json
python matchlog.py --case logs/SESSION.zip x.png NAME   the same for a saved picture"""
import collections, json, os, queue, shutil, sys, tempfile, threading, time, traceback, zipfile
import numpy as np

RATE, IDLE_RATE = 0.05, 0.2     # seconds between looks: in a game / waiting for one
LOST_AFTER = 1.5                # game view gone this long = game over
COLLAPSE_AFTER = 1.2            # a full board vanishing without a chain this long = it fell (lost)
EMPTY_AFTER = 1.0               # both boards wiped this long = round reset
STILL_DEAD, STILL_QUIT = 5.0, 30.0      # nothing moves: with a full 3rd column / otherwise (pause, menu)
MAX_PROBLEMS, MAX_VIEWS = 25, 3         # pictures kept per session: problems / full-size views of each layout
SAME_AFTER = 0.45               # a board that grew this long ago without a change of the next box: three equal pairs
START_NOISE = 2.0               # the flash at the start of a round can look like puyos: no guessed pieces this early
MIN_PIECES = 3                  # shorter "games" are screen noise and are thrown away
LETTERS = "RYGBP#"

GUIDE = """# Puyo match logs (for the analysis agent)

One folder per session, and a zip of it once the bot is closed.
- `results.jsonl`: one line per game. Start here; open losses first. `vs` = opponent (given with --vs), `delay` = F6/F7 setting.
- `games/<id>.jsonl`: one JSON event per line. `t` = seconds since the game started.
- `games/<id>-*.png`: screen just before the end, at detection, and 2 s later.
- `moves.jsonl`: every move the bot made: `raw` = what each cell looked like (columns from the left, each from the bottom
  up; first the sure readings, then with the unsure ones), `board` = what it made of that, `misfit` = how badly the two
  match, `really` = where the last pair went if that was not the plan, `why`, `brain` = all numbers from the engine,
  `ask` = the rest of the question, `waited_ms` = from seeing the new pair to deciding. Lines with `e` are events:
  session (versions, computer), side (which board is mine and how that was found out), and problems: blind (board hidden),
  missed (pair landed elsewhere), unclear (reading does not fit), slow, idle.
- `pictures/`: `index.jsonl` describes them. `problem-*`: just before until just after a problem; `view-*`: the whole game
  at full size, to learn new designs from.
- `python matchlog.py --replay <zip>` reads and decides everything again with today's code and lists what changed.

Player 0 = left board (the bot), player 1 = opponent.
Boards: rows from top to bottom joined by "/", 6 characters each, left column first.
R Y G B P = colours, # = garbage, . = empty. Empty top rows are left out. The 13th row and the
death cell (3rd column, 12th row) are not read.

Events:
- start: bot settings and code checksums. `partial` = watching began mid-game.
- turn: a player finished a piece. `secs` = time since that player's previous piece,
  `pair` = the two colours (axis first), `board` = result after any chain,
  `chain`/`score`/`sent` = what it fired, `garbage_in` = garbage that landed.
  `via` = "next" (seen from the next box) or "board" (guessed from a board change, less reliable).
- chain: a chain starting; `before` is the board as it began to pop. `sent` ignores offsetting.
- bot: what the bot decided (`move_n` = its line in moves.jsonl, plan, move [column 0-5, rotation 0=up 1=right 2=down 3=left],
  incoming, think_ms, total_ms). `landed` = false means the PREVIOUS piece missed its target.
  `win` = chance to win by firing / by building on, in 1/1000. `force` = garbage I could send within
  3 pairs / in 6 pairs, then the same for the opponent (1v1 only). `secs_per_pair` = how fast each side plays.
- bot_on / bot_off: F8. While off, player 0 was a human.
- bot_idle: no new piece seen for 4 s, so the bot measured the screen again. Many of these = a reading problem.
- end: `result` for player 0 = win / loss / cancelled / unknown.
- correction: the user fixed the result by hand (overrides `end`).

Caveats: results are inferred from the boards (`confidence`, `evidence`), not read from a WIN/LOSE
screen. Screen reading can be wrong for a frame; check a surprising event against its neighbours.
"""


def count(b):
    return bin(b[0] | b[1] | b[2] | b[3] | b[4] | b[5]).count("1")


def column(b, x):
    return (((b[0] | b[1] | b[2] | b[3] | b[4] | b[5]) >> (16 * x)) & 0xFFFF).bit_length()


def rows(b):
    out = ["".join(next((LETTERS[c] for c in range(6) if b[c] >> (16 * x + y) & 1), ".") for x in range(6))
           for y in range(11, -1, -1)]
    while len(out) > 1 and out[0] == "......": out.pop(0)
    return "/".join(out)


def letters(pair):
    return "".join(LETTERS[c] for c in pair) if pair else None


class Player:
    def __init__(self):
        self.raw = self.box_raw = self.box = self.inplay = self.spawned = self.low = None
        self.settled = (0,) * 6
        self.n = self.busy = self.box_time = 0
        self.chain = self.score = self.sent = self.garbage = 0       # since the last turn
        self.times, self.chains, self.total_sent, self.received = [], [], 0, 0
        self.third = collections.deque(maxlen=60)                   # height of the 3rd column lately
        self.fell = False


class Tracker:
    """The game logic, without any screen: step(now, obs) with obs = (boards, next boxes) or None."""

    def __init__(self, folder, resolve, points, chain_step, meta=dict, shoot=None):
        self.folder, self.resolve, self.points, self.chain_step = folder, resolve, points, chain_step
        self.meta, self.shoot = meta, shoot or (lambda *a: None)
        self.games = os.path.join(folder, "games")
        os.makedirs(self.games, exist_ok=True)
        with open(os.path.join(folder, "README_FOR_AGENT.md"), "w") as f: f.write(GUIDE)
        self.file, self.id, self.last_id, self.armed, self.players = None, None, None, True, []
        self.fixes = {}

    def write(self, now, e, **data):
        if self.file:
            self.file.write(json.dumps({"e": e, "t": round(now - self.start, 2), **data}) + "\n")
            self.file.flush()

    def begin(self, now, partial):
        stamp, n = time.strftime("%Y%m%d-%H%M%S"), 1
        self.id = stamp
        while os.path.exists(os.path.join(self.games, self.id + ".jsonl")):
            n += 1
            self.id = f"{stamp}-{n}"
        self.file = open(os.path.join(self.games, self.id + ".jsonl"), "w")
        self.start = self.changed = now
        self.lost = self.wiped = None
        self.bot_moves, self.peak = 0, 0
        self.write(now, "start", id=self.id, clock=time.strftime("%Y-%m-%d %H:%M:%S"),
                   players=len(self.players), partial=partial, **self.meta())

    def step(self, now, obs):
        if obs is None:
            if not self.file:
                self.players, self.armed = [], True
            else:
                self.lost = self.lost or now
                if now - self.lost >= LOST_AFTER: self.end(now, "screen_left")
            return
        boards, boxes = obs
        if len(self.players) != len(boards):
            if self.file: self.end(now, "layout_changed")
            self.players = [Player() for _ in boards]
        if self.file: self.lost = None
        elif all(count(b) <= 2 for b in boards): self.armed = True

        changes = []
        for i, (p, b, box) in enumerate(zip(self.players, boards, boxes)):
            p.still, p.raw = b == p.raw, b
            if not p.still and self.file: self.changed = now
            steady, p.box_raw = box == p.box_raw, box
            if steady and box and None not in box and 5 not in box and box != p.box:
                old, p.box = p.box, box
                if old: changes.append((i, old))
            p.third.append(column(b, 2))

        if not self.file:
            filled = any(count(p.raw) >= 2 and p.still for p in self.players)
            if not (self.armed and (changes or filled)): return
            self.begin(now, any(count(b) > 4 for b in boards))
            for p in self.players: p.spawned = now

        for i, p in enumerate(self.players):
            b, have = p.raw, count(p.settled)
            gone = have >= 12 and count(b) <= have // 4 and now > p.busy + 1.0
            p.low = (p.low or now) if gone else None
            if gone:
                p.fell = now - p.low >= COLLAPSE_AFTER
                continue
            p.fell = False
            if not p.still: continue
            after, chain, score = self.resolve(b)
            if chain:
                if now >= p.busy:
                    sent = score // self.points(now - self.start)
                    p.chain, p.score, p.sent = max(p.chain, chain), p.score + score, p.sent + sent
                    p.chains.append(chain)
                    p.total_sent += sent
                    self.write(now, "chain", p=i, links=chain, score=score, sent=sent, before=rows(b))
                p.busy = now + chain * self.chain_step
                p.settled = after
            elif b != p.settled:
                more = count(b) > count(p.settled)
                landed = max(0, bin(b[5]).count("1") - bin(p.settled[5]).count("1"))
                p.garbage += landed
                p.received += landed
                p.settled = b
                # no readable next box for this player: a grown board is the only sign of a new piece
                if more and not landed and now - self.start > START_NOISE and (not p.box_time or now - p.box_time > 15) and now >= p.busy:
                    self.turn(now, i, None, "board")

        for i, old in changes:
            p = self.players[i]
            self.changed = p.box_time = now
            if p.low:       # the game goes on, so that was a chain I missed, not a fallen board
                p.settled, p.low, p.fell = p.raw, None, False
            if p.inplay: self.turn(now, i, p.inplay, "next")
            p.inplay, p.spawned = old[:2], now
        self.peak = max([self.peak] + [count(p.settled) for p in self.players])
        self.judge_end(now)

    def turn(self, now, i, pair, via):
        p = self.players[i]
        secs = round(now - (p.spawned or self.start), 2)
        p.n += 1
        p.times.append(secs)
        self.write(now, "turn", p=i, n=p.n, secs=secs, pair=letters(pair), board=rows(p.settled),
                   chain=p.chain, score=p.score, sent=p.sent, garbage_in=p.garbage, via=via)
        p.chain = p.score = p.sent = p.garbage = 0
        p.spawned = now

    def judge_end(self, now):
        ps = self.players
        if any(p.fell for p in ps): return self.end(now, "board_fell")
        wiped = self.peak >= 8 and all(count(p.raw) == 0 and now > p.busy + 2 for p in ps)
        self.wiped = (self.wiped or now) if wiped else None
        if wiped and now - self.wiped >= EMPTY_AFTER: return self.end(now, "boards_cleared")
        still = now - self.changed
        if still >= STILL_DEAD and any(p.third[-1] >= 11 for p in ps): return self.end(now, "froze_full_column")
        if still >= STILL_QUIT: self.end(now, "no_movement")

    def verdict(self):
        """-> result for player 0, confidence, evidence"""
        ps = self.players
        full = [i for i, p in enumerate(ps) if max(p.third, default=0) >= 11]
        fell = [i for i, p in enumerate(ps) if p.fell or p.low]
        owed = []
        for i, p in enumerate(ps):
            pending = sum(q.total_sent for q in ps if q is not p) - p.total_sent - p.received
            if len(ps) > 1 and pending >= max(1, 11 - column(p.settled, 2)) * 6: owed.append(i)
        evidence = {"full_3rd_column": full, "board_fell": fell, "lethal_garbage_pending": owed}
        for found, confidence in ((full, "high" if fell == full else "medium"), (fell, "medium"), (owed, "low")):
            if len(found) == 1: return ("loss" if found[0] == 0 else "win"), confidence, evidence
        if len(ps) == 1 and (full or fell): return "loss", "medium", evidence
        if not (full or fell or owed): return "cancelled", "medium", evidence
        return "unknown", "low", evidence

    def end(self, now, reason):
        if not self.file: return
        result, confidence, evidence = self.verdict()
        if max(p.n for p in self.players) < MIN_PIECES:
            self.file.close()
            os.remove(self.file.name)
        else:
            stats = [{"pieces": p.n, "secs_per_piece": round(sum(p.times) / len(p.times), 2) if p.times else None,
                      "max_chain": max(p.chains, default=0), "chains": p.chains,
                      "sent": p.total_sent, "received": p.received} for p in self.players]
            now_set = self.meta()                       # who it was and the delay at the end of the game
            summary = {"result": result, "vs": now_set.get("VS"), "delay": now_set.get("DELAY"), "confidence": confidence, "reason": reason,
                       "duration": round(now - self.start, 1), "bot_moves": self.bot_moves, "stats": stats}
            self.write(now, "end", evidence=evidence, final=[rows(p.settled) for p in self.players], **summary)
            self.file.close()
            self.save_result({"id": self.id, **summary})
            self.shoot(os.path.join(self.games, self.id))
            self.last_id = self.id
            speeds = " / ".join(f"{s['secs_per_piece']:.2f}" for s in stats if s["secs_per_piece"])
            print(f"Game {self.id}: {result.upper()} ({confidence}, {reason}), {summary['duration']:.0f} s, seconds per pair (left / right board): {speeds}")
        self.file, self.players, self.armed = None, [], False

    def save_result(self, line):
        with open(os.path.join(self.folder, "results.jsonl"), "a") as f: f.write(json.dumps(line) + "\n")

    def bot(self, now, info):
        if self.file and self.players:
            self.bot_moves += 1
            self.write(now, "bot", piece=self.players[0].n + 1, **info)

    def correct(self, result=None):
        if not self.last_id: return print("No finished game to correct yet.")
        if result is None:                              # F1: once = won, twice = lost, three times = cancelled
            times = self.fixes.get(self.last_id, 0)
            self.fixes = {self.last_id: times + 1}
            result = ("win", "loss", "cancelled")[times % 3]
        path = os.path.join(self.folder, "results.jsonl")
        with open(path) as f: lines = [json.loads(x) for x in f]
        for line in lines:
            if line["id"] == self.last_id: line.update(result=result, confidence="user")
        with open(path, "w") as f: f.writelines(json.dumps(x) + "\n" for x in lines)
        with open(os.path.join(self.games, self.last_id + ".jsonl"), "a") as f:
            f.write(json.dumps({"e": "correction", "result": result}) + "\n")
        print(f"Game {self.last_id}: result set to {result.upper()} by you.")


class Recorder:
    """Screen capture around the Tracker, on its own thread. All files are written by that thread."""

    def __init__(self, bot, meta, folder=None, like=None):
        """bot = the puyobot module; like = its Screen, whose measurements are used here too."""
        self.b, self.meta, self.like = bot, meta, like
        self.folder = folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        self.inbox, self.stopping = queue.Queue(), threading.Event()
        self.recent, self.later, self.kept = collections.deque(maxlen=6), None, 0
        self.problems, self.last_problem, self.views = 0, 0.0, collections.Counter()
        self.fresh = collections.deque(maxlen=60)               # for the bot: every new "next" box of the opponent
        self.box, self.size, self.grown, self.told_at, self.less = (None, None), 0, None, 0.0, 0
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    # safe to call from any thread
    def decision(self, info): self.inbox.put(("bot", info))
    def note(self, event): self.inbox.put(("note", event))
    def correct(self, result=None): self.inbox.put(("correct", result))
    def frames(self, why, move, album): self.inbox.put(("frames", (why, move, album)))

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=15)
        path = pack(self.folder)
        if path: print("Log of this session, one file to send:", path)

    def resolve(self, board):
        return self.b.rules_resolve(board)

    def watch(self, box, board, now):
        """Two equal looks in a row = a real change of the opponent's next box. After three equal pairs in a row it looks
        the same as before: then the board, two puyos larger for a while, says that a pair was placed."""
        before, told = self.box
        good = box == before and box and None not in box and 5 not in box
        n = count(board)
        if good and box != told:
            self.fresh.append(box)
            told, self.told_at, self.size, self.grown, self.less = box, now, n, None, 0
        elif now - self.told_at < 0.3: self.size = max(self.size, n)        # single looks can miss a puyo
        elif good and box[:2] == box[2:]:
            self.less = self.less + 1 if n < self.size else 0
            if n == self.size + 2:
                self.grown = self.grown or now
                if now - self.grown >= SAME_AFTER:
                    self.fresh.append(box)
                    self.told_at, self.size, self.grown = now, n, None
            elif n >= self.size or self.less > 5: self.size, self.grown = n, None       # garbage, or a chain
        self.box = box, told

    def look(self, screen):
        if self.like and not screen.follow(self.like): return None      # the bot has not found the game yet
        if screen.layout is None and not screen.detect(): return None
        screen.grab_all()
        if not screen.detect(): return None
        lay = screen.layout
        boards, boxes = [screen.board()], [screen.preview("next")]
        for r in lay["enemies"][:1]:
            dx, dy, score = screen.locate(r)
            boards.append(screen.board(r, (dx, dy) if score >= 0.4 else None))
            boxes.append(screen.preview("enemy_next") if lay["enemy_next"] else None)
        return boards, boxes

    def picture(self, screen):
        screen.grab_all()
        return np.ascontiguousarray(screen.img[::4, ::4, 2::-1])

    def store(self, name, img, step, **info):
        """One picture for pictures/, with everything needed to read it again."""
        folder = os.path.join(self.folder, "pictures")
        os.makedirs(folder, exist_ok=True)
        self.png(np.ascontiguousarray(img[::step, ::step, 2::-1]), os.path.join(folder, name))
        with open(os.path.join(folder, "index.jsonl"), "a") as f: f.write(json.dumps({"file": name, "step": step, **info}) + "\n")

    def trouble(self, why, move, album):
        if self.problems >= MAX_PROBLEMS or time.time() - self.last_problem < 2: return
        self.problems, self.last_problem = self.problems + 1, time.time()
        for i, (at, img, seen) in enumerate(album):          # the one from about when it happened at full size
            step = 1 if i == max(0, len(album) - 3) else 2
            self.store(f"problem-{self.problems:02}-{why}-{i + 1}.png", img, step, why=why, move=move, time=round(at, 3), seen=seen,
                       **reading(img[::step, ::step], step, seen))

    def view(self, screen, boards):
        """A few pictures of the whole game at full size, once both boards have something on them."""
        key = screen.layout["name"]
        if self.views[key] >= MAX_VIEWS or min(map(count, boards)) < 10 + 8 * self.views[key]: return
        self.views[key] += 1
        self.store(f"view-{key}-{self.views[key]}.png", screen.img, 1, why="view", time=round(time.time(), 3), seen=screen.seen(),
                   **reading(screen.img, 1, screen.seen()))

    def png(self, img, path):
        import mss.tools
        mss.tools.to_png(img.tobytes(), (img.shape[1], img.shape[0]), output=path)

    def shoot(self, stem):
        if self.recent:
            self.png(self.recent[0], stem + "-before.png")
            self.png(self.recent[-1], stem + "-end.png")
        self.recent.clear()
        self.later = (time.time() + 2.0, stem + "-after.png")

    def drain(self, tracker):
        while not self.inbox.empty():
            kind, value = self.inbox.get()
            if kind == "bot": tracker.bot(time.time(), value)
            elif kind == "note": tracker.write(time.time(), value)
            elif kind == "frames": self.trouble(*value)
            else: tracker.correct(value)

    def run(self):
        try:
            import mss
            sct = mss.mss()
            mon = sct.monitors[1]
            screen = self.b.Screen(mon["width"], mon["height"], sct=sct)
            tracker = Tracker(self.folder, self.resolve, self.b.points_per_garbage, self.b.CHAIN_STEP,
                              self.meta, self.shoot)
        except Exception:
            traceback.print_exc()
            return print("Match logger could not start; the bot still plays.")
        failed = False
        while not self.stopping.is_set():
            began = time.time()
            try:
                obs = self.look(screen)
                if obs and len(obs[1]) > 1: self.watch(obs[1][1], obs[0][1], began)
                if obs and tracker.file: self.view(screen, obs[0])
                if tracker.file and began - self.kept >= 0.5:
                    self.recent.append(self.picture(screen))
                    self.kept = began
                tracker.step(began, obs)
                self.drain(tracker)
                if self.later and began >= self.later[0]:
                    self.png(self.picture(screen), self.later[1])
                    self.later = None
            except Exception:
                if not failed: traceback.print_exc()        # once; never take the bot down
                failed = True
            wait = RATE if tracker.file else IDLE_RATE
            self.stopping.wait(max(0.005, wait - (time.time() - began)))
        self.drain(tracker)
        tracker.end(time.time(), "program_stopped")


def pack(folder):
    """Zips a session folder. -> path of the zip, or None if nothing was played."""
    moves = os.path.join(folder, "moves.jsonl")
    if not os.path.exists(moves) or sum(1 for _ in open(moves)) < 3: return None
    try: return shutil.make_archive(folder, "zip", os.path.dirname(folder), os.path.basename(folder))
    except OSError as e: print("Could not zip the log:", e)


def codes(line): return [LETTERS.find(c) for c in line]


def reading(img, step, seen):
    """What the reader says about a picture of which every step-th pixel was kept."""
    import screen
    s = screen.again(img, seen, step)
    if not s: return {"raw": None, "next": None}
    show = lambda cells: "".join("." if c is None or c < 0 else LETTERS[c] for c in cells)
    return {"raw": [show(c) for c in s.raw()], "next": show(s.preview())}


def load(path):
    """-> folder of a session, unpacked first if it is a zip"""
    if os.path.isdir(path): return path
    out = tempfile.mkdtemp()
    with zipfile.ZipFile(path) as z: z.extractall(out)
    found = [d for d, _, files in os.walk(out) if "moves.jsonl" in files]
    if not found: sys.exit("No moves.jsonl in " + path)
    return found[0]


def lines(path):
    if not os.path.exists(path): return []
    with open(path) as f: return [json.loads(x) for x in f if x.strip()]


def read_again(b, last, now):
    """One move of moves.jsonl: what does today's code make of the same cells? -> board, what really happened, misfit"""
    before, pair, move = b.from_cells(last["board"]), tuple(last["pair"]), tuple(last["move"])
    board, really, misfit = b.track([codes(r) for r in now["raw"]], before, pair, move, tuple(now["pair"]), now.get("sign") == "yes")
    after, chain, _ = b.rules_place(before, pair, move)
    return b.keep_hidden(board, {"board": after, "chain": chain}), really, misfit


def decide_again(b, now, **how):
    ask = now["ask"]
    other = lambda o: o and (tuple(o[0]), o[1], o[2], [tuple(p) for p in o[3]])
    return b.decide(b.from_cells(now["board"]), [tuple(p) for p in ask["pairs"]], now["incoming"], now["turns"],
                    [other(o) for o in ask["foes"]], other(ask["mate"]), line=(ask["line"][0], [tuple(p) for p in ask["line"][1]]) if "line" in ask else (0, []),
                    clears=tuple(ask["clears"]), seed=1, **how)


def replay(path):
    """Does a whole session again with today's code and lists every difference."""
    import puyobot as b
    from PIL import Image
    folder = load(path)
    log = lines(os.path.join(folder, "moves.jsonl"))
    moves = [x for x in log if "board" in x]
    for x in log:
        if "e" in x: print({k: v for k, v in x.items() if k != "code"})
    seen = changed = other = 0
    for last, now in zip([None] + moves, moves):
        if last and now["misfit"] is not None and now["n"] == last["n"] + 1:
            board, really, misfit = read_again(b, last, now)
            seen += 1
            if b.to_cells(board) != now["board"]:
                changed += 1
                print(f"move {now['n']}: read differently now (misfit {now['misfit']:.1f} -> {misfit:.1f})")
        move, plan, out = decide_again(b, now)
        if list(move) != now["move"]:
            other += 1
            print(f"move {now['n']}: was {now['move']} {now['why']}; now {list(move)} {b.explain(plan, out, now['incoming'], now['turns'])}")
    print(f"{seen} boards read again, {changed} differ; {len(moves)} decisions made again, {other} differ "
          "(close calls that were played out differ sometimes: the draws are random)")
    pictures = lines(os.path.join(folder, "pictures", "index.jsonl"))
    for p in pictures:
        img = np.asarray(Image.open(os.path.join(folder, "pictures", p["file"])).convert("RGB"))[:, :, ::-1]
        now = reading(img, p["step"], p["seen"])
        if [now["raw"], now["next"]] != [p["raw"], p["next"]]: print(p["file"], "reads differently now")
    print(len(pictures), "pictures read again")


def case(path, which, name):
    """Turns a move or a picture into a test. It expects what was logged: correct "want" by hand if that was the bug."""
    folder, out = load(path), os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "cases")
    os.makedirs(out, exist_ok=True)
    if which.endswith(".png"):
        p = next(p for p in lines(os.path.join(folder, "pictures", "index.jsonl")) if p["file"] == which)
        shutil.copy(os.path.join(folder, "pictures", which), os.path.join(out, name + ".png"))
        data = {"picture": name + ".png", "seen": p["seen"], "step": p["step"], "want": {"raw": p["raw"], "next": p["next"]}}
    else:
        moves = {x["n"]: x for x in lines(os.path.join(folder, "moves.jsonl")) if "board" in x}
        now, last = moves[int(which)], moves[int(which) - 1]
        data = {"last": {k: last[k] for k in ("board", "pair", "move")}, "now": {k: now[k] for k in ("raw", "pair", "sign")},
                "want": {"board": now["board"], "really": now["really"]}}
    with open(os.path.join(out, name + ".json"), "w") as f: json.dump(data, f, indent=1)
    print("Written:", os.path.join(out, name + ".json"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--replay"] and len(sys.argv) == 3: replay(sys.argv[2])
    elif sys.argv[1:2] == ["--case"] and len(sys.argv) == 5: case(*sys.argv[2:])
    else: print(__doc__)