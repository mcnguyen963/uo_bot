#!/usr/bin/env python3
"""Watches both boards on its own thread and writes one log per game, so it sees the opponent
even while the bot is busy thinking or pressing keys. Format: see GUIDE below."""
import collections, json, os, queue, threading, time, traceback
import numpy as np

RATE, IDLE_RATE = 0.05, 0.2     # seconds between looks: in a game / waiting for one
LOST_AFTER = 1.5                # game view gone this long = game over
COLLAPSE_AFTER = 1.2            # a full board vanishing without a chain this long = it fell (lost)
EMPTY_AFTER = 1.0               # both boards wiped this long = round reset
STILL_DEAD, STILL_QUIT = 5.0, 30.0      # nothing moves: with a full 3rd column / otherwise (pause, menu)
MIN_PIECES = 3                  # shorter "games" are screen noise and are thrown away
LETTERS = "RYGBP#"

GUIDE = """# Puyo match logs (for the analysis agent)

- `results.jsonl`: one line per game. Start here; open losses first.
- `games/<id>.jsonl`: one JSON event per line. `t` = seconds since the game started.
- `games/<id>-*.png`: screen just before the end, at detection, and 2 s later.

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
- bot: what the bot decided (plan, move [column 0-5, rotation 0=up 1=right 2=down 3=left],
  incoming, think_ms, total_ms). `landed` = false means the PREVIOUS piece missed its target.
- bot_on / bot_off: F8. While off, player 0 was a human.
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
                if more and not landed and (not p.box_time or now - p.box_time > 15) and now >= p.busy:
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
            summary = {"result": result, "confidence": confidence, "reason": reason,
                       "duration": round(now - self.start, 1), "bot_moves": self.bot_moves, "stats": stats}
            self.write(now, "end", evidence=evidence, final=[rows(p.settled) for p in self.players], **summary)
            self.file.close()
            self.save_result({"id": self.id, **summary})
            self.shoot(os.path.join(self.games, self.id))
            self.last_id = self.id
            print(f"Game {self.id}: {result.upper()} ({confidence}, {reason}), {summary['duration']:.0f} s")
        self.file, self.players, self.armed = None, [], False

    def save_result(self, line):
        with open(os.path.join(self.folder, "results.jsonl"), "a") as f: f.write(json.dumps(line) + "\n")

    def bot(self, now, info):
        if self.file and self.players:
            self.bot_moves += 1
            self.write(now, "bot", piece=self.players[0].n + 1, **info)

    def correct(self, result):
        if not self.last_id: return print("No finished game to correct yet.")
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

    def __init__(self, bot, meta, folder=None):
        """bot = the puyobot module."""
        self.b, self.meta = bot, meta
        self.folder = folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        self.inbox, self.stopping = queue.Queue(), threading.Event()
        self.frames, self.later, self.kept = collections.deque(maxlen=6), None, 0
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    # safe to call from any thread
    def decision(self, info): self.inbox.put(("bot", info))
    def note(self, event): self.inbox.put(("note", event))
    def correct(self, result): self.inbox.put(("correct", result))

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=3)

    def resolve(self, board):
        return self.b.rules_resolve(board)

    def look(self, screen):
        if screen.layout is None and not screen.detect(): return None
        screen.grab(screen.area(2383))
        if not screen.detect(): return None
        lay = screen.layout
        rects = [None] + lay.get("enemies", [])[:1]
        boards = [screen.board(r) for r in rects]
        boxes = [screen.preview("next")]
        if len(rects) > 1: boxes.append(screen.preview("enemy_next") if "enemy_next" in lay else None)
        return boards, boxes

    def picture(self, screen):
        screen.grab(screen.area(2383))
        return np.ascontiguousarray(screen.img[::4, ::4, 2::-1])

    def png(self, img, path):
        import mss.tools
        mss.tools.to_png(img.tobytes(), (img.shape[1], img.shape[0]), output=path)

    def shoot(self, stem):
        if self.frames:
            self.png(self.frames[0], stem + "-before.png")
            self.png(self.frames[-1], stem + "-end.png")
        self.frames.clear()
        self.later = (time.time() + 2.0, stem + "-after.png")

    def drain(self, tracker):
        while not self.inbox.empty():
            kind, value = self.inbox.get()
            if kind == "bot": tracker.bot(time.time(), value)
            elif kind == "note": tracker.write(time.time(), value)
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
                if tracker.file and began - self.kept >= 0.5:
                    self.frames.append(self.picture(screen))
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
