# Puyo match logs (for the analysis agent)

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
