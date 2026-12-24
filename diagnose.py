"""Run on the Mac: python3 diagnose.py   (changes nothing)"""
import ctypes, platform, random, subprocess
import puyobot as p

print(platform.platform(), platform.machine(), platform.python_version())
print(subprocess.check_output(["c++", "--version"], text=True).strip())

def game(label, threads):
    rng, b, best = random.Random(3), p.EMPTY, 0
    q = [(rng.randrange(4), rng.randrange(4)) for _ in range(60)]
    for n in range(45):
        move, plan, _ = p.decide(b, q[n:n + 3], seed=n, threads=threads)
        b, chain, _ = p.rules_place(b, q[n], move)
        best = max(best, chain)
        if chain < 0 or chain >= 6: break
    print(f"{label}: best {best}, stopped at piece {n}, chain {chain}, {plan}", flush=True)

p.engine()
game("normal build, all threads", p.THREADS)
game("normal build, 1 thread", 1)
for opt in ("-O1", "-O0"):
    lib = f"/tmp/brain{opt}.so"
    subprocess.check_call(["c++", "-std=c++17", opt, "-shared", "-fPIC", "-pthread", "brain.cpp", "-o", lib])
    p.brain = ctypes.CDLL(lib)
    game(f"{opt} build", p.THREADS)
