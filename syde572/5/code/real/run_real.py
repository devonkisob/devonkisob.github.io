"""Run every configuration in the assignment through the real simple_rl demos (via capture.py).

usage: python run_real.py <python with simple_rl installed> <simple_rl/examples dir>
Writes screenshots/plots to ../../media/real/, console output to log.txt, parsed numbers to results.json.
"""
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

PY, EX = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "..", "..", "media", "real")
os.makedirs(MEDIA, exist_ok=True)
VI = os.path.join(EX, "value_iteration_update_viz_example.py")
QL = os.path.join(EX, "q_learning_viz_example.py")

WORLD = ["-w", "4", "-H", "4", "-il", "(1,1)", "-gl", "[(4,4)]", "-ll", "[(4,3)]", "-W", "[(1,2)]"]
BLOCKED = ["-w", "4", "-H", "4", "-il", "(1,1)", "-gl", "[(4,4)]", "-ll", "[]", "-W", "[(1,2),(2,1),(2,2)]"]
Q_WALLS = ("[(2, 1), (3, 1), (4, 1), (10, 1), (6, 2), (7, 2), (8, 2), (9, 2), (10, 2), (1, 3), (2, 3), (4, 3), "
           "(1, 4), (2, 4), (4, 4), (5, 4), (6, 4), (10, 4), (1, 5), (4, 5), (5, 5), (6, 5), (7, 5), (9, 5), "
           "(10, 5), (1, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6), (10, 6), (1, 7), (7, 7), (8, 7), "
           "(9, 7), (10, 7), (4, 8), (5, 8), (7, 8), (1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (7, 9), (9, 9), "
           "(10, 9), (1, 10), (2, 10), (3, 10), (9, 10), (10, 10), (1, 2), (2, 2)]")

runs = []
for g in ("0.95", "0.9", "0.7", "0.1", "0.001", "1"):
    runs.append((f"vi_gamma_{g}", VI, WORLD + ["-g", g]))
runs.append(("vi_gamma_1_blocked", VI, BLOCKED + ["-g", "1"]))
for d in ("1", "0.1", "0.01", "0.001", "0.0001"):
    runs.append((f"vi_delta_{d}", VI, WORLD + ["-d", d]))
runs.append(("vi_blocked", VI, BLOCKED))
for n in (5, 10, 15, 20, 25):
    for rep in range(3):
        runs.append((f"vi_size_{n}_{rep}", VI, ["-w", str(n), "-H", str(n)]))
runs.append(("q_policy", QL, ["-m", "policy"]))
for name, extra in [("default", []), ("epsilon_0.01", ["-ep", "0.01"]), ("epsilon_0.5", ["-ep", "0.5"]),
                    ("epsilon_0.99", ["-ep", "0.99"]), ("epsilon_1", ["-ep", "1"]), ("epsilon_0", ["-ep", "0"]),
                    ("alpha_0.01", ["-a", "0.01"]), ("alpha_0.5", ["-a", "0.5"]), ("alpha_0.99", ["-a", "0.99"]),
                    ("softmax", ["-ex", "softmax"]), ("anneal", ["-an"]), ("blocked", ["-W", Q_WALLS])]:
    runs.append((f"q_{name}", QL, ["-m", "agent"] + extra))

results, log = {}, []
for name, script, args in runs:
    work = tempfile.mkdtemp(prefix="srl_")          # the library writes results/ into the cwd
    keep = not re.match(r"vi_size_\d+_[12]$", name)  # one screenshot per grid size is enough
    out = os.path.join(MEDIA, f"{name}.png") if keep else os.path.join(work, "frame.png")
    p = subprocess.run([PY, os.path.join(HERE, "capture.py"), script, out] + args, cwd=work,
                       capture_output=True, text=True)
    text = "\n".join(l for l in (p.stdout + p.stderr).splitlines() if not l.startswith("Warning:"))
    shown = [l for l in text.splitlines() if not l.startswith("Showing history")]
    hist = re.findall(r"Showing history (\d+) of (\d+)", text)
    log.append(f"$ python {shlex.join([os.path.basename(script)] + args)}\n" + "\n".join(shown[-25:])
               + (f"\n[{hist[-1][1]} iterations shown]" if hist else "") + "\n")
    r = {}
    if m := re.search(r"Took ([\d.]+) seconds", text):
        r["seconds"] = float(m.group(1))
    if hist:
        r["iterations"] = int(hist[-1][1])
    for agent, val in re.findall(r"\t(\S+):\s*(-?[\d.]+)\s*\(conf_interv", text):
        r[agent] = float(val)
    results[name] = r
    print(name, r, flush=True)

json.dump(results, open(os.path.join(HERE, "results.json"), "w"), indent=1)
open(os.path.join(HERE, "log.txt"), "w").write("\n".join(log))
