"""Format check: a pretend model that reads ONLY the prompt text and applies the queue rule.
It is a test of the prompt (is everything needed visible?), never an entry.
    python streams/train_it/oracle.py --split dev --maya full
"""
import json, re, sys, runpy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import streams.train_it.lists_llm as L

def read(prompt):
    blocks = prompt.split("\n\n")
    def qs(b):
        return {ln.split(":")[0]: ln.split(":")[1].split() for ln in b.split("\n")[1:] if ln.split(":")[0] in L.QUEUES}
    past = [b for b in blocks if b.startswith("PAST REQUEST")]
    new = [b for b in blocks if b.startswith("NEW REQUEST")][0]
    def hits(name):
        return sum(sorted(qs(b)[name][:len(b.split("APPROVED: ")[1].split())]) == sorted(b.split("APPROVED: ")[1].split()) for b in past)
    habit = max(L.QUEUES, key=hits)   # the queue that fits the most past plans
    n = int(re.search(r"headcount (\d+)", new).group(1))
    return json.dumps({"habit": habit, "assigned": qs(new)[habit][:n]})

L.chat = lambda s, p, schema=None: (read(p), 0, 0)
args = sys.argv[1:]
sys.argv = ["ctr.run", "--drafter", "streams.train_it.lists_llm:draft"] + args
runpy.run_module("ctr.run", run_name="__main__")
