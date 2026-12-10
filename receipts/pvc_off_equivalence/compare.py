"""Compare upstream vs patched result files: compare.py UP.json PATCHED.json -> prints rows and a verdict."""
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
rows, ok = [], True
def cmp(label, x, y):
    global ok
    same = (x["text"], x["prompt_n"], x["cache_n"]) == (y["text"], y["prompt_n"], y["cache_n"])
    ok &= same
    rows.append(f"{label:24} prompt_n/cache_n upstream {x['prompt_n']}/{x['cache_n']}  patched {y['prompt_n']}/{y['cache_n']}  text {'SAME' if x['text'] == y['text'] else 'DIFFERENT'}  -> {'SAME' if same else 'DIFFERENT'}")
cmp("plain", a["plain"], b["plain"]); cmp("system", a["system"], b["system"])
for i, (x, y) in enumerate(zip(a["conversation"], b["conversation"])): cmp(f"conversation turn {i+1}", x, y)
for x, y in zip(a["interleaved"], b["interleaved"]): cmp(f"interleaved {x['conv']}{x['step']}", x, y)
cmp("with session_id", a["with_session_id"], b["with_session_id"])
print("\n".join(rows))
print("log slot selection, upstream:", a["log_slot_selection"])
print("log slot selection, patched: ", b["log_slot_selection"])
print("VERDICT:", "IDENTICAL" if ok else "DIFFERENT")
sys.exit(0 if ok else 1)
