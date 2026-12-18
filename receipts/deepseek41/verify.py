"""Check synthetic responses against native output, including log probabilities."""
import json
import math
from pathlib import Path

def check_restart(d):
    def read(name):
        return json.loads((d/(name+'.json')).read_text())
    for one,two in [('native-a','off-a'),('native-follow','off-follow'),('native-a','save-a'),
                    ('native-follow','resume-a'),('save-b','edit')]:
        a,b=map(read,(one,two))
        assert a['prompt']==b['prompt'] and a['tokens']==b['tokens'],(one,two,'tokens')
        assert a['probs'] and a['probs']==b['probs'],(one,two,'probabilities')
        print(one,two,'token IDs and server top-five match')
    for name,code,prior in [('save-a','817',0),('save-b','390',0),('resume-a','817',292),
                            ('resume-b','390',292),('again-a','817',308),('edit','390',0)]:
        r=read(name)
        assert r['text'].startswith(code) and r['cache']==prior and r['new']==len(r['prompt'])-prior
        assert r['input']>256 and not r['truncated']
        print(name,code,'correct, reused',prior)

def check_speed(root):
    records = json.loads((root / "coding.json").read_text())
    assert set(records) == {"early", "r42", "control-cold", "turbo-cold",
                            "turbo-cold-repeat", "control-warm", "turbo-warm"}
    for name, row in records.items():
        t = row["timings"]
        assert row["digest"] == records["early"]["digest"] and row["finish"] == "stop"
        assert (t["cache_n"], t["prompt_n"], t["predicted_n"]) == (309, 85, 1008)
        assert (t["draft_n_accepted"], t["draft_n"]) == (608, 807)
        rate = (t["predicted_n"] - 1) * 1000 / t["predicted_ms"]
        assert math.isclose(rate, t["predicted_per_second"], rel_tol=1e-6)
        assert row["elapsed"] >= t["predicted_ms"] / 1000
        print(f"{name:20} {rate:.4f} tokens/s   {row['elapsed']:.2f} s total")


def check_parity(root):
    data = json.loads((root / "parity.json").read_text())
    left, right = data["control"], data["turbo"]
    assert len(left) == 14 and left.keys() == right.keys()
    for name, case in left.items():
        def stable(row):
            return {k: v for k, v in row.items() if k not in ("timings", "wall")}
        assert stable(case) == stable(right[name]), name
        for k in ("cache_n", "predicted_n", "draft_n_accepted", "draft_n"):
            assert case["timings"].get(k) == right[name]["timings"].get(k), (name, k)
    assert left["coding_logprobs"]["stream_n"] == 680
    assert left["A2"]["timings"]["cache_n"] == 33
    assert left["synth_reject"]["timings"]["draft_n_accepted"] == 0
    assert left["synth_mix"]["timings"]["draft_n_accepted"] == 22
    print("14 paired checks match")


def check_prefix(root):
    def rows(name):
        return [json.loads(line) for line in (root / name).read_text().splitlines()]
    assert [(r["recorded"], r["reused"]) for r in rows("rotation.jsonl")] == [(True, False), (False, True)] * 2
    warm = rows("live-warm.jsonl")
    assert len(warm) == 2
    for row in warm:
        assert row["exit"] == 0 and row["answer"] == row["requested"]
        assert row["reused"] == [454, 4893] and row["fresh"] == [23, 14]
    print("Prefix rotation and both OpenCode receipts match")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    root = Path(__file__).resolve().parent
    check_restart(root / "restart")
    check_speed(root)
    check_parity(root)
    check_prefix(root)
