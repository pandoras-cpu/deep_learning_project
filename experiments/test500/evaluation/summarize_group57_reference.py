"""Validate complete Test500 results and calculate paired coverage contrasts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from evaluate_group57_reference import MODELS, references, inputs, summarize


def interval(deltas, seed=57):
    rng = random.Random(seed)
    values = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(5000))
    return [values[124], values[4874]]


def report(path):
    cache, diagnostics, answers = inputs()
    gold = references(cache, diagnostics, Path("ePQA_official_test.csv"))
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    expected = [r["qid"] for r in cache]
    assert [r["qid"] for r in rows] == expected and len(set(expected)) == 500
    for row in rows:
        qid = row["qid"]
        assert set(row["grades"]) == set(MODELS)
        assert [t[0] for t in row["targets"]] == gold[qid][0]
        assert row["evidence"] == gold[qid][1]
        for model, g in row["grades"].items():
            assert all(0 <= k < len(row["targets"]) for k in g["covered"])
            assert not (g["abstain"] and g["covered"])
            observed = Counter(s["status"] for s in g["claim_judgments"])
            assert all(observed[k] == g[k] for k in ("supported", "unsupported", "uncertain"))
            assert not (model == "Baseline" and observed)
    ret = dict(Counter(d["bucket"] for d in diagnostics.values()))
    results = summarize(rows)
    full = [r for r in rows if r["targets"]]
    partial = [r for r in rows if any(e["label"] > 0 and e["official_answer"] for e in r["evidence"])]
    assert len(full) == ret["top3_has_label2"] == 378
    for m,g in results.items():
        g["refusal_n_at_least_partial"] = sum(r["grades"][m]["abstain"] for r in partial)
        g["at_least_partial"] = len(partial)
        g["coverage_undefined_questions"] = len(rows)-len(full)
        g["coverage_rate"] = g["coverage_hits"]/len(full)
        g["over_abstention_rate"] = g["answerable_refusals"]/len(full)
        g["ucr_rate"] = g["ucr_num"]/g["ucr_den"] if g["ucr_den"] else None
        if g["ucr_den"]:
            g["ucr_if_uncertain_unsupported"] = (g["ucr_num"]+g["uncertain_claims"])/(g["ucr_den"]+g["uncertain_claims"])
    contrasts = {}
    for a,b in [("Baseline","A"),("A","B"),("B","C")]:
        d = [int(bool(r["grades"][b]["covered"])) - int(bool(r["grades"][a]["covered"])) for r in full]
        contrasts[f"{b} minus {a}"] = {"gain_questions": d.count(1), "loss_questions": d.count(-1),
                                       "delta": sum(d)/len(d), "paired_bootstrap_95pct": interval(d)}
    same = sum(answers["B"][qid]["answer"] == answers["C"][qid]["answer"] for qid in expected)
    return dict(results=results, retrieval=ret, reference_coverage_paired=contrasts, B_C_exact_same_answers=same)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scores",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    s=json.dumps(report(args.scores),ensure_ascii=False,indent=2)
    if args.out:
        args.out.write_text(s+"\n",encoding="utf-8")
    print(s)
