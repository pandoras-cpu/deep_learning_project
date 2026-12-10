"""Finalize a scored run with polarity vetoes and canonical exact-reference matches."""
import argparse
from pathlib import Path
import re
import json

from evaluate_group57_reference import inputs, MODELS, semantic, polarity


def canonical(text):
    text = semantic(text)
    text = re.sub(r"^(?:yes|no)[.,!:;]\s+(?=[a-z])", "", text)
    text = semantic(text)
    text = re.sub(r"\b(?:can not|can't)\b", "cannot", text)
    return re.sub(r"[^a-z0-9.]+", " ", text).strip(". ")


def finalize(source, output):
    cache, _, answers=inputs()
    rows=[json.loads(l) for l in source.read_text().splitlines() if l]
    assert len(rows)==500 and [r["qid"] for r in rows]==[r["qid"] for r in cache]
    with output.open("x", encoding="utf-8") as f:
        for r in rows:
            qid=r["qid"]
            for m in MODELS:
                g=r["grades"][m]
                raw_pol=polarity(answers[m][qid]["answer"].strip())
                can=canonical(g["answer_text_used"])
                initial=set(g["covered"])
                found=[]
                for i,t in enumerate(r["targets"]):
                    rp=polarity(t[0])
                    if not can or g["abstain"] or (raw_pol and rp and raw_pol!=rp):
                        continue
                    if i in initial or can == canonical(t[0]):
                        found.append(i)
                g["covered"]=found
                g["nli_covered_pre_filter"]=sorted(initial)
            print(json.dumps(r,ensure_ascii=False),file=f)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    finalize(a.input,a.output)
