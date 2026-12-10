"""Reproducible Test500 automatic evaluation with official evidence-linked answers."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import html
import json
import re
import time
import unicodedata

from grade_group57_test500 import ROOT, FILES, inputs, read, sha

MODEL = ROOT / "models/eval_nli_deberta"
MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
CONFIDENCE = 0.50
MODELS = ["Baseline", "A", "B", "C"]
REFUSAL = re.compile(r"""\b(?:i\s+(?:(?:am|'m)\s+(?:not sure|unable|uncertain|sorry)|(?:cannot|can't|could not|couldn't|am unable to)\s+(?:confirm|tell|determine|verify|answer|find|say|provide|give)|(?:do not|don't)\s+(?:know|have (?:enough|any|specific|that)|see (?:any|a))|need (?:some |more |additional )?(?:information|details|context))|(?:the\s+)?(?:provided\s+|available\s+|given\s+|supplied\s+)?(?:evidence|passages?|information|description|details|text|context|specifications|sources?|documents?)\s+(?:(?:provided|given|supplied)\s+)?(?:does not|doesn't|do not|don't|did not|didn't|is insufficient to|is not enough to)\s+(?:say|mention|indicate|specify|provide|confirm|state|include|address|answer|list|give|show|determine)|(?:there is|there's)\s+(?:no|not enough|insufficient)\s+(?:specific\s+|available\s+|supporting\s+)?(?:information|evidence|mention|details|data)|(?:it is|it's)\s+(?:not (?:clear|stated|specified|mentioned)|unclear|unknown|impossible to (?:tell|determine|confirm))|(?:not|never)\s+(?:stated|specified|mentioned|clear|provided|addressed|available)\s+(?:in|from|by)|(?:cannot|can't|unable to)\s+(?:be\s+)?(?:confirm(?:ed)?|determin(?:e|ed)|verif(?:y|ied))|(?:not enough|insufficient)\s+(?:information|evidence|details)|(?:no (?:supporting |specific )?(?:evidence|information)|not (?:stated|specified|mentioned))\s*[.!]?$)""", re.I | re.X)
ADVICE = re.compile(r"""^(?:i\s+(?:recommend|suggest|would recommend|would suggest|advise)|(?:you\s+)?(?:may|might|could|should|can|would)\s+(?:want to\s+|need to\s+)?(?:check|contact|look|ask|refer|visit|consult|provide|share|specify|consider|try)|(?:please |to (?:be sure|confirm|find out),? )?(?:check|contact|provide|share|specify|consult|look for|refer to|ask)|for (?:more|accurate|specific|further) (?:information|details)|if you (?:have|provide|can|need|could|would|are)|can you (?:provide|share|specify)|could you (?:provide|share|specify|tell)|let me know|sorry[.!]?$|hope this helps|thank you|thanks|for (?:the )?(?:most )?accurate)\b""", re.I | re.X)
POLARITY = re.compile(r"^(yes|no)(?=$|[.,!;:\s])", re.I)
REFUSAL_IF = re.compile(r"^(?:the answer is not (?:in|available)|no answer (?:is |was )?(?:provided|available)|(?:not|nothing) (?:stated|specified|mentioned)|please provide (?:the |a )?(?:product|model))\b", re.I)
CITATION = re.compile(r"\[(?:Evidence\s*|E)\s*\d+\]|<\/?(?:think|answer)>", re.I)
REFUSAL = re.compile(REFUSAL.pattern + r"|\b(?:i\s+(?:am|'m)\s+(?:not sure|unable|uncertain|sorry)|(?:it is|it's) not (?:stated|specified|mentioned|clear)|(?:there's|there is) no mention|without (?:more|specific|additional) (?:details|information|context))\b", re.I)
REFUSAL = re.compile(REFUSAL.pattern + r"|\b(?:i(?: am|'m) (?:not sure|unable|uncertain|sorry)|i need (?:that|this|more|additional) information|(?:does not|doesn't|did not) contain information|(?:can(?:not|'t)|could(?:n't| not)) give (?:an? )?(?:accurate|exact|definitive)|(?:i do not|i don't) have confirmation)\b", re.I)
ADVICE = re.compile(ADVICE.pattern + r"|^(?:(?:it's|it is|it might be) (?:best|better) to|(?:could|can|would) you(?: please)? (?:provide|share|specify|tell|describe)|(?:without (?:that|this)),? i (?:can(?:not|'t)|could(?:n't| not)))\b", re.I)


def clean(s):
    s = unicodedata.normalize("NFKC", html.unescape(s or "")).translate(str.maketrans("’‘“”", "''\"\""))
    return " ".join(CITATION.sub("", s).split()).strip()


def clauses(s):
    s = re.sub(r"\s*\n\s*(?:[-*•]|\d+[.)])?\s*", "\n", s)
    s = re.sub(r"(?i)\b(?:e\.g\.|i\.e\.|etc\.|in\.(?=\s+\d))", lambda m: m[0].replace(".", "․"), s)
    parts = re.split(r"\n+|(?<=[!?;])\s+(?=[A-Za-z0-9])|(?<=\.)\s+(?=[A-Za-z])|,\s+(?=(?:but|however)\s+)", s)
    return [clean(part.replace("․", ".")).strip("* ") for part in parts if clean(part)]


def statements(answer):
    parts = clauses(answer)
    refusal = any(REFUSAL.search(p) or REFUSAL_IF.search(p) for p in parts)
    product = []
    for p in parts:
        p = re.sub(r"^(?:but|however|therefore|unfortunately)[,:]?\s+", "", p, flags=re.I)
        if REFUSAL.search(p) or REFUSAL_IF.search(p) or ADVICE.search(p) or p.endswith(":"):
            continue
        if p.endswith("?"):
            continue
        if re.fullmatch(r"(?i)(?:yes|no)[.!]?", p) and len(parts) > 1 and not refusal:
            continue  # Avoid counting an isolated yes/no and the explanation twice.
        if p.casefold() not in {x.casefold() for x in product}:
            product.append(p)
    if refusal and product and all(re.fullmatch(r"(?i)no[.!]?", p) for p in product):
        product = []  # “No. The evidence does not say” is a refusal, not a negative product claim.
    return product, bool(refusal and not product), refusal


def references(cache, diagnostics, official):
    with ZipFile(FILES["A"]) as z:
        manifest = read(z, "shared_test_manifest.json")
    assert sha(official.read_bytes()) == manifest["test_sha256"], "Official test CSV hash mismatch"
    with official.open(encoding="utf-8-sig", newline="") as f:
        grid = list(csv.DictReader(f))
    out = {}
    for item in cache:
        qid = item["qid"]
        relevant = {}
        all_links = []
        for passage, expected in zip(item["evidence"], diagnostics[qid]["retrieved_labels"], strict=True):
            idx = int(passage["id"].split(":")[1])
            row = grid[idx-2]
            assert row["qid"].strip() == qid and row["candidate"].strip() == passage["text"] and int(row["label"]) == expected, (qid, passage["id"])
            answer = clean(row["answer"])
            all_links.append({"id": passage["id"], "label": expected, "official_answer": answer, "text": passage["text"]})
            if expected == 2 and answer:
                relevant.setdefault(answer.casefold().strip(".!? "), answer)
        out[qid] = (list(relevant.values()), all_links)
    assert sum(bool(x[0]) for x in out.values()) == sum(2 in d["retrieved_labels"] for d in diagnostics.values()), "Missing label-2 answers"
    return out


class NLI:
    def __init__(self, device, batch):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.batch, self.device = torch, batch, device
        if device == "cpu":
            torch.set_num_threads(6)
        self.tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        dtype = torch.float16 if device == "mps" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(str(MODEL), local_files_only=True, dtype=dtype).to(device).eval()
        self.labels = self.model.config.id2label
        assert {s.casefold() for s in self.labels.values()} == {"entailment", "contradiction", "neutral"}

    def predict(self, pairs):
        if not pairs:
            return {}
        pairs = sorted(set(pairs), key=lambda p: len(p[0]) + len(p[1]))
        res = {}
        with self.torch.inference_mode():
            for offset in range(0, len(pairs), self.batch):
                batch = pairs[offset:offset+self.batch]
                p, h = zip(*batch)
                x = self.tokenizer(list(p), list(h), truncation=True, max_length=512, padding=True, return_tensors="pt")
                logits = self.model(**{k:v.to(self.device) for k,v in x.items()}).logits
                probs = logits.float().softmax(-1).cpu().tolist()
                for key, scores in zip(batch, probs, strict=True):
                    label = max(range(len(scores)), key=scores.__getitem__)
                    prob = scores[label]
                    res[key] = {"label": self.labels[label].casefold(), "p": round(prob, 5), "confident": prob >= CONFIDENCE}
        return res


def contextual(q, a):
    return f"Question: {q}\nAnswer: {a}"


def semantic(text):
    text = clean(text).lower()
    text = re.sub(r"^(?:(?:there is |there's )?(?:a |one |the )?(?:customer|reviewer|user|buyer) (?:says|said|saying|mentions|mentioned|states|stated|reports|reported|writes|wrote)(?: that)?\s+)", "", text)
    text = re.sub(r"(?:,? as (?:mentioned|stated|shown|noted|reported) in (?:the )?evidence(?:\s+e\d+)?)\s*[.!]?$", "", text)
    text = re.sub(r"\b([0-9]+(?:\.[0-9]+)?)\s*fluid\s*ounces?\b", r"\1 fl oz", text)
    text = re.sub(r"\b(?:pounds|pound|lbs|lb)\b", "lb", text)
    text = re.sub(r"\b(?:ounces|ounce|oz)\b", "oz", text)
    text = re.sub(r"\b(\d+)\s*volts?\b", r"\1v", text)
    text = re.sub(r"\b(\d+)\s*fl\.?\s*oz\b", r"\1 fl oz", text)
    text = re.sub(r"\b([a-z]{2,})[- ](\d{3,})\b", r"\1\2", text)
    return text.strip()


def ref_and_answer(ref, answer):
    def strip_polite_yesno(text):
        return re.sub(r"^(?:yes|no)[.,!:;]\s+(?=[a-z])", "", semantic(text), flags=re.I)
    return (strip_polite_yesno(answer), strip_polite_yesno(ref))


def polarity(s):
    m=POLARITY.match(s)
    return m[1].casefold() if m else None


def covers(ref, answer, score):
    if not answer:
        return False
    if clean(ref).casefold().strip(".!? ") == clean(answer).casefold().strip(".!? "):
        return True
    rp, ap = polarity(ref), polarity(answer)
    if rp and ap and rp != ap:
        return False
    # An explicit yes/no is complete only for an unambiguously yes/no-only reference.
    if re.fullmatch(r"(?i)(?:yes|no)[.!]?", ref.strip()) and rp == ap:
        return True
    return score["confident"] and score["label"] == "entailment"


def aggregate_claim(v):
    choices = {s["label"] for s in v if s["confident"]}
    if "entailment" in choices:
        return "uncertain" if "contradiction" in choices else "supported"
    if "contradiction" in choices:
        return "unsupported"
    if any(not s["confident"] for s in v):
        return "uncertain"
    return "unsupported"


def grade(block, answers, gold, nli):
    pairs = []
    state = {}
    for c in block:
        qid, q = c["qid"], c["question"]
        refs, evidence = gold[qid]
        for model in MODELS:
            answer = answers[model][qid]["answer"]
            claim, refused, flag = statements(answer)
            cover_answer = clean(" ".join(claim))
            cover_pairs = [ref_and_answer(r, cover_answer) for r in refs] if cover_answer else []
            support = [[(semantic(e["text"]), contextual(q,semantic(s)) if re.fullmatch(r"(?i)(?:yes|no)[.!]?",s) else semantic(s))
                        for e in evidence] for s in claim] if model != "Baseline" else []
            pairs.extend(cover_pairs)
            pairs.extend(p for group in support for p in group)
            state[qid,model] = (claim, refused, flag, cover_answer, cover_pairs, support)
    results = nli.predict(pairs)
    for c in block:
        qid = c["qid"]
        refs, evidence = gold[qid]
        grades = {}
        for model in MODELS:
            claim, refused, flag, cover_answer, cover_pairs, support = state[qid,model]
            cover_scores = [results[x] for x in cover_pairs]
            found = [i for i, (r,s) in enumerate(zip(refs, cover_scores)) if covers(r, cover_answer, s)]
            judgments = [{"text":t,"status":aggregate_claim(v),"passages":v}
                         for t,g in zip(claim,support) for v in [[results[p] for p in g]]]
            counts = Counter(x["status"] for x in judgments)
            grades[model] = dict(covered=found, abstain=int(refused), refusal_candidate=int(flag),
                                 supported=counts["supported"], unsupported=counts["unsupported"], uncertain=counts["uncertain"],
                                 coverage_judgments=cover_scores, claim_judgments=judgments,
                                 answer_text_used=cover_answer)
        yield dict(qid=qid, targets=[[r, None, "Official ePQA label-2 answer"] for r in refs], evidence=evidence, grades=grades)


def summarize(rows):
    s = {}
    for model in MODELS:
        d = [(r, r["grades"][model]) for r in rows]
        ans = sum(bool(r["targets"]) for r,g in d)
        hits = sum(bool(g["covered"]) for r,g in d)
        ref = sum(g["abstain"] for r,g in d if r["targets"])
        supported = sum(g["supported"] for r,g in d)
        unsupported = sum(g["unsupported"] for r,g in d)
        s[model] = dict(questions=len(rows), answerable=ans, coverage_hits=hits, answerable_refusals=ref,
                        total_refusals=sum(g["abstain"] for r,g in d), ucr_num=unsupported if model!="Baseline" else None,
                        ucr_den=(supported + unsupported) if model!="Baseline" else None,
                        uncertain_claims=sum(g["uncertain"] for r,g in d) if model!="Baseline" else None,
                        ucr_undefined_questions=sum(not(g["supported"]+g["unsupported"]) for r,g in d) if model!="Baseline" else None)
    return s


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--official", type=Path, default=Path("ePQA_official_test.csv"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--device", choices=("cpu","mps"), default="cpu")
    p.add_argument("--batch", type=int, default=24)
    args=p.parse_args()
    c,d,a = inputs()
    gold=references(c,d,args.official)
    print(f"Verified {len(c)} questions and {sum(bool(x[0]) for x in gold.values())} gold-answerable questions",flush=True)
    already={}
    if args.out.exists():
        already={r["qid"]:r for line in args.out.read_text().splitlines() if line for r in [json.loads(line)]}
    remaining=[r for r in c[:args.limit] if r["qid"] not in already]
    start=time.perf_counter()
    if remaining:
        nli=NLI(args.device,args.batch)
        with args.out.open("a",encoding="utf-8") as f:
            for off in range(0,len(remaining),20):
                for row in grade(remaining[off:off+20],a,gold,nli):
                    already[row["qid"]]=row
                    print(json.dumps(row,ensure_ascii=False),file=f,flush=True)
                print(f"Scored {len(already)}/{args.limit} in {time.perf_counter()-start:.1f}s",flush=True)
    print(json.dumps(summarize([already[r["qid"]] for r in c[:args.limit]]),indent=2),flush=True)


if __name__=="__main__":
    main()
