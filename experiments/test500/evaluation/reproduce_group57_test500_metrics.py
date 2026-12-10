"""Recompute the four slide metrics from the finalized per-question audit (no ML dependencies)."""
import argparse
import json
from pathlib import Path

MODELS = ('Baseline', 'A', 'B', 'C')
DEFAULT_AUDIT = (Path(__file__).resolve().parent / 'outputs' / 'group57-test500'
                 / 'Group57_Test500_Grading_Audit.jsonl')


def fraction(n, d):
    return f'{n / d:.1%} ({n}/{d})' if d else 'N/A'


def compute(rows):
    if len(rows) != 500 or len({r['qid'] for r in rows}) != 500:
        raise ValueError('Expected exactly 500 distinct Test500 questions')
    if any(set(r['grades']) != set(MODELS) for r in rows):
        raise ValueError('Missing or unexpected system labels')
    answerable = [r for r in rows if r['targets']]
    if len(answerable) != 378:
        raise ValueError('Expected the shared subset of 378 answerable questions')
    for model in MODELS:
        grades = [r['grades'][model] for r in rows]
        eligible = [r['grades'][model] for r in answerable]
        hits = sum(bool(g['covered']) for g in eligible)
        refused = sum(g['abstain'] for g in eligible)
        all_refused = sum(g['abstain'] for g in grades)
        supported = sum(g['supported'] for g in grades)
        unsupported = sum(g['unsupported'] for g in grades)
        uncertain = sum(g['uncertain'] for g in grades)
        yield (model, fraction(hits, len(eligible)),
               fraction(refused, len(eligible)), fraction(all_refused, len(rows)),
               'N/A' if model == 'Baseline' else fraction(unsupported, supported + unsupported),
               'N/A' if model == 'Baseline' else fraction(unsupported + uncertain,
                                                          supported + unsupported + uncertain))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path, nargs='?', default=DEFAULT_AUDIT)
    args = parser.parse_args()
    with args.audit.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    print('Model\tReference coverage\tAnswerable full refusal\tOverall full refusal'
          '\tSentence-level UCR\tUCR (uncertain counted as unsupported)')
    for result in compute(rows):
        print('\t'.join(result))
