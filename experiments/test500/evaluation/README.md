# Test500 evaluation

The reported Test500 results were produced in three stages:

1. `evaluate_group57_reference.py` scores the four systems' answers
   against official references and the supplied evidence using
   DeBERTa NLI and rule-based refusal detection.
2. `calibrate_group57_reference.py` applies the final coverage
   corrections, including a check for conflicting yes/no answers.
3. `summarize_group57_reference.py` aggregates the finalized grades
   and computes paired coverage comparisons.

`grade_group57_test500.py` provides the input-reading and validation
functions used by these scripts. It also contains an earlier Qwen-based
grading approach; that approach was not used for the final reported table.

`reproduce_group57_test500_metrics.py` recalculates the reported
summary from the finalized per-question grading audit. It does not
grade raw model answers.

## Reproduction requirements and limitations

The original scoring scripts contain machine-specific paths and are
provided as a record of the evaluation logic, not as a plug-and-play
reproduction package. Running them requires the four aligned prediction
outputs, the shared Test500 cache, the official ePQA test CSV, the
local DeBERTa NLI model, and the relevant Python dependencies.

The per-question grading audit is not included here. It contains
questions, evidence, and grading details and should only be shared
after the team confirms that redistribution is permitted.
