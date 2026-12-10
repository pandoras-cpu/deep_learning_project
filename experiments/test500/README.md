# Group 57: Test500 experiments

This directory contains the training, inference, and evaluation code
for the experiments reported in the final report.

## Directory structure

- `train/`: Part A reranker and Part B/C generator training code.
- `inference/`: Test500 notebooks for No-RAG, A, B, and C.
- `evaluation/`: automatic grading and metric aggregation scripts.
- `results/`: the reported Test500 metric summary.

## Systems

- **No-RAG**: the frozen generator answers from the question only.
- **A**: the frozen generator answers using the top-three passages
  selected by the trained reranker.
- **B**: the QA LoRA generator uses the same questions and passages as A.
- **C**: the abstention-trained LoRA generator uses the same questions
  and passages as A.

## Test500 workflow

1. Run the Part A Test500 notebook to select the shared questions and
   evidence, then generate A's answers.
2. Run B and C with the same shared input and their respective trained
   checkpoints.
3. Run No-RAG on the same questions without supplying evidence.
4. Evaluate the outputs and aggregate the results. See
   [`evaluation/README.md`](evaluation/README.md) for the scripts and
   their current reproduction limitations.

The official ePQA data, trained checkpoints, prediction outputs, and
per-question grading audit are not included in this directory.
The original evaluation scripts also require path adjustments before
they can run on another machine.
