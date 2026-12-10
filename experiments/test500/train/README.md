# Training notebooks

This directory contains the training code for the three components
used in the Group 57 experiments.

## Part A — Evidence reranker

Part A fine-tunes a MiniLM cross-encoder to rank candidate evidence
passages for each question. The checkpoint is selected using
development-set nDCG@3. The selected reranker provides the top-three
passages used by A, B, and C in the Test500 evaluation.

## Part B — QA LoRA

`Group57_Part_B_Kaggle_Full.ipynb` trains the Part B generator for
evidence-grounded question answering using LoRA.

## Part C — Abstention LoRA

`Group57_Part_C_Independent_Full.ipynb` trains the Part C generator
using question-answering examples and empty-evidence abstention examples.

## Checkpoint and configuration note

The uploaded B and C notebooks have different default epoch settings:
B specifies 2 epochs and C specifies 10. The saved B and C run
configurations recorded a 10-epoch target; the report uses checkpoints
after the first two completed epochs. Check the original Kaggle runs
and checkpoint metadata before attempting to reproduce the experiments.

The No-RAG baseline does not have a training notebook because its
generator was not fine-tuned. Test500 inference notebooks are in the
neighboring `inference/` directory.
