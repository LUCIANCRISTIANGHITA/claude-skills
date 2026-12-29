---
name: leakcheck
description: Use when training or evaluating a model on data split into train, validation or test sets - before trusting or reporting a score, when a score jumps or looks too good, when validation and test or leaderboard results disagree, or when the user asks to check for data leakage.
---

# Leakcheck

Catch data leakage before trusting a model's score.

## First, know the task

Write down, and ask if unknown: what is predicted, which information is available at
the moment of prediction, and which metric decides. Then look at the data (rows,
columns, target balance, dates, repeated people or objects) before training anything.

## Run the check

CSV files:

    python "${CLAUDE_SKILL_DIR}/scripts/leakcheck.py" csv --train train.csv --test test.csv --target y [--valid valid.csv] [--id id] [--group user device] [--time date] [--json]

Folders of images, audio or other files (finds byte-identical copies across splits):

    python "${CLAUDE_SKILL_DIR}/scripts/leakcheck.py" files --train DIR --test DIR [--valid DIR] [--json]

Use `python3` or `py` if `python` is not available. Pass `--id`, `--group` and
`--time` whenever such columns exist: without them those checks do not run.
Exit code 0 means no problems (warnings are still possible), 1 means problems,
2 means it could not run.

## Then read the code

The script sees files, not code. Search the training code for:

- `fit` or `fit_transform` (scaling, imputation, encoding, feature selection) before the split
- target encoding computed outside the folds
- SMOTE or other oversampling before the split
- shuffled splits on time series
- early stopping, model choice or thresholds tuned on the test set
- aggregates computed over all rows

## Rules

- The split imitates reality: time data is split by time, one group stays on one side.
- Everything that learns from data is fitted on train only.
- Choices are made on validation. The test set is used once.
- A public leaderboard is not validation.
- Always compare with a simple baseline (majority class, mean, last value, linear model).
- Every run can be reproduced: fixed seed, recorded data version, command and settings.
- A sudden big jump is more often a leak than a discovery. Find the cause first.
- Do a short end-to-end run on a small sample before a long one.

## What to tell the user

- Problems first, in plain words, with counts and what to change.
- Warnings are things to check, not proof. For a strong feature, ask when its value
  becomes known. Do not drop it or call it a leak without that answer.
- What was not checked. No finding does not prove there is no leak.
- When reporting a result: score, baseline, difference, which set it was measured
  on, and what did not work.
