# autoresearch-cnn

This is an experiment to have the LLM do its own research.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr15`). The branch `autoresearch-cnn/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch-cnn/<tag>` from current main/master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed dataset/setup checks. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, hyperparameters, and training loop.
   - `src/config.py` — fixed paths and constants.
   - `src/evaluator.py` — fixed evaluation harness and ground truth metrics.
4. **Verify data exists**: Run `uv run prepare.py`. If the dataset is missing, let the existing project setup download and prepare it.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row if needed. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. You launch it simply as: `uv run train.py`.

Environment notes:

- this project runs on Linux, not WSL
- use `uv` for all project commands
- the project uses the current TensorFlow Linux GPU path via `tensorflow[and-cuda]`
- the training job should own the GPU while experiments run

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, regularization, augmentation inside `train.py`, etc.
- Export a versioned improved model with `uv run train.py --export-tag <tag>`.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only for the experiment loop. It contains the fixed dataset/setup checks.
- Modify `src/evaluator.py`. It is the ground truth evaluation harness.
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Change the export format incompatibly.

**The goal is simple: get the highest weighted_f1.** Everything is fair game inside `train.py`: change the architecture, the optimizer, the hyperparameters, the batch size, the regularization, and the training logic. The only constraint is that the code runs without crashing and finishes in a reasonable amount of time.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful weighted_f1 gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 weighted_f1 improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 weighted_f1 improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is. The current baseline is `weighted_f1=0.561147`.

## Output format

Once the script finishes it prints a summary like this:

```text
---
weighted_f1:      0.561147
macro_f1:         0.535331
accuracy:         0.565854
loss:             2.611272
training_seconds: 93.9
total_seconds:    99.5
peak_vram_mb:     1142.0
epochs_ran:       50
status:           ok
```

You can extract the key metrics from the log file:

```bash
grep "^weighted_f1:\|^peak_vram_mb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 7 columns:

```text
commit	weighted_f1	macro_f1	accuracy	memory_gb	status	description
```

1. git commit hash (short, 7 chars) or a stable descriptive id such as `baseline`
2. weighted_f1 achieved (e.g. 0.561147) — use 0.000000 for crashes
3. macro_f1 achieved (e.g. 0.535331) — use 0.000000 for crashes
4. accuracy achieved (e.g. 0.565854) — use 0.000000 for crashes
5. peak memory in GB, round to .1f (e.g. 1.1 — divide peak_vram_mb by 1024) — use 0.0 for crashes
6. status: `keep`, `discard`, or `crash`
7. short text description of what this experiment tried

Example:

```text
commit	weighted_f1	macro_f1	accuracy	memory_gb	status	description
baseline	0.561147	0.535331	0.565854	1.1	keep	baseline cnn on linux gpu via uv
a1b2c3d	0.569200	0.541000	0.573500	1.2	keep	add light augmentation in train.py
b2c3d4e	0.556000	0.530200	0.561100	1.1	discard	raise dropout to 0.7
c3d4e5f	0.000000	0.000000	0.000000	0.0	crash	double batch size (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch-cnn/apr15` or `autoresearch-cnn/apr15-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^weighted_f1:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If weighted_f1 improved (higher), you "advance" the branch, keeping the git commit
9. If weighted_f1 is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~2 minutes total (+ a bit of startup and eval overhead). The current baseline takes about 100 seconds total. If a run exceeds 5 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**Overfitting warning**: Higher training accuracy alone is not a win. If train metrics improve but weighted_f1 does not, the experiment did not help.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — re-read the in-scope files for new angles, try combining previous near-misses, try simplifications, try regularization changes, try augmentation changes inside `train.py`, or try more radical architectural changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. The user then wakes up to experimental results, all completed by you while they slept.
