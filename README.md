# Kaggle runs: 24 training runs for Manaswi's study

You will run robot-training experiments on Kaggle's free GPUs and send back one zip file per notebook. You do not
need to install anything on your own computer or understand the code. Everything happens in a web browser on
kaggle.com.

There are 6 notebooks. Each one runs its experiments by itself in the background; you only spend about 15 minutes per
notebook setting it up, plus a few minutes at the end to download the result.

- **A, B, C (light)**: 6 runs each, 3 at a time, about 4–8 hours.
- **D, E, F (heavy)**: 2 runs each, one after the other, about 8–11 hours. These runs save camera images and need
  about 14 GB of memory each, so a notebook can only hold one at a time.

| Notebook | Run list | Robot task | What it runs | Expected time | GPU hours used |
| --- | --- | --- | --- | --- | --- |
| A | `jobs_A.txt` | Button Press | env_dense, env_sparse × seeds 3, 4, 5 | 4–8 h | up to 8 |
| B | `jobs_B.txt` | Hammer | env_dense, env_sparse × seeds 3, 4, 5 | 4–8 h | up to 8 |
| C | `jobs_C.txt` | Dial Turn | env_dense, env_sparse × seeds 0, 1, 2 | 4–8 h | up to 8 |
| D | `jobs_D.txt` | Peg Insert | RLF random, seeds 0 and 1 | 8–11 h | up to 11 |
| E | `jobs_E.txt` | Peg Insert | RLF random seed 2, RLF disagreement seed 0 | 8–11 h | up to 11 |
| F | `jobs_F.txt` | Peg Insert | RLF disagreement, seeds 1 and 2 | 8–11 h | up to 11 |

**Who runs what.** Kaggle gives each account about 30 GPU hours per week, so one account cannot do all six. Any
notebook can be run from any account: just tell us which ones you take, so that no notebook runs twice.

## What these experiments are (background, optional)

Manaswi's study ([github.com/Manaswi2006/rl-oracle-testing](https://github.com/Manaswi2006/rl-oracle-testing))
compares ways of rewarding a simulated robot arm (MetaWorld tasks such as pressing a button or inserting a peg).
Some cells of her results table have fewer repeats ("seeds") than others. These runs fill them in so every cell has
the same number of seeds:

- **env_dense**: the robot learns from the simulator's built-in step-by-step reward.
- **env_sparse**: the robot only gets a reward when it finishes the task.
- **RLF random / RLF disagreement**: the robot learns from CoRe's reward model, which scores camera images of its
  episodes. Every so often some episodes are checked against the simulator's "task done" flag, and when the model
  scored a failed episode highly, a correction is added and the model is retrained. The two versions differ in
  which episodes get checked: episodes of a random policy, or the failed episodes the model liked most.

Each run trains a SAC agent (a standard reinforcement-learning algorithm) for 200,000 steps, then tests it on 50
episodes and saves the success rate. The rest of her runs run on our university GPU server at the same time. Do not
change any settings: the runs must match hers.

## Before you start

1. **A Kaggle account with a verified phone number.** Kaggle only gives GPUs and Internet access to
   phone-verified accounts. Check at [kaggle.com/settings](https://www.kaggle.com/settings) → "Phone verification".
2. **GPU hours.** You can see how many hours you have left in the right-hand panel of any notebook, under
   "Session options" → GPU quota. Only start a notebook if you have at least the "GPU hours used" from the table left.
   If you do not, tell us: that notebook can run elsewhere.

## Step 1: make the notebook

1. Go to [kaggle.com](https://www.kaggle.com), click **Create** (top left) → **New Notebook**.
2. Open the right-hand panel (the small arrow on the right edge if it is hidden). Under **Session options**:
   - **Accelerator**: choose **GPU T4 x2**.
   - **Internet**: switch **On**.
   - **Persistence**: leave as it is.
3. Click the notebook title at the top ("notebook1234…") and rename it to `runs-A` (or `runs-D`, and so on: the
   letter of the list you are running).
4. Delete the example code in the first cell, so the notebook is empty.

## Step 2: add three code cells

Add these three cells, each in its own code cell (click **+ Code** to add a cell). Copy them exactly. The `!` at the
start of a line runs it as a terminal command.

**Cell 1: download this kit**

```
!git clone https://github.com/kanu2704/rl-kaggle-runs.git /kaggle/working/kit
```

**Cell 2: install everything (about 5 minutes)**

```
!bash /kaggle/working/kit/setup.sh
```

**Cell 3: run the experiments.** Pick the line for your notebook. The number at the end is how many run at the same
time: **3 for A, B, C** and **1 for D, E, F**.

```
!bash /kaggle/working/kit/run.sh jobs_A.txt 3
```

| Notebook | Cell 3 |
| --- | --- |
| A | `!bash /kaggle/working/kit/run.sh jobs_A.txt 3` |
| B | `!bash /kaggle/working/kit/run.sh jobs_B.txt 3` |
| C | `!bash /kaggle/working/kit/run.sh jobs_C.txt 3` |
| D | `!bash /kaggle/working/kit/run.sh jobs_D.txt 1` |
| E | `!bash /kaggle/working/kit/run.sh jobs_E.txt 1` |
| F | `!bash /kaggle/working/kit/run.sh jobs_F.txt 1` |

## Step 3: check that it works (about 15–25 minutes)

Do this once for the first light notebook (A, B or C) you make, and once more for the first heavy one (D, E or F),
because the heavy runs use the camera. Before leaving it alone for hours, make sure it starts correctly:

1. Click **Run All** (or run Cell 1, then Cell 2, one by one with the ▶ button).
2. Cell 1 should end without an error.
3. Cell 2 prints `[setup] 1/4`, `2/4`, `3/4`, `4/4`, and its **last line must look like**
   `[setup] OK | torch 2.5.1+cu124 | GPU: Tesla T4`.
   - If it says `GPU: NONE`, the Accelerator is not set to GPU (Step 1.2). Fix it; the notebook restarts; run again.
   - If it fails on `git clone` or `pip`, Internet is off (Step 1.2).
4. Instead of Cell 3, run the quick test once in a new cell. It trains 2 tiny versions of the runs. Use the letter of
   your notebook:

   ```
   !KIT_SMOKE=1 bash /kaggle/working/kit/run.sh jobs_A.txt 2
   ```

   (for a heavy notebook, for example: `!KIT_SMOKE=1 bash /kaggle/working/kit/run.sh jobs_D.txt 2`)

   It must end with `[run] jobs_A: 2 of 2 runs done` (or `jobs_D: 2 of 2`). It takes about 10 minutes for A–C and
   about 15–20 minutes for D–F. If it does not end like that, stop and send us a screenshot of the output.
5. **Delete that test cell** afterwards (click the cell → the bin icon), so only Cells 1–3 remain.
6. If you started Cell 3, stop it (the ■ button): the real run happens in Step 4.
7. Stop the interactive session with the **power button** (top right) so it does not use your GPU hours.

## Step 4: run it in the background ("Save Version")

A normal notebook stops when you close the browser. A **saved version** runs on Kaggle's servers by itself for up to
12 hours, even with your laptop off.

1. Click **Save Version** (top right).
2. Choose **Save & Run All (Commit)**. Click **Save**.
3. You can close the tab. To watch progress, open the notebook later and click the version number (or "View
   Active Events" at the bottom left): it shows the output so far, for example
   `[run] pass 1 started runs/stage0/env_dense/button_s3` and later `[run] finished ... in 230 min`.

The script stops starting new runs after 10 hours, or earlier when the slowest finished run would not fit in the time
left, and stops everything at 11 h 20 min, so the results are always saved before Kaggle's 12-hour limit.

## Step 5: the other notebooks

For each further notebook, do Steps 1, 2 and 4 again, with two changes:

- name it after its letter (`runs-B`, `runs-E`, ...);
- use that notebook's Cell 3 from the table in Step 2 (the right list **and** the right number at the end).

Step 3 (the test) is only needed for the first light and the first heavy notebook. Kaggle usually lets you run a few
saved versions at the same time; if it says you are at your limit, wait until one finishes, then start the next.

## Step 6: download the results and send them

When a saved version is finished (the version page says "Successful" or shows the run time):

1. Open the version (notebook page → the version number → **Output** tab).
2. Download **`results_jobs_A.zip`** (or `_B`, `_D`, ...). Each zip is small: a few MB for A–C, about 20–40 MB for D–F.
3. Check the end of the log: the line `[run] jobs_A: 6 of 6 runs done` (`2 of 2` for D, E, F). If it says fewer, send
   the zip anyway and tell us the number. For D, E, F, `1 of 2` with the line `the longest run took ... no new runs`
   just means the first run was too slow to fit a second one before the 12-hour limit; the missing run will be done
   elsewhere.
4. Send the zip files to us (Google Drive, WhatsApp document or email).

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `GPU: NONE` or `[run] no GPU` | Session options → Accelerator → GPU T4 x2 |
| `Could not resolve host` or a `pip` / `uv` error in Cell 2 | Session options → Internet → On (needs phone verification) |
| `NOT finished runs/...` | One run failed. The others go on. Send the zip and the last 30 lines of the output |
| "Kernel died", "out of memory" or `Killed` on D, E or F | Check that Cell 3 ends with `1`, not `3`, then save a new version |
| Fewer runs done than in the list after 12 hours | Send the zip; we can run the missing ones elsewhere |
| "GPU quota exceeded" | Stop; tell us which notebooks finished |

## What is inside this kit (for the curious)

- `setup.sh`: downloads Manaswi's code at the exact version we tested
  (`8df2550`), the CoRe code it is built on (`d663cab`), and installs the same Python packages as our GPU server in
  a separate environment (`/kaggle/working/venv`), so Kaggle's own packages are not changed.
- `run.sh`: runs the lines of one list, a few at a time, with time limits, and zips `runs/` at the end. For lists that
  store camera images it never runs more at once than the notebook's memory holds (about 16 GB per run).
- `jobs_A.txt` … `jobs_F.txt`: one experiment per line, in Manaswi's own format:
  `<result folder> env=<task> seed=<n> method=<...> <method settings>`. Results land in that folder with her layout
  (`DONE`, `result.json`, `eval.csv`, `train.csv`, `stdout.log`, saved networks).
