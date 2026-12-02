# Quackle with Bayesian Opponent-Rack Inference

A modified version of [Quackle](https://github.com/quackle/quackle), an open-source Scrabble-style crossword game engine and analysis tool. This project explores whether using an opponent's previous moves to estimate their remaining rack can make Quackle's simulation-based move decisions more informed.

> **Research status:** The opponent-rack inference feature is implemented and can be evaluated with the included tournament runner. The experiments completed so far show a small positive average-score trend, but they do **not** establish a statistically significant improvement in playing strength. This project therefore presents an implemented research approach, not a proven stronger AI.

## What Quackle does

Quackle is a Scrabble-playing and analysis program. It provides a game engine, word-generation and evaluation tools, computer players, and a graphical interface (`Quacker`). Its engine can also be used independently of the GUI.

At a high level, Quackle:

1. Maintains the board, tile bag, player racks, scores, and game history.
2. Uses a lexicon and move-generation data structures to find legal plays.
3. Evaluates candidate plays using scoring and positional considerations.
4. Uses simulation/playout methods in its stronger computer-player workflow to estimate how candidate moves perform over possible continuations.
5. Selects a move based on the resulting evaluations and the configured player strategy/time or iteration budget.

The project is divided into several parts:

- `quackle/` — the core game and AI engine (`libquackle`); this is not dependent on Qt.
- `quackleio/` — data and file I/O support, including lexicon access and game-record handling.
- `quacker/` — the Qt graphical application.
- `data/` — lexicons, alphabet definitions, and strategy resources.
- `test/` — tests and the headless opponent-model tournament program.

See the upstream Quackle README and license for the original project's details and attribution.

## Project improvement: Bayesian opponent-rack inference

### Motivation

In ordinary simulations, the unseen tiles are sampled from the bag according to the information available to the engine. However, an opponent's earlier move can provide evidence about which tiles they chose to play and which tiles they probably kept. Treating the opponent's remaining rack as entirely random can ignore that evidence.

This project implements an opponent model inspired by the 2007 IJCAI paper:

**[Opponent Modeling in Scrabble (IJCAI 2007)](https://ijcai.org/proceedings/2007/0239.pdf)**

The implementation uses game history to construct a probability distribution over possible opponent retained racks (also called leaves), then makes that distribution available to Quackle's simulation process.

### How the inference works

The implemented process can be summarized as follows:

1. **Read game history.** The model needs previous and current positions. The previous position helps reconstruct the opponent's earlier rack and the tiles available to them before their observed move.
2. **Construct possible retained racks.** It accounts for the observed move and tile accounting to form candidate racks that the opponent could have kept. Candidate racks must be consistent with the available tile pool and rack size.
3. **Assign prior probabilities.** Candidate racks receive prior weights based on the tile-draw model. When the candidate space is small enough, the implementation can enumerate feasible rack combinations with exact multiset/hypergeometric prior weights. For larger spaces it uses Monte Carlo samples from the unseen tile pool.
4. **Evaluate the observed move under each candidate rack.** The model asks how plausible the opponent's observed choice would be if they had held that candidate rack.
5. **Update and normalize the posterior.** Each candidate's prior weight is multiplied by its move-choice likelihood. The resulting weights are normalized into a probability distribution over candidate racks.
6. **Use the posterior in simulations.** Quackle can sample the opponent's rack according to the inferred distribution instead of always treating every possible retained rack as equally plausible under a random-rack assumption.

### Softmax move-choice likelihood

The current implementation supports two likelihood modes:

- **Binary static-best:** gives stronger support to a candidate rack when the observed move matches the static best move under that rack.
- **Softmax:** scores the observed move under the hypothetical rack and compares its equity with a set of alternative candidate moves. A softmax choice model converts those equity differences into a likelihood. The observed move is included in the denominator alongside the static top candidate alternatives, so an observed move outside the shortlist can still receive a rack-dependent likelihood.

The softmax denominator is an approximation: it uses the static top alternatives plus the observed move, rather than every legal move. The temperature controls how sharply equity differences affect the modeled choice probability.

### Time limits and fallback behavior

Inference is computationally expensive, so the implementation has a configurable candidate-sampling budget and inference time budget. The current computer-player defaults in the source are 2,048 candidate samples, a 1,000 ms inference budget, 14 static alternatives, and softmax temperature 12.

Candidate evaluation checks the deadline between evaluations. If enough candidates have been evaluated, the implementation can retain and normalize the partial posterior rather than discarding all completed work. If too little work has been completed, it records a time-budget fallback. A single move-evaluation (`kibitz`) call cannot be interrupted, so the time limit is not a strict real-time guarantee.

The model also records diagnostics such as candidate counts, evaluation counts, fallback counts, actual-rack support coverage, and posterior mass. The actual hidden rack is used only for evaluation diagnostics; it is not inserted into the inference candidates or used to determine their posterior weights.

## Evaluation and current limitations

The repository includes:

- `test/opponentmodel_test.cpp` — invariant/unit tests for posterior normalization, tile accounting, and blanks.
- `test/opponentmodel_tournament.cpp` — a headless tournament runner for comparing the inference-enabled player with a selected Quackle opponent category.

The tournament runner supports paired games with alternating starting positions, CSV output, and summary statistics. Experiment A uses a fixed simulation-iteration setting; Experiment B uses the selected player category's time allowance. The inference player's inference time is included in its time budget for Experiment B.

The available opponent categories include:

- `twentysecond` — Twenty Second Championship Player (20 seconds per turn)
- `championship` — Championship Player (66 seconds per turn)
- `five-minute` — Five Minute Championship Player (300 seconds per turn)

A previous 630-game comparison against the Twenty Second Championship Player produced 314 inference-player wins, 314 baseline wins, and 2 draws. The mean score difference was approximately +2.31 points per game, but its 95% confidence interval crossed zero and the paired test was not statistically significant. This result is suggestive, not conclusive evidence of stronger play.

Important limitations:

- The likelihood model is approximate; the softmax choice denominator does not include every legal move.
- Inference can time out and fall back, reducing how often the model is used.
- Posterior quality metrics (for example, whether the actual rack is assigned probability mass) do not by themselves prove better game outcomes.
- Tournament results depend on seeds, opponent strength, iteration/time budgets, and sample size. Small effects require substantially more games to measure reliably.

## Building on Windows

The project uses CMake and Visual Studio's C++ toolchain. The original Quackle Windows notes are in `README.Windows`.

From the project root in **Command Prompt**, the project-specific build used during development is:

```bat
cmake --build quacker\build --config Release --target Quackle opponentmodel_unit_test opponentmodel_tournament --parallel 2
```

Run the unit tests:

```bat
ctest --test-dir quacker\build\libquackle -C Release --output-on-failure
```

The lexicon data must be available under the `data` directory. For the NWL23 tournament setup used in this project, the required DAWG/GADDAG files need to be present in the expected lexicon data location. Do not commit generated build output; the repository's `.gitignore` excludes many build artifacts, but review `git status` before pushing.

## Running a 400-game comparison against the 20-second player

From the project root:

```bat
quacker\build\test\Release\opponentmodel_tournament.exe --experiment=A --opponent=twentysecond --games=400 --iterations=100 --threads=1 --seed=20261201 --data-dir=data --likelihood=softmax --samples=2048 --inference-ms=1000 --temperature=12 --csv=inference_vs_20s_champion_400.csv
```

This is a fixed-iteration comparison (Experiment A). It can take several hours. The CSV records per-game results and diagnostics. A 400-game run is useful as a screening experiment for relatively large effects, but it is not enough to reliably establish a small improvement. Report confidence intervals and statistical tests, not just the win percentage.

A two-game quick check is only a smoke test that the executable and data load correctly; it is not evidence of playing strength.

## Pushing this project to GitHub

These instructions create a **new GitHub repository** for your modified project. If you want to contribute changes to the original Quackle project instead, fork the upstream repository and follow GitHub's fork workflow.

### 1. Prepare the project folder

1. Make a backup of your working project.
2. Make sure the root folder contains the source directories, `CMakeLists.txt`, `.gitignore`, and this `README.md`.
3. Check that `.gitignore` excludes build directories and generated binaries. Do not upload `build/`, `.exe`, `.dll`, `.pdb`, temporary files, or tournament output unless you intentionally want to share them.
4. Check the license and attribution requirements in the original Quackle `LICENSE` before publishing your modified version.
5. Do not commit passwords, API keys, personal information, or private files. Review the lexicon/dictionary data's redistribution terms before uploading those files; if unsure, omit licensed data files and explain how to obtain them.

### 2. Create an empty GitHub repository

1. Sign in at [GitHub](https://github.com/).
2. Click **New repository**.
3. Give it a name, such as `quackle-opponent-model`.
4. Choose Public or Private.
5. Do **not** initialize it with a README, `.gitignore`, or license because this local project already has files for those purposes.
6. Create the repository and copy its HTTPS URL. It will look like `https://github.com/YOUR-USERNAME/quackle-opponent-model.git`.

### 3. Initialize Git and push from Windows Command Prompt

Open Command Prompt and change to your project root. Use your actual path:

```bat
cd /d "D:\Worcester Polytechnic Institute\2026-2027\B term\CS4341\Quackle Assignment"
```

If this folder is not already a Git repository, run:

```bat
git init
git branch -M main
git add .
git status
```

**Important:** Inspect `git status` before committing. If you see build folders, large generated files, private data, or dictionary files you are not allowed to redistribute, stop and update `.gitignore` or unstage those files. Then stage again.

When the staged files look correct:

```bat
git commit -m "Add Bayesian opponent rack inference to Quackle"
git remote add origin https://github.com/YOUR-USERNAME/quackle-opponent-model.git
git push -u origin main
```

Replace the example URL with the HTTPS URL of the repository you created. GitHub may ask you to authenticate through a browser or credential manager; use GitHub's supported sign-in flow rather than putting a password in the command.

### 4. If `origin` already exists

Check the current remote:

```bat
git remote -v
```

If `origin` points to a different repository and you intend to use your new repository, update it:

```bat
git remote set-url origin https://github.com/YOUR-USERNAME/quackle-opponent-model.git
git push -u origin main
```

If the project already has commits and a remote, do not run `git init` again. Review `git status` and `git remote -v`, then commit and push your changes normally:

```bat
git add .
git commit -m "Document Quackle opponent inference project"
git push
```

### 5. Future updates

After editing your code or README:

```bat
git status
git add README.md opponentmodel.cpp opponentmodel.h sim.cpp sim.h
git commit -m "Describe or summarize your change"
git push
```

Add any other changed source files that belong in the commit. Avoid `git add .` if your folder contains generated results or files you do not intend to publish.

## References

- [Original Quackle repository](https://github.com/quackle/quackle)
- [IJCAI 2007 paper: Opponent Modeling in Scrabble](https://ijcai.org/proceedings/2007/0239.pdf)
- Quackle's `LICENSE`, `README.md`, and `README.Windows` in this source tree.
