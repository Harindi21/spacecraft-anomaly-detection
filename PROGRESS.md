# Progress log

A running record of where this project stands, so work can continue on any
computer or in a new Claude chat.

**To continue in a new Claude chat, say:**
> Read PROGRESS.md and continue teaching me from the next step.

## How we work

- I'm a beginner in AI/ML. I'm learning by rebuilding this project properly,
  on the **real NASA data**, so I can explain every part in interviews.
- Teach me in simple words, with short answers, one step at a time.
- I write the code myself; Claude guides and explains each line.
- I keep handwritten notes in a book, section by section.
- The goal is a **reliable** project, not just one that looks good on a CV.
  Results come from real data only, every change gets a test, and we compare
  our numbers with NASA's paper.

## Already in the repo (written in Nov 2026)

- `src/` is a from-scratch reimplementation of NASA JPL's **Telemanom**
  method (Hundman et al., KDD 2018): forecaster → prediction error →
  smoothing → per-channel dynamic threshold → pruning → scoring.
- `run_demo.py` runs it on **synthetic** (fake) data. That is only for
  quickly testing the code, not for results.
- 24 tests in `tests/` all pass.

## Learning sections done (in my notes book)

1. **Big picture**: telemetry, channels, anomalies, unsupervised ML, and
   what NASA, JPL, Telemanom, SMAP and MSL are.
2. **The data**: the real NASA data vs synthetic data.

## Development steps done

1. **Got the real data.** Downloaded from Kaggle
   (`patrickfleith/nasa-anomaly-detection-dataset-smap-msl`) and unzipped
   into `data/`:
   ```
   data/
     train/                  82 .npy files
     test/                   82 .npy files
     labeled_anomalies.csv
   ```
   `data/` is in `.gitignore`, so it is not on GitHub.
2. **Setup.**
   - Python **3.14.10**. TensorFlow 2.22 supports Python 3.10–3.14, not 3.15.
   - A virtual environment in `.venv` with numpy, pandas, matplotlib and
     pytest.
   - All 24 tests pass on 3.14.
3. **Explored one channel (`explore.py`).** Findings for `P-1`:
   - train shape `(2872, 25)`, test shape `(8505, 25)`
   - column 0 is the sensor reading, scaled to between -1 and 1. The other
     24 columns are commands sent to the spacecraft (0 or 1).
   - 3 faults, all **contextual**: steps 2149–2349, 3539–3779, 4536–4844
4. **Charted P-1 (`explore.py`).** The test data is drawn with the 3 faults
   shaded red.
   - *Open question for me:* what does the line do inside the red zones,
     compared with outside them?

## Facts found about the dataset

- 82 channels: 55 SMAP (Earth satellite) and 27 MSL (Curiosity rover).
- SMAP files have **25 columns** and MSL files have **55**. Column 0 is
  always the sensor reading.
- `P-2` is in the CSV but has no data file. `T-10` has a data file but no
  labels. The code must skip both.

## Known problem to fix next

The current pipeline treats **every column** as a sensor and thresholds each
one. Only **column 0** is the sensor: it is what should be predicted and
scored. In NASA's setup, the command columns are only extra inputs.

## Next steps

5. Fix the column problem, and add a test for it.
6. Install TensorFlow and run the LSTM model on `P-1`.
7. Run it on all channels and save the results.
8. Compare with the numbers in NASA's paper, then tune.
9. Update the README with real results and charts.

## Setting up on a new computer

1. Install **Python 3.14** (tick "Add python.exe to PATH"), **Git** and
   **VS Code**.
2. Clone the repo:
   ```
   git clone https://github.com/Harindi21/spacecraft-anomaly-detection.git
   cd spacecraft-anomaly-detection
   ```
3. Create the environment:
   ```
   py -3.14 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install numpy pandas matplotlib pytest
   python -m pytest -q
   ```
4. Get the data: copy `archive.zip` over (by USB or Google Drive), or
   download it again from Kaggle. Then arrange it as shown in step 1 above.
5. Run `python explore.py` to check that everything works.
