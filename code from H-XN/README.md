# Training Part — H-XN

Training audio analysis and DTMF digit recognition.

## Files

- `read_audio.py`: original Python script, preserved without changes.
- `read_audio.ipynb`: the same complete source split into sequential notebook cells.
- `training.wav`: input audio, placed alongside the code as in `code from 彭浩翔`.
- `environment.yml`: Conda environment for running the script and notebook.

## Run

From this directory:

```bash
conda env create -f environment.yml
conda activate sdm236_training
python read_audio.py
```

Or open the notebook and run all cells in order:

```bash
jupyter notebook read_audio.ipynb
```

The code reads `training.wav` relative to the current working directory. It displays and saves the waveform, smoothed amplitude envelope, and spectra for the detected audio segments. Close each plot window to continue when running the script interactively.

## Verified result

With the included `training.wav` (16,000 Hz, 31,040 samples, 1.94 seconds), the script detects three segments and prints:

```text
Detected message: 246
```

The original script was verified with Python 3.13.9, NumPy 2.5.5, SciPy 1.18.1, and Matplotlib 3.11.2 using a non-interactive plotting backend. Generated PNG files are not included; they are recreated when the code runs.
