# Signal and System Project — H-XN

Training audio analysis, FFT window comparison, and practice B1–B3 carrier estimation, demodulation, and DTMF digit recognition.

## Files

- `read_audio.py` / `read_audio.ipynb`: training waveform, envelope, spectra, and DTMF recognition.
- `read_audio - compare.py` / `read_audio_compare.ipynb`: training analysis with the A4 FFT window-length comparison.
- `practice_main.py` / `practice_main.ipynb`: complete practice B1–B3 pipeline and recognition table.
- `practice_b1.py`: waveform and spectrum analysis, carrier estimation, and tone segmentation; can also run on its own.
- `practice_b2.py`: Butterworth bandpass filtering, coherent demodulation, lowpass filtering, and spectrum comparison.
- `practice_b3.py`: recovered-signal segmentation, local FFT analysis, and DTMF digit recognition.
- `hello.py`: introductory sampling-duration example.
- `training.wav` / `practice.wav`: input audio, placed alongside the code as in `code from 彭浩翔`.
- `environment.yml`: Conda environment for running the scripts and notebooks.

All Python scripts and WAV files are copied unchanged from the local project. Each notebook preserves the complete source of its corresponding script in sequential code cells. The practice notebook imports B1–B3 from the accompanying Python modules.

## Run

From this directory:

```bash
conda env create -f environment.yml
conda activate sdm236_training
python read_audio.py
python "read_audio - compare.py"
python practice_main.py
```

Or open a notebook and run all cells in order:

```bash
jupyter notebook read_audio.ipynb
jupyter notebook read_audio_compare.ipynb
jupyter notebook practice_main.ipynb
```

Run these commands from this directory: audio paths and output paths are relative to the current working directory. Keep all practice modules alongside `practice_main.py` and its notebook. Close each plot window to continue when running a script interactively.

The training scripts recreate the waveform, smoothed envelope, and segment-spectrum PNG files; the comparison version also saves `training_A4_comparison.png`. The practice pipeline recreates eight analysis PNG files and writes the final ten-digit result to `decoded_message.txt` when recognition succeeds. Generated plots, the result text file, virtual environments, and caches are excluded by `.gitignore`.

## Verified results

With the included `training.wav` (16,000 Hz, 31,040 samples, 1.94 seconds), both training scripts and notebooks detect three segments and print:

```text
Detected message: 246
```

With the included `practice.wav` (16,000 Hz, 81,280 samples, 5.08 seconds), the practice script and notebook estimate a 4,000 Hz carrier, detect ten segments, and print:

```text
Final decoded message: 2460314159
```

All three scripts and all three notebooks were executed with Python 3.13.9, NumPy 2.5.5, SciPy 1.18.1, and Matplotlib 3.11.2 using a non-interactive plotting backend. Notebook code cells were also checked against their original scripts for exact source equality.
