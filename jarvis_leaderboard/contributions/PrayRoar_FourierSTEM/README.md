# Fourier and autocorrelation STEM CNN

Shogo Matsumoto (PrayRoar, GitHub shg195). Developed with OpenAI Codex (GPT-6.3-astra), including experiment design, implementation and validation.

Predict the 2D Bravais class of 2,288 simulated microscope images. Only pixel intensities are fed to the network. Folder names, filenames and dataset identifiers are excluded from features. Inputs are cropped grayscale images, their Fourier magnitudes and unbiased-overlap autocorrelations. The network uses flips, transposition, 30 epochs and an average of four checkpoints with flip augmentation. Training on a GPU may vary slightly. Source: AtomVision data, Figshare 16788268.

Run `bash run.sh` in this directory with Python 3.12. Dependencies used on the original host are listed below. The script validates downloaded inputs and writes prediction archives here. Timings are approximate and exclude downloads. Test results are public benchmark comparisons. No private holdout or statistical superiority is claimed.

numpy 2.6.0, requests 2.34.2, torch 2.6.0+cu124, Pillow 12.3.0
