# Pair distribution kernel regression

Shogo Matsumoto (PrayRoar, GitHub shg195). Developed with OpenAI Codex (GPT-6.3-astra), including experiment design, implementation and validation.

Predict CHO adsorption energy from the provided periodic atomic structures. A bank of kernel ridge regressors uses species, distance histograms and local environments. Nonnegative stacking uses analytical leave-one-out residuals on the training set only. No energy field from the external archive is used. The CHO task was selected after exploring several public tasks. The test set is small (21). The validation split was not added to training.

Run `bash run.sh` in this directory with Python 3.12. Dependencies used on the original host are listed below. The script validates downloaded inputs and writes prediction archives here. Timings are approximate and exclude downloads. Test results are public benchmark comparisons. No private holdout or statistical superiority is claimed.

numpy 2.6.0, requests 2.34.2, scipy 1.17.1, scikit-learn 1.8.0
