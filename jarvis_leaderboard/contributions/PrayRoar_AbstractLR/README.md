# Abstract TF-IDF logistic regression

Shogo Matsumoto (PrayRoar, GitHub shg195). Developed with OpenAI Codex (GPT-6.3-astra), including experiment design, implementation and validation.

Uses titles and abstracts from JARVIS arxiv_summary with word unigrams and bigrams fit on training texts. A multinomial logistic classifier with SAGA predicts all test documents without using identifiers as features. Important limitation: 13,846 of 24,991 public test IDs also occur in training. On the 11,145 unseen IDs, 8,916 are correct (80.00%) versus 8,870 for the published SVC. Full split: 22,762 correct. Selected after comparing public results for word and character models. The iteration cap is fixed.

Run `bash run.sh` in this directory with Python 3.12. Dependencies used on the original host are listed below. The script validates downloaded inputs and writes prediction archives here. Timings are approximate and exclude downloads. Test results are public benchmark comparisons. No private holdout or statistical superiority is claimed.

numpy 2.6.0, requests 2.34.2, scipy 1.17.1, scikit-learn 1.8.0
