# Local-context linear-chain CRF

Shogo Matsumoto (PrayRoar, GitHub shg195). Developed with OpenAI Codex (GPT-6.3-astra), including experiment design, implementation and validation.

MatScholar named entity tagging using word, shape, prefix, suffix and neighboring-word features. Uses ChemNLP train.txt and dev.txt for the token stream. Its parser skips malformed sentences as in ChemNLP. Only the leaderboard training labels are used, in sequence, with no dev tags as features. Accuracy counts all tokens including O, not entity-level F1. The official test stream has 12,745 tokens.

Run `bash run.sh` in this directory with Python 3.12. Dependencies used on the original host are listed below. The script validates downloaded inputs and writes prediction archives here. Timings are approximate and exclude downloads. Test results are public benchmark comparisons. No private holdout or statistical superiority is claimed.

numpy 2.6.0, requests 2.34.2, python-crfsuite 0.9.12
