"""SpectraGPT nqr inverse model (nqrgpt_mistral7b).

Maps a text prompt (chemical formula + space-group number + main spectral peaks)
to a crystal string, via a QLoRA-fine-tuned LLM (unsloth/mistral-7b). Greedy decode on the
held-out test split; the generated crystal string is parsed to a structure and
scored as AtomGen (StructureMatcher RMSD + per-parameter lattice MAE).

Reproduce:
  # adapter + dataset on Hugging Face (atomgptlab/nqrgpt_mistral7b, atomgptlab/nqrgpt_dft)
  python eval_spectra.py --adapter <method>/final --base unsloth/mistral-7b \
      --data data/nqr --output runs/nqr_<tag>
  # then: make_atomgen.py --probe nqr --method nqrgpt_mistral7b \
      --gen runs/nqr_<tag>/gen_greedy.json ...
"""
