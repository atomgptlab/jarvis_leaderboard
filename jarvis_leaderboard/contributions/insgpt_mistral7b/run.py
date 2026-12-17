"""SpectraGPT ins inverse model (insgpt_mistral7b).

Maps a text prompt (chemical formula + space-group number + main spectral peaks)
to a crystal string, via a QLoRA-fine-tuned LLM (unsloth/mistral-7b). Greedy decode on the
held-out test split; the generated crystal string is parsed to a structure and
scored as AtomGen (StructureMatcher RMSD + per-parameter lattice MAE).

Reproduce:
  # adapter + dataset on Hugging Face (atomgptlab/insgpt_mistral7b, atomgptlab/insgpt_dft)
  python eval_spectra.py --adapter <method>/final --base unsloth/mistral-7b \
      --data data/ins --output runs/ins_<tag>
  # then: make_atomgen.py --probe ins --method insgpt_mistral7b \
      --gen runs/ins_<tag>/gen_greedy.json ...
"""
