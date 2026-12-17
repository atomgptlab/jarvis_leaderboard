"""SpectraGPT ir inverse model (irgpt_mistral7b).

Maps a text prompt (chemical formula + space-group number + main spectral peaks)
to a crystal string, via a QLoRA-fine-tuned LLM (unsloth/mistral-7b). Greedy decode on the
held-out test split; the generated crystal string is parsed to a structure and
scored as AtomGen (StructureMatcher RMSD + per-parameter lattice MAE).

Reproduce:
  # adapter + dataset on Hugging Face (atomgptlab/irgpt_mistral7b, atomgptlab/irgpt_dft)
  python eval_spectra.py --adapter <method>/final --base unsloth/mistral-7b \
      --data data/ir --output runs/ir_<tag>
  # then: make_atomgen.py --probe ir --method irgpt_mistral7b \
      --gen runs/ir_<tag>/gen_greedy.json ...
"""
