"""SpectraGPT edos inverse model (edosgpt_mistral7b).

Maps a text prompt (chemical formula + space-group number + main spectral
peaks) to a crystal string, via a QLoRA-fine-tuned LLM (unsloth/mistral-7b).
Greedy decode on the held-out test split; the generated crystal string is
parsed to a structure and scored as AtomGen (StructureMatcher RMSD + per-
parameter lattice MAE).

Reproduce:
  # dataset on Hugging Face:
  # knc6/characterizationbench, configuration dft_3d_edos
  python eval_spectra.py --adapter <method>/final --base unsloth/mistral-7b \
      --data data/edos --output runs/edos_<tag>
  # then: make_atomgen.py --probe edos --method edosgpt_mistral7b \
      --gen runs/edos_<tag>/gen_greedy.json ...
"""
