"""SpectraGPT edos inverse model (edosgpt_qwen3_4b).

Maps a text prompt (chemical formula + space-group number + main spectral peaks)
to a crystal string, via a QLoRA-fine-tuned LLM (unsloth/Qwen3-4B-Base). Greedy decode on the
held-out test split; the generated crystal string is parsed to a structure and
scored as AtomGen (StructureMatcher RMSD + per-parameter lattice MAE).

Reproduce:
  # adapter + dataset on Hugging Face (atomgptlab/edosgpt_qwen3_4b, atomgptlab/edosgpt_dft)
  python eval_spectra.py --adapter <method>/final --base unsloth/Qwen3-4B-Base \
      --data data/edos --output runs/edos_<tag>
  # then: make_atomgen.py --probe edos --method edosgpt_qwen3_4b \
      --gen runs/edos_<tag>/gen_greedy.json ...
"""
