"""SpectraGPT ir inverse model (irgpt_qwen3_4b).

Maps a text prompt (chemical formula + space-group number + main spectral peaks)
to a crystal string, via a QLoRA-fine-tuned LLM (unsloth/Qwen3-4B-Base). Greedy decode on the
held-out test split; the generated crystal string is parsed to a structure and
scored as AtomGen (StructureMatcher RMSD + per-parameter lattice MAE).

Reproduce:
  # adapter + dataset on Hugging Face (atomgptlab/irgpt_qwen3_4b, atomgptlab/irgpt_dft)
  python eval_spectra.py --adapter <method>/final --base unsloth/Qwen3-4B-Base \
      --data data/ir --output runs/ir_<tag>
  # then: make_atomgen.py --probe ir --method irgpt_qwen3_4b \
      --gen runs/ir_<tag>/gen_greedy.json ...
"""
