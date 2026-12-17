"""SpectraGPT raman inverse model (ramangpt_glm4_9b).

Maps a text prompt (chemical formula + space-group number + main spectral peaks)
to a crystal string, via a QLoRA-fine-tuned LLM (unsloth/GLM-4-9B-0414). Greedy decode on the
held-out test split; the generated crystal string is parsed to a structure and
scored as AtomGen (StructureMatcher RMSD + per-parameter lattice MAE).

Reproduce:
  # adapter + dataset on Hugging Face (atomgptlab/ramangpt_glm4_9b, atomgptlab/ramangpt_dft)
  python eval_spectra.py --adapter <method>/final --base unsloth/GLM-4-9B-0414 \
      --data data/raman --output runs/raman_<tag>
  # then: make_atomgen.py --probe raman --method ramangpt_glm4_9b \
      --gen runs/raman_<tag>/gen_greedy.json ...
"""
