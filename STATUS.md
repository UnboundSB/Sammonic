## Training Status (updated)

- **G QLoRA training launched** (PID 23548) at Tue Dec 22 2026 14:30 UTC.  
- **Dry‑run passed** – config, dataset, and libraries are all OK.  
- **Estimated runtime:** 3–6 hours on the RTX 3050 6 GB GPU (2 epochs, 8,701 samples, batch 1×16, seq 2048).  
- **Log:** Streaming to `AI/logs/g_training.log`; will finish when the GPU lease is released.  
- **Next steps:**  
  1. When training completes, verify the adapter output (`AI/model/adapters/<run_name>`).  
  2. Run a quick inference test using the live `pipeline.py` chain with the D GGUF serving‑parity check.  
  3. If successful, proceed to synthetic fill‑up toward 10K–20K scripts (rejection sampling) and finalize release assets.  

**Please turn on the GPU fans now** so the training can acquire the GPU lease and start immediately.