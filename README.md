# Flow Subspace Viz
Frozen SANA inference with per-block, per-evaluation dynamic PCA and Grassmann distances. No training.

## Run on an allocated A100
```bash
bash setup.sh
source .venv/bin/activate
python -m pytest tests
python -m scripts.generate --prompt "Three red apples and two green apples on a wooden table" --seed 42
python -m scripts.analyze outputs/run
python app.py --run outputs/run
```
Use a fresh --output directory for each run. Set HF_HOME to scratch before downloading weights. The setup assumes Python 3.10+ and a driver compatible with CUDA 12.4; adjust PyTorch wheel if necessary. The Slurm script is a template: add SOL account/partition options as required. UI binds localhost; use SSH port forwarding. Offline HTML and MP4 can be copied to your laptop.

PCA is centered over spatial image tokens independently for each block and evaluation. The conditional CFG branch is selected. Consecutive equal-rank bases are compared using principal angles; signs are aligned for display, not full Procrustes alignment. PC maps are not semantic labels. Raw latent previews are decoded after inference and are not predicted clean images. Evaluation indices and scheduler steps are separately recorded; UI pairs nearest saved step for the default one-evaluation-per-step scheduler. Outputs include per-block NPZ, metadata, final image, previews, HTML heatmap and activation viewer, MP4 and metrics NPZ. The first distance is undefined. No semantic or causal conclusions are implied.

GPU integration and model download have not been tested on SOL. Start with --steps 3 --output outputs/smoke. 
