# MHIA-VLM

Multi-hazard (flood and landslide) detection and impact assessment from Sentinel-1/Sentinel-2 and terrain data, with physics-informed networks (PINN) and a vision-language model that writes the situation report.

Companion code of the paper *MHIA-VLM* (Earth Science Informatics, under revision).

## Pipeline

1. **Detection**: SegFormer-B2 on a 22-channel stack (SAR, optical, DEM and derived terrain layers), modality-adaptive.
2. **Disambiguation cascade**: slope and TWI rules, land cover, then PINN arbitration.
3. **PINN corroboration**: kinematic-wave flood PINN and consolidation landslide PINN.
4. **Event rule**: a hazard is confirmed only if probability > 0.6 and the area exceeds 1000 px (flood) or 200 px (landslide). Otherwise no VLM call and a fixed sentence asks for field inspection.
5. **Report**: Qwen2-VL-2B with a LoRA adapter, called only for confirmed hazards; the summary is rejected if it contains a number absent from the facts.

## Repository

| Folder | Content |
|---|---|
| `app.py`, `src/` | Streamlit application and pipeline code |
| `lora/` | LoRA data generation (rejection sampling), training and evaluation (`0_` to `4_`) |
| `experiments/` | Training, evaluation, baselines and timing scripts behind the paper tables |
| `data_prep/` | Download and preprocessing scripts |
| `outputs/results/` | JSON results of the experiments |
| `paper/` | LaTeX source |

## Run the application

```bash
conda create -n mhia-vlm python=3.10
conda activate mhia-vlm
pip install -r requirements.txt
streamlit run app.py
```

Weights are not stored in this repository (size). They are expected at:

- `outputs/best_segformer_flood_dropout_fixedmask_s0.pt`
- `outputs/best_segformer_landslide_v3_adainit.pt`
- `checkpoints/pinn_flood_kw_v3.pt`, `checkpoints/pinn_consolidation_v3.pt`
- `outputs/qwen2vl_lora_v2/` (LoRA adapter)

They are available in the Zenodo archive (see below). The base model `Qwen/Qwen2-VL-2B-Instruct` is downloaded from Hugging Face.

## Reproduce the LoRA

```bash
cd lora
python 0_make_images.py
python 1_make_contexts.py
python 2_sample_rsft.py
python 3_train_lora.py
python 4_eval.py
```

On 135 test contexts split by scene, the fraction of good summaries goes from 25.9 % (base) to 71.9 % (LoRA), gain +45.9 points (95 % CI 37.0 to 54.8). Compound events remain weak (3 of 21).

## Data and archive

Satellite inputs are public (Sentinel-1, Sentinel-2, DEM). Archive with code and weights: Zenodo, DOI to be added.

## Citation

To be completed after publication.

## License

MIT, see `LICENSE`.
