# Leather Carbonization SwinUNet

A machine-vision framework that finds and measures laser-induced carbonization in diode-laser-cut chrome-tanned leather. A SwinUNet model (Swin Transformer encoder with a U-Net style decoder) segments each micrograph into carbonized and heat-affected regions, and the script then measures the carbonized area, heat-affected zone width and surface texture of every cut.

<p align="center">
  <img src="examples/input/51.jpg" width="45%" alt="Laser-cut leather edge">
  &nbsp;
  <img src="examples/predictions/291_overlay.png" width="45%" alt="Predicted carbonization and heat-affected zone">
</p>
<p align="center"><em>Left, a laser-cut leather edge. Right, predicted carbonization (blue) and heat-affected zone (red).</em></p>

This work is part of my research on adaptive diode laser machining, where closed-loop stand-off distance and PWM power control were developed to reduce carbonization during cutting.

## What the code does

1. Loads image and mask pairs and resizes them to 224 × 224.
2. Trains a binary SwinUNet (`swin_tiny_patch4_window7_224` encoder from `timm`) with a combined BCE and Dice loss.
3. Predicts a mask, a probability map and a colour overlay for every image.
4. Measures each cut, including carbonized area (%), heat-affected zone width (mm) and GLCM texture features.
5. Scores every prediction against its mask with accuracy, IoU and Dice, and writes everything to a CSV.

## Repository layout

| Path | Contents |
|---|---|
| `SwinUnet.py` | Full pipeline, from dataset loading to training, inference and measurement |
| `examples/input/` | Sample leather micrographs |
| `examples/ground_truth/` | Hand-labelled masks and overlays |
| `examples/predictions/` | Model outputs (overlay, binary mask and probability map) |
| `results/results_final.csv` | Per-image measurements and segmentation scores |

## Running

```bash
pip install -r requirements.txt
python SwinUnet.py
```

Put the training images in `Set/` and their masks in `Set_Masks/`, with each mask named `<image>_mask.png`. Outputs go to `results_vis/` and `results.csv`. A GPU is used automatically when available.

## Related publications

- SwinUNet-Based Semantic Segmentation Using a Machine Vision Framework for Automated Detection of Carbonized Regions in Laser-Cut Leather. *Engineering Applications of Artificial Intelligence*, under revision.
- Investigation of SOD Control on Leather Carbonization in Diode Laser Cutting. *Materials and Manufacturing Processes*, 2022. [doi.org/10.1080/10426914.2022.2039700](https://doi.org/10.1080/10426914.2022.2039700)
- Machine Learning Hyperparameter Optimization of Control Strategies for Emission Reduction in Sustainable Leather Cutting Using Semiconductor Laser Diode. *Journal of Cleaner Production*, 2025. [doi.org/10.1016/j.jclepro.2025.146350](https://doi.org/10.1016/j.jclepro.2025.146350)

## License

MIT. See `LICENSE`.
