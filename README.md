# AdpSplit: Error-Driven Adaptive Splitting for Faster Geometry Discovery in 3D Gaussian Splatting

Yongjae Lee, Jingxing Li, Abhay Kumar Yadav, Rama Chellappa, Deliang Fan </br>
| [arXiv](https://arxiv.org/abs/2605.06876) | 
![Teaser image](assets/teaser.png)


## Overview

This repository provides the official implementation of AdpSplit. The CUDA implementation includes a rasterizer with [compact-box](https://github.com/fastgs/FastGS), projects split candidates, and collects high-error pixels inside each candidate footprint.

> Abstract: *Adaptive density control in 3D Gaussian Splatting (3DGS) repeatedly grows the Gaussian population through fixed-cardinality random splitting to discover useful scene structure. However, in vanilla 3DGS, its binary split operator requires many densification rounds to expose fine details, making it a bottleneck for efficient training schedules with fewer iterations. We introduce AdpSplit, an error-driven adaptive split operator that determines the number of split children and initializes the child parameters from L1-pixel-error region statistics, enabling fewer densification iterations, thus reduced training time, while preserving the rendering quality of full-schedule training. Across the MipNeRF360, Deep-Blending, and Tanks&Temples datasets, AdpSplit reduces the training time of multiple accelerated 3DGS pipelines by 9.2%-22.3% as a simple drop-in replacement for the standard split operator. With FastGS, AdpSplit matches the full-schedule PSNR on MipNeRF360 while reducing training time by 16.4%, corresponding to a 12.6x acceleration over vanilla 3DGS.*


## Quick Start
We tested this on Ubuntu 22.04.5 LTS with an NVIDIA RTX 5000 Ada 32 GB GPU. CUDA >= 12.1 (we used 12.4) is required. We recommend using a conda environment.

### Dataset
See the following links to download the datasets.
* [Tanks&Temples and Deep Blending](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip)
* [MipNeRF360](https://jonbarron.info/mipnerf360/)


Organize your datasets in the following structure:

```bash
data/
├── mipnerf360/
│   ├── bicycle/
│   ├── flowers/
│   └── ...
├── db/
│   ├── playroom/
│   └── ...
└── tandt/
    ├── truck/
    └── ...
```

### Installation and Usage

1. Clone this repository.
```bash
git clone https://github.com/ASU-ESIC-FAN-Lab/AdpSplit.git --recursive
cd AdpSplit
```

2. Set up the conda environment.
```bash
conda env create -f environment.yml
conda activate AdpSplit
```

3. Compile the submodules.
```bash
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib
pip install submodules/diff-gaussian-rasterization submodules/diff-gaussian-rasterization_adp submodules/fused-ssim submodules/simple-knn --no-build-isolation
```

4. Train the scenes.
```bash
bash train_base_adpsplit.sh
```

<details>
<summary><span style="font-weight: bold;">Command-line arguments for train.py</span></summary>

#### --use_adpsplit
Enable AdpSplit instead of the standard split operator. Default: `False`.

#### --mult
Multiplier for the compact box. Only used in `compute_errormap_adpsplit`. Default: `0.5`.

#### --loss_thresh
L1 error threshold used to select high-error pixels. Default: `0.1`.

#### --num_cams
Number of cameras sampled for AdpSplit statistics. Default: `10`.

#### --dominant_rank
Dominant direction rank used for adaptive splitting. Default: `1`.

#### --l_levels
Number of levels used for loss region analysis. Default: `3`.

#### --error_erode
Erosion radius applied to the error mask. Default: `2`.

#### --minimum_pixels
Minimum number of high-error pixels required for a candidate region. Default: `5`.

#### --merge_dist_thresh
Distance threshold for merging nearby child proposals. Default: `2.0`.

#### --merge_color_thresh
Color threshold for merging nearby child proposals. Default: `0.15`.

#### --max_child_K
Maximum number of child Gaussians created by one adaptive split. Default: `9`.

</details>

## Acknowledgements
We thank the authors of [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) and [FastGS](https://github.com/fastgs/FastGS) for their excellent work and insights.

## License
Please adhere to the licenses of [3DGS](https://github.com/graphdeco-inria/gaussian-splatting).

## Citation
If you find this repo useful, please cite:
```
@article{Lee2026AdpSplit,
  title={AdpSplit: Error-Driven Adaptive Splitting for Faster Geometry Discovery in 3D Gaussian Splatting}, 
  author={Yongjae Lee and Jingxing Li and Abhay Kumar Yadav and Rama Chellappa and Deliang Fan},
  year={2026},
  url={https://arxiv.org/abs/2605.06876}, 
}
```
