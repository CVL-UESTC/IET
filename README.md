# [ECCV 2026] From Local Windows to Adaptive Candidates via Individualized Exploratory: Rethinking Attention for Image Super-Resolution

This repository is an official implementation of the paper "From Local Windows to Adaptive Candidates via Individualized Exploratory: Rethinking Attention for Image Super-Resolution", ECCV, 2026.

[![arXiv](https://img.shields.io/badge/Arxiv-2601.03824-AD1C18.svg?logo=arXiv)](https://arxiv.org/abs/2601.08341v2)
[![Pretrained Models](https://img.shields.io/badge/Pretrained%20Models-AD1C18.svg?logo=Googledrive)](https://drive.google.com/drive/folders/1YzKzkGnpvbbzxarnM1fEPXu0z7ojJQrc?usp=sharing)
[![Visual Results](https://img.shields.io/badge/Visual%20Results-AD1C18.svg?logo=Googledrive)](https://drive.google.com/drive/folders/1qS8iY-sBZbikDOnDaWNFQehnB99D67rV?usp=sharing)

By [Chunyu Meng](https://openreview.net/profile?id=%7EChunyu_Meng5), [Wei Long](https://scholar.google.com/citations?user=CsVTBJoAAAAJ) and [Shuhang Gu](https://scholar.google.com/citations?user=-kSTt40AAAAJ).

> **Abstract:** Single Image Super-Resolution (SISR) is a fundamental computer vision task that aims to reconstruct a high-resolution (HR) image from a low-resolution (LR) input. Transformer-based methods have achieved remarkable performance by modeling long-range dependencies in degraded images. However, their feature-intensive attention computation incurs high computational cost. To improve efficiency, most existing approaches partition images into fixed groups and restrict attention within each group. Such group-wise attention overlooks the inherent asymmetry in token similarities, thereby failing to enable flexible and token-adaptive attention computation. To address this limitation, we propose the Individualized Exploratory Transformer (IET), which introduces a novel Individualized Exploratory Attention (IEA) mechanism that allows each token to adaptively select its own content-aware and independent attention candidates. This token-adaptive and asymmetric design enables more precise information aggregation while maintaining computational efficiency. Extensive experiments on standard SR benchmarks demonstrate that IET achieves state-of-the-art performance under comparable computational complexity.
> <img width="980" src="figures/comparison.png">
> 
> <br>
>
> <img width="980" src="figures/attention.png"> 

## 📑 Contents
1. [Environment](#environment)
1. [Installation](#installation)
1. [Inference](#inference)
1. [Training](#training)
1. [Testing](#testing)
1. [Results](#results)
1. [Visual Results](#visual-results)
1. [Visualization of Attention Distributions](#visualization-of-attention-distributions)
1. [Acknowledgements](#acknowledgements)
1. [Citation](#citation)

## <a name="environment"></a> 📢 Environment
- Python 3.11
- PyTorch 2.5.0

## <a name="installation"></a> ⚙️ Installation
For CPU inference, follow [CPU setup](#cpu-setup). The steps below cover the CUDA backend.

1. **Create conda environment and install dependencies:**
   ```bash
   git clone https://github.com/CVL-UESTC/IET.git
   cd IET
  
   conda create -n IET python=3.11
   conda activate IET
  
   pip install -r requirements.txt
   python setup.py develop
   ```

2. **Install the CUDA operators for sparse matrix operations:**
   ```bash
   cd ./ops_smm
   ./make.sh
   cd ..
   ```

   Rebuild this extension after updating IET. The model uses it for candidate
   propagation, sparse AV, and the cascaded attention update.

3. **Install [Neighborhood Attention](https://natten.org/install/):**

   Use NATTEN 0.17.5 for the packed neighborhood attention buffers.
   You can also use the .whl file provided [here](https://drive.google.com/drive/folders/1jAy1gQ31SdhwkU34b3VcUqQB7QH1hE8i?usp=sharing)
  
   ```bash
   pip install natten-0.17.5+torch250cu121-cp311-cp311-linux_x86_64.whl
   ```

### CPU setup

Use Linux with a C++17 compiler and OpenMP. The CPU backend supports inference
and evaluation without NATTEN or `ops_smm`. From the repository root, run the
following commands in your Python environment. Build the extension on the
target machine because it uses the local CPU's instruction set.

```bash
python -m pip install -r requirements.txt
(cd ops_cpu && python setup.py build_ext --inplace)
python -m unittest ops_cpu.test_correctness ops_cpu.test_cli
```

Download the [pretrained models](#pretrained-models) and put the weights in
`experiments/pretrained_models/`. For example, Classical ×2 uses
`experiments/pretrained_models/IET-SR-classical-x2.pth`.

For the Python API, use FP32 inputs and weights, `model.eval()`, and
`torch.inference_mode()` or `torch.no_grad()`. CPU attention computes in
FP32 and stores the dense probabilities passed between layers in scaled
FP16. CPU and CUDA outputs may differ slightly.

## <a name="inference"></a> 🔧 Inference
Run `inference.py` on one image or a directory. Choose `--task classical` or
`--task lightweight` and `--scale 2`, `3`, or `4` to match your checkpoint.

```bash
# For classical SR
python inference.py -i inference_image.png -o results/test/ --scale 4 --task classical
python inference.py -i inference_images/ -o results/test/ --scale 4 --task classical

# For lightweight SR
python inference.py -i inference_image.png -o results/test/ --scale 4 --task lightweight
python inference.py -i inference_images/ -o results/test/ --scale 4 --task lightweight
```

By default, `inference.py` uses CUDA when available and falls back to CPU.
To run on CPU, [build the CPU extension](#cpu-setup) and append
`--device cpu --cpu-threads 16` to any command above. Omit `--cpu-threads 16`
to use the PyTorch default. Without `-o`, outputs go to `results/cpu/inference/`
on CPU and `results/test/` on CUDA.

## <a name="training"></a> 🔩 Training
### Data Preparation
- Download the training dataset DF2K ([DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) + [Flickr2K](https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar)) and put them in the folder `./datasets`.
- It's recommanded to refer to the data preparation from [BasicSR](https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md) for faster data reading speed.

### Training Commands
- Refer to the training configuration files in `./options/train` folder for detailed settings.
- Both models validate and save checkpoints every 20,000 iterations during ×2 training from scratch and every 5,000 iterations during fine-tuning.
- For ×2 fine-tuning, use the [pretrained models](#pretrained-models) or your own ×2 weights. To change the checkpoint, edit `path.pretrain_network_g` in the [IET-light YAML](options/train/101_IET_light_SRx2_finetune.yml) or the `--force_yml` argument in the Classical command.
- IET (Classical Image Super-Resolution)
```bash
# training dataset: DF2K

# ×2 from scratch, 58×58 LR patches, 400k iterations
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --use-env --nproc_per_node=8 --master_port=1145  basicsr/train.py -opt options/train/000_IET_SRx2_scratch.yml --launcher pytorch

# ×2 fine-tuning, 82×82 LR patches, 250k iterations
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --use-env --nproc_per_node=8 --master_port=1145 basicsr/train.py -opt options/train/001_IET_SRx2_finetune.yml --launcher pytorch \
  --force_yml path:pretrain_network_g=experiments/pretrained_models/IET-SR-classical-x2.pth

# ×3 fine-tuning, 82×82 LR patches, 250k iterations
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --use-env --nproc_per_node=8 --master_port=1145  basicsr/train.py -opt options/train/002_IET_SRx3_finetune.yml --launcher pytorch

# ×4 fine-tuning, 56×56 LR patches, 250k iterations
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --use-env --nproc_per_node=8 --master_port=1145  basicsr/train.py -opt options/train/003_IET_SRx4_finetune.yml --launcher pytorch
```

- IET-light (Lightweight Image Super-Resolution)
```bash
# training dataset: DIV2K

# ×2 from scratch, 78×78 LR patches, 400k iterations
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --use-env --nproc_per_node=4 --master_port=1145  basicsr/train.py -opt options/train/100_IET_light_SRx2_scratch.yml --launcher pytorch

# ×2 fine-tuning, 99×99 LR patches, 120k iterations
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --use-env --nproc_per_node=4 --master_port=1145 basicsr/train.py -opt options/train/101_IET_light_SRx2_finetune.yml --launcher pytorch

# ×3 fine-tuning, 78×78 LR patches, 250k iterations
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --use-env --nproc_per_node=4 --master_port=1145  basicsr/train.py -opt options/train/102_IET_light_SRx3_finetune.yml --launcher pytorch

# ×4 fine-tuning, 78×78 LR patches, 250k iterations
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --use-env --nproc_per_node=4 --master_port=1145  basicsr/train.py -opt options/train/103_IET_light_SRx4_finetune.yml --launcher pytorch
```


## <a name="testing"></a> 🔨 Testing
### Data Preparation
- Download the testing data (Set5 + Set14 + BSD100 + Urban100 + Manga109 [[download](https://drive.google.com/file/d/1_4Fy9emAcqdiBwVM6FvbJU50LCtaBoMt/view?usp=sharing)]) and put them in the folder `./datasets`.

### Pretrained Models
- Download the [pretrained models](https://drive.google.com/drive/folders/1YzKzkGnpvbbzxarnM1fEPXu0z7ojJQrc?usp=sharing) and put them in the folder `./experiments/pretrained_models`.

### Testing Commands
- Refer to the testing configuration files in `./options/test` folder for detailed settings.
- The test runner disables cuDNN benchmarking so timing-based algorithm selection does not affect metric comparisons on mixed image sizes.
- IET (Classical Image Super-Resolution)
- **We have now integrated the patchwise_testing strategy into basicsr/models/iet_model.py. This update allows for successful inference on RTX 4090 GPUs without running into memory issues.**
```bash
python basicsr/test.py -opt options/test/001_IET_SRx2_scratch.yml
python basicsr/test.py -opt options/test/002_IET_SRx3_finetune.yml
python basicsr/test.py -opt options/test/003_IET_SRx4_finetune.yml
```

- IET-light (Lightweight Image Super-Resolution)
```bash
python basicsr/test.py -opt options/test/101_IET_light_SRx2_scratch.yml
python basicsr/test.py -opt options/test/102_IET_light_SRx3_finetune.yml
python basicsr/test.py -opt options/test/103_IET_light_SRx4_finetune.yml
```

To test on CPU, [build the CPU extension](#cpu-setup) and append
`--device cpu --cpu-threads 16` to any test command above. This overrides
`num_gpu` for the current run without editing the YAML. CPU logs and images
go to `results/cpu/<experiment name>/`.

## <a name="results"></a> 📈 Results
- Classical Image Super-Resolution

<img width="800" src="figures/results_classical.png">

- Lightweight Image Super-Resolution

<img width="800" src="figures/results_light.png">



## <a name="visual-results"></a> 🔎 Visual Results

<img width="800" src="figures/vis_classical.png">

<img width="800" src="figures/vis_light.png">


## <a name="visualazation-of-attention-distributions"></a> 📡 Visualization of Attention Distributions
<img width="800" src="figures/vis_attention_candidates.png">


## <a name="acknowledgements"></a> 💖 Acknowledgements
This code is built on [BasicSR](https://github.com/XPixelGroup/BasicSR), [ATD](https://github.com/LabShuHangGU/Adaptive-Token-Dictionary.git) and [PFT](https://github.com/LabShuHangGU/PFT-SR.git).

## <a name="citation"></a> 📚 Citation
```bash
@inproceedings{meng2026iet,
  title     = {From Local Windows to Adaptive Candidates via Individualized Exploratory: Rethinking Attention for Image Super-Resolution},
  author    = {Meng, Chunyu and Long, Wei and Gu, Shuhang},
  booktitle = {Computer Vision -- ECCV 2026},
  series    = {Lecture Notes in Computer Science},
  volume    = {17037},
  pages     = {1--18},
  year      = {2026},
  publisher = {Springer},
  address   = {Cham},
  doi       = {10.1007/978-3-032-37467-7_1}
}
```
