# Dynamic Gaussian Splatting

## Installation

### 1. Set up the environment

CUDA Toolkit is required to build the CUDA extensions. Follow [these instructions](https://www.cherryservers.com/blog/install-cuda-ubuntu) to install it if needed.

Create and activate the conda environment:

```bash
conda create -n "mosaic_gs" python=3.11 -y
conda activate mosaic_gs
python -m pip install --upgrade pip "setuptools<72"
```

### 2. Install PyTorch

Install PyTorch 2.6.0 with CUDA 12.4 support, then build `tiny-cuda-nn`:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

python -m pip install huggingface_hub ninja
python -m pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch --no-build-isolation
```

### 3. Install Nerfstudio

```bash
git clone https://github.com/nerfstudio-project/nerfstudio.git
cd nerfstudio
python -m pip install -e .
cd ..
```

### 4. Install PyTorch3D

PyTorch3D must be installed before the main project. Building from source is required for PyTorch 2.6+:

```bash
# Conda dependencies
conda install -c fvcore -c iopath -c conda-forge fvcore iopath -y

# Build and install PyTorch3D
python -m pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation
```

### 5. Install the project

Clone the repository and install all submodules:

```bash
git clone https://github.com/leggedrobotics/dynamic_gaussian_splatting.git
cd dynamic_gaussian_splatting
git submodule update --init --recursive

# Install SAM 2
cd submodules/sam2
python -m pip install -e . --no-build-isolation

# Install Co-Tracker
cd ../co_tracker
python -m pip install -e .

# Install the main project and its dependencies
cd ../..  
python -m pip install -e .
```

## Download data and checkpoints

| Asset | Link |
|---|---|
| NVIDIA Gaussian Marbles dataset | [Download](https://drive.google.com/file/d/1_Uvn6WrjNDCXmg0sCus03bKCaDAL0x5f/view?usp=drive_link) |
| DyCheck dataset | [Download](https://drive.google.com/file/d/1QHa7h-rLEa12oyetL8iRDk7ifkqCBivk/view?usp=drive_link) |
| BootsTAPIR checkpoint | [Download](https://drive.google.com/file/d/1E1G7_kK8u9RAmGLKfzRMlZTfnsD-LTYM/view?usp=drive_link) |

Place the BootsTAPIR checkpoint at the following path relative to your working directory:

```
tapnet/
└── checkpoints/
    └── bootstapir_checkpoint_v2.pt
```

## Reproducing the results

The training script takes three positional arguments:

```
./scripts/ns_training.sh <DATA_DIR> <METHOD> <EXP_FILE>
```

| Argument | Description |
|---|---|
| `DATA_DIR` | Path to the dataset root. The script iterates over all scene subdirectories. |
| `METHOD` | Nerfstudio method name (use `mosaic_gs_nv`). |
| `EXP_FILE` | Experiment config from `mosaic_gs/experiments/` — sets hyperparameters and parser args. |

Run the reconstruction on the NVIDIA Gaussian Marbles dataset:

```bash
./scripts/ns_training.sh <DATA_DIR>/nvidia/ mosaic_gs_nv mosaic_gs/experiments/nvidia_gauss_marbles.txt
```

Run the reconstruction on the DyCheck dataset:

```bash
./scripts/ns_training.sh <DATA_DIR>/dycheck/ mosaic_gs_nv mosaic_gs/experiments/dycheck.txt
```

Run the HALR variant (hierarchical adaptive local rigidity):

```bash
./scripts/ns_training.sh <DATA_DIR>/dycheck/ mosaic_gs_nv mosaic_gs/experiments/dycheck_halr.txt
```

The original global-rigid path remains the default. HALR caches segmentation,
tracking, initialization dictionaries, and gate diagnostics in
`<SCENE>/halr_preprocess/`; the gate labels and visualization are under
`<SCENE>/halr_preprocess/halr_gating/`.

Visual results and metrics are saved to the `results/` directory. Checkpoints and configs are saved to `outputs/`. To visualize a trained scene:

```bash
ns-viewer --load-config outputs/<CONFIG_PATH>.yml
```

