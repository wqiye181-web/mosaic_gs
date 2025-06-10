# Dynamic Gaussian Splatting

## Installation

### Setup environment
To build the necessary CUDA extensions, cuda-toolkit is required. You can follow the instructions here to install it: [text](https://www.cherryservers.com/blog/install-cuda-ubuntu).

Create and activate a virtual environment:

```
sudo apt install python3.12-venv
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:
```
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
pip install huggingface_hub ninja git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch --no-build-isolation
```

Install Nerfstudio:

```
git clone https://github.com/nerfstudio-project/nerfstudio.git
cd nerfstudio
pip install --upgrade pip setuptools
pip install -e .
```

### Install the project

Clone the repository and all of its submodules:

```
git clone https://github.com/leggedrobotics/dynamic_gaussian_splatting.git
cd dynamic_gaussian_splatting
git submodule update --init --recursive
```

Install the submodules (note: make sure that the virtual environment is activated):

```
cd submodules/sam2
pip install -e .
cd ../co_tracker
pip install -e .
cd ../..
```

Install a new Nerfstudio method for dynamic gaussian splatting:

```
cd dynamic_gs_nerf
pip install -e .
cd ..
```

## Getting started

Train dynamic scene reconstruction: 

```
python simple_trainer.py default --data_dir data/hypernerf/virg/vrig-chicken/ --result_dir results/vrig-chicken
```

```
python simple_trainer.py default --data_dir /cluster/scratch/smorkva/tf_test_bag --result_dir results/tf_test_bag
```

View reconstructed dynamic scene:

```
python simple_viewer.py --ckpt results/vrig-chicken/ckpts/ckpt_29999_rank0.pt 
```
