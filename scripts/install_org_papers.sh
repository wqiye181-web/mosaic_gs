#!/bin/bash

mkdir org_papers

# Gaussian Flow
conda env create -f conda_envs/gauss_flow.yml

cd org_papers
git clone https://github.com/NJU-3DV/Gaussian-Flow.git && cd Gaussian-Flow

git clone https://github.com/pointrix-project/pointrix.git --recursive && cd pointrix
cd msplat
conda run -n gauss_flow pip install .

cd ..
conda run -n gauss_flow pip install -r requirements.txt
conda run -n gauss_flow pip install .
conda run -n gauss_flow pip install git+https://github.com/Linyou/polyfourier.git
