FROM pytorch/pytorch:2.5.0-cuda12.4-cudnn9-devel

RUN apt-get update && apt-get install -y \
    curl \
    nano \
    git \
    unzip

ENV TORCH_CUDA_ARCH_LIST=8.6

COPY dynamic_gs dynamic_gs
WORKDIR dynamic_gs  

RUN pip install -r gsplat_requirements.txt

RUN mkdir -p data/hypernerf/virg && cd data/hypernerf/virg && curl -L -O https://github.com/google/hypernerf/releases/download/v0.1/vrig_chicken.zip && \
    unzip vrig_chicken.zip && \
    rm vrig_chicken.zip
