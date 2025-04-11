FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

RUN nvcc --version
RUN apt update && apt install -y \
    curl \
    ca-certificates \
    build-essential \
    git \
    libomp-dev \
    libopenblas-dev \
    libatlas-base-dev \
    nano \
    ffmpeg \
    unzip \
    sudo \
    libomp-dev \
    libopenblas-dev

RUN curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o miniconda.sh && \
    bash miniconda.sh -b -f -p /opt/conda && \
    rm miniconda.sh

ENV PATH=/opt/conda/bin:$PATH
RUN conda --version
RUN nvcc --version

RUN adduser --disabled-password --gecos "" devuser
RUN adduser devuser sudo
RUN echo 'devuser ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/devuser
USER devuser
ENV TORCH_CUDA_ARCH_LIST=8.6

WORKDIR /workspace  
COPY conda_envs conda_envs

RUN conda env create -f conda_envs/main.yml
RUN conda run -n main pip install -r conda_envs/gsplat_requirements.txt

# Optional: Original papers

COPY scripts scripts
RUN sh scripts/install_org_papers.sh

RUN mkdir /workspace/dynamic_gs
WORKDIR /workspace/dynamic_gs

