FROM nvidia/cuda:11.6.1-cudnn8-devel-ubuntu20.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt update && apt install -y \
    wget \
    curl \
    ca-certificates \
    build-essential \
    git \
    nano \
    ffmpeg \
    unzip 

RUN curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o miniconda.sh && \
    bash miniconda.sh -b -f -p /opt/conda && \
    rm miniconda.sh
ENV PATH=/opt/conda/bin:$PATH
RUN conda --version
RUN nvcc --version

WORKDIR /workspace  

RUN git clone https://github.com/hustvl/4DGaussians 
WORKDIR /workspace/4DGaussians
RUN git submodule update --init --recursive
RUN conda create -n Gaussians4D python=3.7 

RUN conda run -n Gaussians4D pip install -r requirements.txt
# RUN conda run -n Gaussians4D pip install -e submodules/depth-diff-gaussian-rasterization
# RUN conda run -n Gaussians4D pip install -e submodules/simple-knn

RUN mkdir -p data/hypernerf/virg 
RUN cd data/hypernerf/virg && wget https://github.com/google/hypernerf/releases/download/v0.1/vrig_chicken.zip && \
    unzip vrig_chicken.zip && \
    rm vrig_chicken.zip
RUN cd data/hypernerf/virg/vrig-chicken && curl -L -O https://drive.usercontent.google.com/open?id=1fUHiSgimVjVQZ2OOzTFtz02E9EqCoWr5&authuser=0
