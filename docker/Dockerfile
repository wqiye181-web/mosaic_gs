FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

RUN apt update && apt install -y curl nano ffmpeg git unzip libgl1 libglib2.0-0

WORKDIR dynamic_gs
COPY . .

ENV TORCH_CUDA_ARCH_LIST=8.6
RUN pip install -r requirements.txt
RUN pip install -r gsplat_requirements.txt
