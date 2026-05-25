FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

WORKDIR /workspace

ENV YOLO_CONFIG_DIR=/tmp/Ultralytics

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# CPU torchvision이 설치된 경우 CUDA 빌드로 강제 교체
RUN pip install --no-cache-dir --force-reinstall \
    torch==2.3.1 \
    torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cu121

COPY . .

#
# 빌드:
#   docker build -t waldo .
#
# 학습:
#   docker run --rm --gpus all --shm-size=16g -v "${PWD}:/workspace" waldo python train.py
#
# 추론 (test.py):
#   docker run --rm --gpus all --shm-size=16g -v "${PWD}:/workspace" waldo python test.py
#
