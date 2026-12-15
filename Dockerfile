FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
       python3-pip python3-dev build-essential \
       ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

RUN ldconfig /usr/local/cuda-12.1/compat/ || true

RUN python3 -m pip install --no-cache-dir --upgrade pip
RUN python3 -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.3.1 torchaudio==2.3.1

COPY requirements.txt /requirements.txt
RUN python3 -m pip install --no-cache-dir -r /requirements.txt
# Without dependencies: deepfilternet's packaging<24 pin makes pip fall back to 0.1.6,
# which has no df.enhance.
RUN python3 -m pip install --no-cache-dir --no-deps deepfilterlib==0.5.6 deepfilternet==0.5.6
# Fail the build if the model cannot load, and keep the model in the image.
RUN python3 -c "from df.enhance import init_df, enhance; init_df('DeepFilterNet3')"

COPY . .

ENV PYTHONUNBUFFERED=1 \
    DFN_MODEL=DeepFilterNet3 \
    HF_HOME=/root/.cache/huggingface \
    TORCH_HOME=/root/.cache/torch

CMD ["python3", "-u", "handler.py"]
