FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf_cache \
    TORCH_HOME=/tmp/torch_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    libsndfile1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir runpod soundfile huggingface_hub && \
    pip install --no-cache-dir git+https://github.com/ace-step/ACE-Step.git

# Build-time smoke test so broken images never publish to GHCR
RUN python -c "from acestep.pipeline_ace_step import ACEStepPipeline; import soundfile; print('ACE-Step import OK')"

COPY handler.py /app/handler.py
RUN python -m py_compile /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
