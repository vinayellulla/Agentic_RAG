FROM python:3.12-slim

# Shared libraries needed by Docling's image processing
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /usr/local/bin/uv

WORKDIR /app

# Install the exact versions from uv.lock, but use CPU-only PyTorch and skip the NVIDIA packages (several GB)
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project \
        | grep -vE '^(nvidia-|cuda-|triton)' > /tmp/requirements.txt \
    && uv pip install --system --no-cache --torch-backend=cpu -r /tmp/requirements.txt

COPY src ./src

# Run as a normal user, who only needs to write to the data folder
RUN useradd --create-home app && mkdir data && chown app data
USER app

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
