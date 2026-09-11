# Reproducible training/inference image for the rl_env project.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first for better layer caching.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install -e ".[train]"

COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests

# Default: train on the fixed-map config. Override the command as needed, e.g.
#   docker run --rm rl_env python scripts/evaluate.py --run runs/<run>
CMD ["python", "scripts/train.py", "--config", "configs/ppo.yaml"]
