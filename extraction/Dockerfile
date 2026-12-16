# Two images from one Dockerfile and one lock: `pipeline` (the default, last stage) runs the
# ingestion, segmentation and enrichment workers and the pull-models role, with every step's
# extra and ffmpeg; `scene-api` runs the read-only HTTP role with its own extra only, so it
# ships no media tooling or models. Both install the same project wheel: a role process imports
# only its own subpackage and extra (see pyproject.toml), so the code a role never runs costs
# nothing but bytes. Dependencies come from pdm.lock through `pdm export`, so the images and a
# local `pdm install` agree; the runtime stages have neither pdm nor __pypackages__.
FROM python:3.14-slim AS builder
RUN pip install --no-cache-dir pdm==2.26.8
WORKDIR /build
COPY pyproject.toml pdm.lock README.md ./
RUN pdm export --prod -G segmentation -G enrichment -o pipeline.txt \
 && pdm export --prod -G scene-api -o scene-api.txt
COPY src ./src
RUN pip wheel --no-deps --no-cache-dir --wheel-dir /wheels .

# What every role shares: the non-root user, unbuffered logs, the command line.
FROM python:3.14-slim AS base
RUN useradd --create-home --uid 1000 app
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m", "scene_rag.extraction"]

FROM base AS scene-api
# Dependencies before the project wheel: a code change does not re-download them.
COPY --from=builder /build/scene-api.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY --from=builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir --no-deps /tmp/*.whl && rm /tmp/*.whl /tmp/requirements.txt
# The derivatives volume is mounted read-only here; the directory only gives it a home.
RUN mkdir -p /data/derivatives && chown -R app:app /data
USER app
WORKDIR /data

FROM base AS pipeline
# ffmpeg: audio clips in the segmentation step.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*
# Dependencies before the project wheel: a code change does not re-download them.
COPY --from=builder /build/pipeline.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY --from=builder /wheels/*.whl /tmp/
RUN pip install --no-cache-dir --no-deps /tmp/*.whl && rm /tmp/*.whl /tmp/requirements.txt
# The /data directories seed the ownership of the volumes mounted over them, so the non-root
# worker can write derivatives and the speech model cache.
RUN mkdir -p /data/media /data/derivatives /data/models && chown -R app:app /data
USER app
WORKDIR /data
