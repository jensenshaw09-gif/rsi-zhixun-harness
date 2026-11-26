# syntax=docker/dockerfile:1
FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS dependencies
COPY runtime/contest/requirements.txt /tmp/requirements.txt
RUN --mount=from=contest_sdk,target=/official,readonly \
    echo '7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af  /official/contest-harness-sdk-1.0.4.tar.gz' | sha256sum -c - \
    && python -m pip install --no-cache-dir --target /opt/harness-deps --require-hashes -r /tmp/requirements.txt \
    && python -m pip install --no-cache-dir --no-deps --target /opt/harness-deps /official/contest-harness-sdk-1.0.4.tar.gz \
    && tar -xOzf /official/contest-harness-sdk-1.0.4.tar.gz contest-harness-sdk-1.0.4/template/harness.py > /opt/harness.py

FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
COPY --from=dependencies /opt/harness-deps /opt/harness-deps
COPY --from=dependencies /opt/harness.py /app/harness.py
COPY src/trainer_harness /app/src/trainer_harness
COPY runtime/contest/contest_submission.py /app/contest_submission.py
COPY --from=official_baselines /cpu-a-guide-20261110-v1/baselines /opt/official-baselines/cpu-a-guide-20261110-v1/baselines
COPY --from=official_baselines /cpu-a-guide-20261110-v1/checkpoint.npz /opt/official-baselines/cpu-a-guide-20261110-v1/checkpoint.npz
COPY --from=official_baselines /cpu-b-rul-20261110-v1/baselines /opt/official-baselines/cpu-b-rul-20261110-v1/baselines
COPY --from=official_baselines /cpu-b-rul-20261110-v1/checkpoint.npz /opt/official-baselines/cpu-b-rul-20261110-v1/checkpoint.npz
COPY --from=official_baselines /cpu-c-guide-20261110-v1/baselines /opt/official-baselines/cpu-c-guide-20261110-v1/baselines
COPY --from=official_baselines /cpu-c-guide-20261110-v1/checkpoint.npz /opt/official-baselines/cpu-c-guide-20261110-v1/checkpoint.npz
ENV PYTHONPATH=/app/src:/opt/harness-deps PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BASELINE_CPU_THREADS=1 LOKY_MAX_CPU_COUNT=1 HOME=/tmp
WORKDIR /app
USER 65532:65532
CMD ["python3", "/app/harness.py", "describe"]
