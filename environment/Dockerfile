FROM python:3.13-slim-bookworm
RUN pip install --no-cache-dir numpy==2.3.2 scipy==1.16.1
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY study/ /app/study/
COPY cohort-manifest.json /app/cohort-manifest.json
COPY config.json /app/config.json
COPY SPEC.md /app/SPEC.md
RUN mkdir -p /app/output
CMD ["sleep", "infinity"]
