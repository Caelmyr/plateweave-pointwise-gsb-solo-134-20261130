FROM python:3.11-slim AS photo-environment
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
ARG PLATEWEAVE_PIP_INDEX=https://mirrors.cloud.tencent.com/pypi/simple
COPY requirements.txt .
RUN python -m pip install --index-url "$PLATEWEAVE_PIP_INDEX" --disable-pip-version-check --no-cache-dir --only-binary=:all: -r requirements.txt

FROM photo-environment
ENV PLATEWEAVE_DATA=/data
COPY plateweave plateweave
COPY web web
COPY examples examples
CMD ["python", "app.py"]
EXPOSE 8080
COPY app.py .
