# ============================================================
# AdversaShield Dockerfile — 多阶段构建
# CV 对抗样本攻击与防御演示库
# ============================================================

FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- 运行时 ----------
FROM python:3.12-slim AS runtime

LABEL maintainer="AdversaShield Contributors"
LABEL description="AdversaShield - CV对抗样本攻击与防御演示库"
LABEL version="0.1.0"

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -e .

RUN groupadd -r adversashield && \
    useradd -r -g adversashield -m adversashield && \
    mkdir -p /data /outputs && \
    chown -R adversashield:adversashield /app /data /outputs

USER adversashield

VOLUME ["/data", "/outputs"]

ENV PYTHONUNBUFFERED=1

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "from adversashield.utils.logger import logger; print('OK')" || exit 1

ENTRYPOINT ["python", "-m", "adversashield"]
CMD ["--help"]
