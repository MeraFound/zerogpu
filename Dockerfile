FROM python:3.11-slim

ARG RELEASE_TAG=latest
ARG CORE_SHA256=""
ARG TORCH_VERSION=2.7.1
ARG RELEASE_REPO=your-username/zerogpu-tune

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES=""

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libgomp1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE LICENSE-CORE.md /app/
COPY config/ /app/config/
COPY open_shell/ /app/open_shell/
COPY core_engine/__init__.py /app/core_engine/__init__.py

RUN set -eu; \
    case "$(uname -m)" in \
      x86_64) ARCH_TAG=linux-x86_64 ;; \
      aarch64) ARCH_TAG=linux-arm64 ;; \
      *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;; \
    esac; \
    ASSET="_core_engine-cp311-${ARCH_TAG}.so"; \
    if [ "${RELEASE_TAG}" = "latest" ]; then \
      DL="https://github.com/${RELEASE_REPO}/releases/latest/download"; \
    else \
      DL="https://github.com/${RELEASE_REPO}/releases/download/${RELEASE_TAG}"; \
    fi; \
    curl --proto "=https" --proto-redir "=https" -fsSL "${DL}/${ASSET}" -o /app/core.so; \
    EXPECTED="${CORE_SHA256}"; \
    if [ -z "${EXPECTED}" ]; then EXPECTED="$(curl --proto "=https" --proto-redir "=https" -fsSL "${DL}/${ASSET}.sha256" | cut -d' ' -f1)"; fi; \
    test "${#EXPECTED}" -eq 64; \
    test "$(sha256sum /app/core.so | cut -d' ' -f1)" = "${EXPECTED}"; \
    SUFFIX="$(python -c 'import importlib.machinery as m; print(m.EXTENSION_SUFFIXES[0])')"; \
    mv /app/core.so "/app/core_engine/_core_engine${SUFFIX}"

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir /app \
    && rm -rf /app/build \
    && python -c "import core_engine"

EXPOSE 8000 8080

ENTRYPOINT ["zerogpu"]
CMD ["--help"]
