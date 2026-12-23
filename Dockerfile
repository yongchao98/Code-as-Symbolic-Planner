# Headless demo of Code-as-Symbolic-Planner (IROS 2025): LLM agents write code that plans for robots.
#
#   docker build -t osrr/yongchao98__code-as-symbolic-planner:demo .
#   docker run --rm --network none osrr/yongchao98__code-as-symbolic-planner:demo    # no LLM, CPU only
#   docker run --rm --network none -v "$PWD/out:/out" -e DEMO_OUT=/out \
#       --user "$(id -u):$(id -g)" osrr/yongchao98__code-as-symbolic-planner:demo    # keep the results
#
# The paper uses GPT-4o (paid API). The default demo sends no LLM request: scripted, hand-written answers
# drive the unchanged upstream loops. docker/run_llm.sh uses a free local model instead (see its header).
FROM python:3.11-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libegl1 libgomp1 libvulkan1 \
 && rm -rf /var/lib/apt/lists/*

# requirements.txt has no versions: resolve it as of the last upstream commit (January 2026).
RUN pip install --no-cache-dir uv==0.5.11
ENV UV_SYSTEM_PYTHON=1 UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300
COPY requirements.txt /tmp/requirements.txt
# The programs written by the LLM import more than it lists: scipy, sympy and networkx are added for them.
RUN uv pip install --exclude-newer 2026-01-15 -r /tmp/requirements.txt scipy sympy networkx

# The benchmark counts tokens with the gpt-3.5-turbo tokenizer: cache it for runs without network.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken
RUN python -c "import tiktoken; tiktoken.encoding_for_model('gpt-3.5-turbo')" && chmod -R a+rX /opt/tiktoken

# Local model server, used only by docker/run_llm.sh (Vulkan build: NVIDIA/AMD/Intel GPU, or CPU).
ARG LLAMA_CPP=b13636
RUN mkdir /opt/llama && curl -fsSL --retry 8 --retry-all-errors \
      "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP}/llama-${LLAMA_CPP}-bin-ubuntu-vulkan-x64.tar.gz" \
    | tar xz -C /opt/llama --strip-components=1 \
 && mkdir -p /etc/vulkan/icd.d \
 && echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": "1.3"}}' \
      > /etc/vulkan/icd.d/nvidia_icd.json

COPY . /opt/planner
RUN useradd -m planner
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /opt/planner
USER planner
CMD ["python", "docker/run_benchmark.py"]
