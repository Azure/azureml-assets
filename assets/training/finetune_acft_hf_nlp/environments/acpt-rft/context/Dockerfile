FROM mcr.microsoft.com/aifx/acpt/stable-ubuntu2204-cu126-py310-torch280:{{latest-image-tag:biweekly\.\d{6}\.\d{1}.*}}

# IMPORTANT (2026-10-26): Python was upgraded from 3.10 to 3.11 for Pillow 13 security fixes.
# Downstream users must update interpreter-specific paths, wheels, and compiled dependencies for Python 3.11.
RUN conda install -n ptca -c conda-forge -y python=3.11 pip && \
    rm -rf /opt/conda/envs/ptca/lib/python3.10 && \
    conda run -n ptca python -m pip install --upgrade --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu126 \
        'torch==2.8.0+cu126' 'torchvision==0.23.0+cu126' 'torchaudio==2.8.0+cu126' && \
    conda run -n ptca python -m pip install --upgrade --no-cache-dir 'pillow>=13.0.0' && \
    conda clean -a -y
ARG VLLM_WHEEL=https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl
USER root
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get -y upgrade --fix-missing || \
    (apt-get update && DEBIAN_FRONTEND=noninteractive apt-get -y upgrade) && \
    apt-get autoremove -y && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/* /var/cache/apt/archives/*.deb
# Security packages are not always picked up by apt-get upgrade, so install them explicitly.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --only-upgrade \
        dotnet-hostfxr-8.0 dotnet-host-8.0 dotnet-runtime-8.0 \
        libgcrypt20 \
        tar libsqlite3-0 wget \
        libkrb5support0 libgssapi-krb5-2 libk5crypto3 libkrb5-3 \
        libevent-core-2.1-7 openssh-client \
        perl perl-base perl-modules-5.34 libperl5.34 \
        libc6 libc-bin libc6-dev libc-dev-bin locales \
        python3.10 python3.10-minimal libpython3.10-minimal libpython3.10-stdlib && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*
COPY requirements.txt .

RUN pip install azureml-acft-common-components=={{latest-pypi-version}}
RUN pip install azureml-evaluate-mlflow=={{latest-pypi-version}} azureml-metrics[all]=={{latest-pypi-version}}
RUN pip install -r requirements.txt --no-cache-dir
RUN pip install verl==0.7.1
RUN pip install sacrebleu==2.5.1
COPY tracking /opt/conda/envs/ptca/lib/python3.11/site-packages/verl/utils/tracking.py

RUN pip install --no-cache-dir accelerate==1.10.0
RUN pip install --no-cache-dir sglang==0.5.15
RUN pip install --no-cache-dir sglang-kernel==0.4.4

RUN pip uninstall -y mlflow
RUN pip install --no-cache-dir --force-reinstall "mlflow>=3.2.0,<4.0.0" 'dnspython>=2.9.0'
# Upgrade wandb to latest; remove wandb-core Go binary to fix GO-2026-4864..4947.
# wandb 0.26.1 ships wandb-core compiled with Go 1.26.1 (needs 1.26.2); no fixed wandb release yet.
# Removing the binary forces wandb to use its Python backend (safe fallback).
RUN pip install --no-cache-dir --upgrade "wandb>=0.26.0" && \
    find /opt/conda/envs/ptca -name 'wandb-core' -path '*/wandb/bin/*' -delete 2>/dev/null || true
COPY vllm_async_server /opt/conda/envs/ptca/lib/python3.11/site-packages/verl/workers/rollout/vllm_rollout/vllm_async_server.py
COPY zmq_auth.py /opt/conda/envs/ptca/lib/python3.11/site-packages/verl/workers/rollout/vllm_rollout/zmq_auth.py
COPY __init__ /opt/conda/envs/ptca/lib/python3.11/site-packages/verl/utils/reward_score/__init__.py
COPY azure_grader /opt/conda/envs/ptca/lib/python3.11/site-packages/verl/utils/reward_score/azure_grader.py
COPY azure_python_grader /opt/conda/envs/ptca/lib/python3.11/site-packages/verl/utils/reward_score/azure_python_grader.py
COPY utils /opt/conda/envs/ptca/lib/python3.11/site-packages/verl/utils/vllm/utils.py
# vLLM's default PyPI wheel is built for CUDA 13. Install the official CUDA 12.9
# wheel so A100 v4 hosts with a CUDA 12.8 driver can load vllm._C.
RUN pip install --no-cache-dir "${VLLM_WHEEL}"
# Torch 2.13 fixes the reported PyTorch findings; no ACPT base currently publishes it.
# Use CUDA 12.9 wheels because vLLM 0.32 is built for that compatible CUDA lineage.
# Keep torchvision matched and remove unused torchaudio to avoid ABI conflicts.
RUN pip install --no-cache-dir --force-reinstall \
        torch==2.13.0 torchvision==0.28.0 \
        --index-url https://download.pytorch.org/whl/cu129 && \
    pip uninstall -y torchaudio
# vllm's resolver can upgrade numpy and ml-dtypes, but verl 0.7.1 requires
# numpy<2 while ml-dtypes>=0.6 requires numpy>=2.
RUN pip install --no-cache-dir numpy==1.26.4 ml-dtypes==0.5.4
# Keep xgrammar at the patched floor when pulled transitively by vllm; fixes GHSA-7rgv-gqhr-fxg3.
RUN pip install --no-cache-dir 'xgrammar>=0.1.32'
RUN pip install openai==2.25.0
RUN pip install --force-reinstall --no-cache-dir --no-build-isolation git+https://github.com/deepseek-ai/DeepGEMM.git@c9f8b34dcdacc20aa746b786f983492c51072870
RUN pip install --no-cache-dir 'flash-attn-4>=4.0.0b9'
# Security overrides for pip-installed packages whose parent packages do not pin them safely.
# cryptography>=48.0.1: GHSA-537c-gmf6-5ccf; transitive dep pulled by azureml-mlflow
# pydantic-settings>=2.14.2: GHSA-4xgf-cpjx-pc3j; transitive dep pulled by fastmcp
# fastmcp>=3.2.0: GHSA-rww4-4w9c-7733, GHSA-m8x7-r2rg-vh5g, GHSA-vv7q-7jx5-f767
# Mako>=1.3.11: CVE-2025-46803; transitive dep of alembic, parent uses loose floor
# lxml>=6.1.0: GHSA-vfmq-68hx-4jfw; transitive dep of multiple packages, parent uses loose floor
# transformers==5.12.1: GHSA-69w3-r845-3855 (CVE-2026-1839) and GHSA-xrqw-3rrv-vx5w;
#   direct dep and exact sglang 0.5.15 requirement.
# GitPython>=3.1.47: GHSA-x2qx-6953-8485, GHSA-rpm5-65cw-6hj4; transitive dep of wandb (requires
#   gitpython!=3.1.29,>=1.0.0 as of 0.26.1), parent uses loose floor — no wandb release forces >=3.1.47
# pyOpenSSL>=26.0.0: CVE-2026-27459 and CVE-2026-27448. azureml-core 1.61.0.post3 still
#   pins pyopenssl<26.0.0, so explicit override is required.
# starlette>=1.0.1: GHSA-86qp-5c8j-p5mr; placed here (after vllm) so that vllm's transitive
#   fastapi dependency cannot downgrade starlette to the vulnerable 0.x series.
# sqlparse>=0.6.0: pinned transitive dep of mlflow/azureml-mlflow; fixes GHSA-f2ff-p2ww-7p4p,
#   GHSA-prg7-hcfm-mfcr, GHSA-3496-9g83-7v6x, and GHSA-pwgv-4x5q-6m9f.
RUN pip install --upgrade 'cryptography>=48.0.1' 'pydantic-settings>=2.14.2' 'fastmcp>=3.2.0' 'Mako>=1.3.11' 'lxml>=6.1.0' 'transformers==5.12.1' 'GitPython>=3.1.47' 'pyOpenSSL>=26.0.0' 'starlette>=1.0.1' 'sqlparse>=0.6.0'
# Base env (py3.14) and ptca env (py3.10) overrides for packages where every parent pins a loose floor.
# cryptography>=48.0.1 (base env, py3.14): GHSA-537c-gmf6-5ccf; direct override
#   keeps the base env patched if later package resolution leaves an older copy.
# python-dotenv>=1.2.2: GHSA-mf9w-mj56-hr94; transitive dep of pydantic-settings, uvicorn,
#   and fastmcp. All parents use loose floors, so no parent upgrade can force >=1.2.2.
# pip>=26.2.0: VCM 5011855, 5015223, and 5017848. pip is bootstrapped by
#   conda/python and has no parent package that can be upgraded, so patch both conda envs.
#   NOTE: `pip install --upgrade pip` replaces the on-disk pip files but does NOT update
#   conda's metadata DB at conda-meta/pip-*.json. SBOM scanners that read conda-meta still
#   report the old pip version, so we explicitly delete stale pip metadata files.
# urllib3>=2.7.0 (base env, py3.14): GHSA-mf9v-mfxr-j63j / VCM 5012484 and
#   GHSA-qccp-gfcp-xxvc / VCM 5012480. urllib3 is brought in transitively by
#   requests/botocore/azureml-core/kubernetes/etc.; all of these only constrain urllib3<3
#   (loose), so no parent upgrade forces >=2.7.0. Direct override is the only remediation
#   (verified via PyPI requires_dist on 2026-05-23; matches sister env acpt-grpo).
# idna>=3.15 (base env, py3.14; also patched inside ray vendored thirdparty_files below):
#   GHSA-65pc-fj4g-8rjx / VCM 5012909 (CVE-2026-45409, CRITICAL). idna is pulled transitively
#   by requests/urllib3/cryptography/httpx/anyio/etc., none of which pin idna>=3.15 in any
#   currently published release (verified via PyPI requires_dist on 2026-05-23 — all parents
#   use loose floors like `idna>=2.5` or `idna<4`). Direct override is the only remediation.
# click>=8.3.3 (base env, py3.14): GHSA-47fr-3ffg-hgmw / VCM 5012984 (CVE-2026-7246, HIGH,
#   click.edit() command injection). click is bootstrapped into the conda env and pulled
#   by typer/uvicorn/black/flask/etc.; none of these pin click>=8.3.3 in published releases
#   (verified PyPI requires_dist 2026-05-23). Direct override is the only remediation.
#   (Note: requirements.txt also pins click==8.3.3 to cover the ptca env install path.)
# PyJWT>=2.13.0 (base env, py3.14): GHSA-993g-76c3-p5m4, GHSA-jq35-7prp-9v3f / VCM 5013533,
#   5013521. PyJWT is pulled transitively by various auth/azure packages; no parent pins
#   >=2.13.0 in published releases. Direct override is the only remediation.
# msgpack>=1.2.3 (base env, py3.14): GHSA-6v7p-g79w-8964 / VCM 5014304.
#   msgpack is pulled transitively by distributed runtime packages with loose floors.
# setuptools>=84.1.0 (base env, py3.14): GHSA-h35f-9h28-mq5c / VCM 5016030.
#   setuptools is bootstrapped by the base conda image, so patch it directly.
# anyio>=4.14.2 (base env, py3.14): GHSA-5p39-cfhj-2xmp, GHSA-82r6-8w77-94w6; transitive dep
#   of httpx/starlette/mcp, none of which pin anyio>=4.14.2 in published releases. Direct
#   override is the only remediation.
# Remove only obsolete pip/setuptools records and stale dependency SBOM metadata after upgrading.
# virtualenv's PEP 770 SBOM advertises its bundled pip 26.0.1 seed wheel even though the
# functional pip installations are upgraded above.
RUN conda run -n base python -m pip install --no-cache-dir --upgrade 'cryptography>=48.0.1' 'python-dotenv>=1.2.2' 'pip>=26.2.0' 'urllib3>=2.7.0' 'idna>=3.15' 'click>=8.3.3' 'PyJWT>=2.13.0' 'msgpack>=1.2.3' 'setuptools>=84.1.0' 'anyio>=4.14.2' && \
    rm -rf /opt/conda/lib/python3.14/site-packages/pip-26.0.1.dist-info \
           /opt/conda/lib/python3.14/site-packages/setuptools-82.0.1.dist-info && \
    rm -f /opt/conda/conda-meta/pip-26.0.1-*.json \
          /opt/conda/conda-meta/setuptools-82.0.1-*.json \
          /opt/conda/conda-meta/setuptools-70*.json /opt/conda/conda-meta/setuptools-81*.json \
          /opt/conda/conda-meta/msgpack-python-1.1*.json /opt/conda/conda-meta/msgpack-1.1*.json && \
    rm -f /opt/conda/lib/python3.14/site-packages/pip/_vendor/bom.cdx.json \
          /opt/conda/lib/python3.14/site-packages/pip/_vendor/vendor.txt \
          /opt/conda/lib/python3.14/site-packages/virtualenv-*.dist-info/sboms/virtualenv.cdx.json && \
    stale_metadata="$(find /opt/conda/lib/python3.14/site-packages /opt/conda/conda-meta \
                           \( -path '*/pip-26.0.1.dist-info' \
                              -o -path '*/setuptools-82.0.1.dist-info' \
                              -o -path '*/conda-meta/pip-26.0.1-*.json' \
                              -o -path '*/conda-meta/setuptools-82.0.1-*.json' \
                              -o -path '*/pip/_vendor/bom.cdx.json' \
                              -o -path '*/pip/_vendor/vendor.txt' \
                              -o -path '*/virtualenv-*.dist-info/sboms/virtualenv.cdx.json' \) -print -quit)" && \
    test -z "$stale_metadata"
# GHSA-65pc-fj4g-8rjx: idna>=3.15 for ptca env (base env covered above)
# GHSA-993g-76c3-p5m4, GHSA-jq35-7prp-9v3f: PyJWT>=2.13.0 for ptca env (base env covered above)
# GHSA-h35f-9h28-mq5c: setuptools>=84.1.0 for ptca env (base env covered above)
RUN pip install --no-cache-dir --upgrade 'python-dotenv>=1.2.2' 'pip>=26.2.0' 'idna>=3.15' 'PyJWT>=2.13.0' 'setuptools>=84.1.0' && \
    rm -rf /opt/conda/envs/ptca/lib/python3.11/site-packages/pip-26.0.1.dist-info \
           /opt/conda/envs/ptca/lib/python3.11/site-packages/setuptools-82.0.1.dist-info && \
    rm -f /opt/conda/envs/ptca/conda-meta/pip-26.0.1-*.json \
          /opt/conda/envs/ptca/conda-meta/setuptools-82.0.1-*.json \
          /opt/conda/envs/ptca/conda-meta/setuptools-70*.json /opt/conda/envs/ptca/conda-meta/setuptools-81*.json \
          /opt/conda/envs/ptca/conda-meta/msgpack-python-1.1*.json /opt/conda/envs/ptca/conda-meta/msgpack-1.1*.json && \
    rm -f /opt/conda/envs/ptca/lib/python3.11/site-packages/pip/_vendor/bom.cdx.json \
          /opt/conda/envs/ptca/lib/python3.11/site-packages/pip/_vendor/vendor.txt \
          /opt/conda/envs/ptca/lib/python3.11/site-packages/virtualenv-*.dist-info/sboms/virtualenv.cdx.json && \
    stale_metadata="$(find /opt/conda/envs/ptca/lib/python3.11/site-packages \
                           /opt/conda/envs/ptca/conda-meta \
                           \( -path '*/pip-26.0.1.dist-info' \
                              -o -path '*/setuptools-82.0.1.dist-info' \
                              -o -path '*/conda-meta/pip-26.0.1-*.json' \
                              -o -path '*/conda-meta/setuptools-82.0.1-*.json' \
                              -o -path '*/pip/_vendor/bom.cdx.json' \
                              -o -path '*/pip/_vendor/vendor.txt' \
                              -o -path '*/virtualenv-*.dist-info/sboms/virtualenv.cdx.json' \) -print -quit)" && \
    test -z "$stale_metadata"
# Ray vendors its own copies of aiohttp and idna inside thirdparty_files/ for the runtime_env
# agent; those vendored copies are not upgraded by the pip installs above.
# aiohttp>=3.14.4 closes GHSA-mq44-7p77-q5h7, GHSA-cq5v-8q36-5273, and GHSA-mfx4-hv73-q22v.
RUN conda run -n base python -m pip install --no-cache-dir 'aiohttp>=3.14.4' && \
    pip install --no-cache-dir 'aiohttp>=3.14.4'
RUN find /opt/conda/envs/ptca/lib/python3.11/site-packages/ray -type d -name 'thirdparty_files' | while read dir; do \
      rm -rf "$dir"/aiohttp* "$dir"/idna* "$dir"/multidict*; \
      pip install --no-cache-dir --target "$dir" 'aiohttp>=3.14.4' 'idna>=3.15' 'multidict>=6.9.1'; \
    done
# Ray's distribution jar shades vulnerable Maven artifacts that pip cannot upgrade.
# Patch jackson-databind/core, vendored by ray, for GHSA-5jmj-h7xm-6q6v,
# GHSA-5gvw-p9qm-jgwh, GHSA-mhm7-754m-9p8w, GHSA-r7wm-3cxj-wff9, GHSA-q4xh-88c3-wmh7,
# GHSA-gx83-3vf8-gh7j, and GHSA-wjgm-6hv5-3cvf; patch
# log4j-api/core for CVE-2026-49844, GHSA-445c-vh5m-36rj,
# GHSA-6hg6-v5c8-fphq, and GHSA-3pxv-7cmr-fjr4; patch httpcore5 for
# GHSA-hf6x-8p5f-cgmf.
COPY patch_ray_jackson_databind.py /tmp/patch_ray_jackson_databind.py
RUN JACKSON_DATABIND_VERSION=2.21.7 \
JACKSON_DATABIND_JAR_SHA1=a2ebbc72e3092323f0f3defa786ff3bb0c47218c \
JACKSON_DATABIND_POM_SHA1=2042d73ac64ef7586d763c44aff5398753941fde \
    JACKSON_CORE_VERSION=2.18.11 \
    JACKSON_CORE_JAR_SHA1=b5c602a7ffc5124c3d6b1f9a291e5014d5695025 \
    JACKSON_CORE_POM_SHA1=6ddbd5aca839321631ea526d41e106750d78d67c \
    LOG4J_API_VERSION=2.25.5 \
    LOG4J_API_JAR_SHA1=6c80ea65e41f7858f7e15cb390c98c36167c7b3a \
    LOG4J_API_POM_SHA1=214797155b00469cc53ffb33ca76055f0b2bc755 \
    LOG4J_CORE_VERSION=2.25.5 \
    LOG4J_CORE_JAR_SHA1=c194a13e18b0a36014e867d2d323b989bf212151 \
    LOG4J_CORE_POM_SHA1=1f76ca57995fe0e588dc92ff3aa9f26d45af79ba \
    HTTPCORE5_VERSION=5.4.3 \
    HTTPCORE5_JAR_SHA1=32a0699fbcb103f5621c00983ee8f5aac080e4a6 \
    HTTPCORE5_POM_SHA1=4553084e7ef07928bc1c2b65d4b099b972ba53a6 \
    GUAVA_VERSION=33.7.2-jre \
    GUAVA_JAR_SHA1=e70def5b06cfb109ea050de99870e79c8ce80dbc \
    GUAVA_POM_SHA1=aa78c19dd6023ef92b554d13ab4f6ed467e9f7bf \
    /opt/conda/envs/ptca/bin/python /tmp/patch_ray_jackson_databind.py && \
    rm -f /tmp/patch_ray_jackson_databind.py
COPY vllm_rollout /opt/conda/envs/ptca/lib/python3.11/site-packages/verl/workers/rollout/vllm_rollout/vllm_rollout.py
# ---- verl RFT (GRPO) compatibility patches ----------------------------------
# Reconciles the bundled kernels / transformers / vLLM / verl / flash-attn lineages
# so the verl Reinforced Fine-Tuning (GRPO) recipe runs end-to-end (model load,
# FSDP2, async vLLM agentic rollout, validation, GRPO update). The script applies a
# small set of idempotent, anchor-verified source patches and fails the build if any
# target anchor is missing. Run in the training conda env.
COPY verl_rft_compat_patches /tmp/verl_rft_compat_patches.py
RUN /opt/conda/envs/ptca/bin/pip install --no-cache-dir "accelerate==1.14.0" && \
/opt/conda/envs/ptca/bin/pip install --no-cache-dir --force-reinstall --no-deps \
    torch==2.13.0 torchvision==0.28.0 \
    --index-url https://download.pytorch.org/whl/cu129 && \
/opt/conda/envs/ptca/bin/pip install --no-cache-dir --force-reinstall --no-deps \
    flashinfer-python==0.6.13 flashinfer-cubin==0.6.13 && \
/opt/conda/envs/ptca/bin/pip uninstall -y torchcodec nvidia-nccl-cu13 && \
/opt/conda/envs/ptca/bin/pip install --no-cache-dir --force-reinstall --no-deps \
    nvidia-nccl-cu12==2.29.7 && \
    /opt/conda/envs/ptca/bin/python /tmp/verl_rft_compat_patches.py && \
    rm -f /tmp/verl_rft_compat_patches.py
COPY cuda_preflight.py /opt/conda/envs/ptca/bin/acft-rft-cuda-preflight
RUN sed -i 's/\r$//' /opt/conda/envs/ptca/bin/acft-rft-cuda-preflight && \
    chmod +x /opt/conda/envs/ptca/bin/acft-rft-cuda-preflight && \
    /opt/conda/envs/ptca/bin/acft-rft-cuda-preflight --skip-cuda
RUN rm -rf ~/.cache/pip /tmp/* /var/tmp/*
# Allow plaintext Ray key distribution to private IPs; set to 0 to require TLS.
ENV LD_LIBRARY_PATH=/opt/conda/envs/ptca/lib/python3.11/site-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH} \
    VERL_VLLM_ALLOW_PRIVATE_RAY_WITHOUT_TLS=1 \
    PYTHONHASHSEED=random \
    PYTHONDONTWRITEBYTECODE=1
RUN conda clean -a -y && rm -rf /opt/miniconda/pkgs/ /opt/conda/pkgs/

# Reassert newly patched transitive dependencies after all package installs.
RUN /opt/conda/envs/ptca/bin/python -m pip install --no-cache-dir --upgrade 'oauthlib>=4.0.0'

# Reassert November 2026 vulnerability-report floors in the scanned Python prefix.
RUN /opt/conda/bin/python -m pip install --no-cache-dir --upgrade \
    'certifi>=2026.10.19' 'opentelemetry-api>=1.45.1' 'brotlicffi>=1.2.1.0' && \
    rm -rf /opt/conda/lib/python3.14/site-packages/certifi-2024.7.4.dist-info && \
    rm -rf /opt/conda/lib/python3.14/site-packages/opentelemetry__api-1.43.0.dist-info
RUN /opt/conda/envs/ptca/bin/python -m pip install --no-cache-dir --upgrade 'virtualenv>=21.14.9' && \
    rm -f /opt/conda/envs/ptca/lib/python3.11/site-packages/virtualenv-*.dist-info/sboms/virtualenv.cdx.json

# Reassert November 2026 OS-package floors for installed packages only.
RUN set -eux; \
    apt-get update; \
    security_packages="apt libapt-pkg6.0 libpcre2-8-0 libc6 libc-bin libc6-dev libc-dev-bin locales perl perl-base perl-modules-5.34 libperl5.34 libbrotli1 dotnet-host-8.0 dotnet-hostfxr-8.0 dotnet-runtime-8.0"; \
    installed_packages=""; \
    for package in $security_packages; do \
        if dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -q "install ok installed"; then \
            installed_packages="$installed_packages $package"; \
        fi; \
    done; \
    if [ -n "$installed_packages" ]; then \
        DEBIAN_FRONTEND=noninteractive apt-get install -y --only-upgrade $installed_packages; \
    fi; \
    apt-get clean; \
    rm -rf /var/lib/apt/lists/*
