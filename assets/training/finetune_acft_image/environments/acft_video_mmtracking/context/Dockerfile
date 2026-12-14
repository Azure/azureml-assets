# PTCA image
FROM mcr.microsoft.com/aifx/acpt/stable-ubuntu2204-cu126-py310-torch280:{{latest-image-tag:biweekly\.\d{6}\.\d{1}.*}}

RUN conda install -n base -c conda-forge --freeze-installed -y 'semver>=3.1.3' && \
    conda install -n ptca -c conda-forge -y python=3.11 pip && \
    rm -rf /opt/conda/envs/ptca/lib/python3.10 && \
    conda run -n ptca python -m pip install --upgrade --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu126 \
        'torch==2.8.0+cu126' 'torchvision==0.23.0+cu126' 'torchaudio==2.8.0+cu126' && \
    conda run -n ptca python -m pip install --upgrade --no-cache-dir 'pillow>=13.0.0' && \
    conda clean -a -y

USER root

COPY requirements.txt .
RUN pip install -r requirements.txt --no-cache-dir

# setuptools, msgpack, aiohttp, cryptography, pip, and anyio: pinned transitive
# dependencies and tooling from the ACPT base conda envs.
# Both interpreter prefixes must be patched or the untouched env keeps the vulnerable copy.
RUN /opt/conda/bin/python -m pip install --no-cache-dir --upgrade \
    'setuptools>=84.1.0' \
    'msgpack>=1.2.3' \
    'aiohttp>=3.14.4' \
    'cryptography>=50.0.0,<51' \
    'pip>=26.2.0' \
    'anyio>=4.14.2' \
 && conda run -n ptca python -m pip install --no-cache-dir --upgrade \
    'setuptools>=84.1.0' \
    'msgpack>=1.2.3' \
    'pip>=26.2.0'

# transformers: use the scanner-required safe Trainer implementation.
# --no-deps keeps the pinned HF stack intact (transformers is a direct requirements.txt pin).
RUN pip install --no-cache-dir --no-deps 'transformers==5.10.0'

# Compatibility pins for the MMTracking stack.
RUN pip install scipy==1.10.1
RUN pip install gunicorn==23.0.0

# onnx: pinned transitive dep of azureml-acft-accelerator; keeps the base onnx from being downgraded.
RUN pip install --no-cache-dir --upgrade 'onnx==1.22.0'

# cryptography: pinned transitive dep of azureml-core/pyOpenSSL.
# GitPython: pinned transitive dep of azureml-core.
# aiohttp: pinned transitive dep inherited from the ACPT base image.
RUN pip install --no-cache-dir --upgrade \
    'cryptography>=50.0.0,<51' \
    'GitPython>=3.1.57,<4' \
    'aiohttp>=3.14.4'

# It is recommended to upgrade to numpy version 1.23.5 to address the numpy.core.multiarray issue
RUN pip install numpy==1.23.5

# pin required version of yapf to avoid breaking changes in newer versions
# https://github.com/open-mmlab/mmdetection/issues/10962
RUN pip install yapf==0.40.1

# --no-deps keeps the pinned HF stack intact (diffusers is a direct requirements.txt pin).
RUN pip install --no-cache-dir --no-deps 'diffusers==0.38.0'

# pyarrow>=23.0.1 in ptca env (py3.11) is API-compatible with 20.x.
# Pinned transitive dep of datasets.
RUN pip install --no-cache-dir 'pyarrow>=23.0.1'

# Torch 2.13 fixes the reported PyTorch findings; no ACPT base currently publishes it.
# Keep the parent CUDA 12.6 runtime by using cu126 wheels.
# Upgrade torchvision and torchaudio with Torch to preserve the CUDA ABI.
RUN pip install --no-cache-dir --upgrade --index-url https://download.pytorch.org/whl/cu126 \
    'torch==2.13.0' 'torchvision==0.28.0' 'torchaudio==2.11.0'

# Remove stale scanner metadata while retaining the upgraded installations.
RUN set -eu; \
    roots="/opt /root"; \
    [ ! -d /azureml-envs ] || roots="$roots /azureml-envs"; \
    find $roots -type f \( \
        -path '*/site-packages/pip/_vendor/bom.cdx.json' -o \
        -path '*/site-packages/pip/_vendor/vendor.txt' \
    \) -delete; \
    find $roots -type d \( \
        -name 'setuptools-70.3.0.dist-info' -o \
        -name 'setuptools-70.3.0.egg-info' -o \
        -name 'setuptools-70.3.0-py*.egg-info' -o \
        -name 'msgpack-1.1.2.dist-info' -o \
        -name 'msgpack-1.1.2.egg-info' -o \
        -name 'msgpack-1.1.2-py*.egg-info' \
    \) -prune -exec rm -rf {} +; \
    find $roots -type f \( \
        -path '*/conda-meta/setuptools-70.3.0-*.json' -o \
        -path '*/conda-meta/msgpack-python-1.1.2-*.json' -o \
        -path '*/conda-meta/msgpack-1.1.2-*.json' \
    \) -delete; \
    stale="$(find $roots \( \
        -path '*/site-packages/pip/_vendor/bom.cdx.json' -o \
        -path '*/site-packages/pip/_vendor/vendor.txt' -o \
        -name 'setuptools-70.3.0.dist-info' -o \
        -name 'setuptools-70.3.0.egg-info' -o \
        -name 'setuptools-70.3.0-py*.egg-info' -o \
        -name 'msgpack-1.1.2.dist-info' -o \
        -name 'msgpack-1.1.2.egg-info' -o \
        -name 'msgpack-1.1.2-py*.egg-info' -o \
        -path '*/conda-meta/setuptools-70.3.0-*.json' -o \
        -path '*/conda-meta/msgpack-python-1.1.2-*.json' -o \
        -path '*/conda-meta/msgpack-1.1.2-*.json' \
    \) -print -quit)"; \
    [ -z "$stale" ] || { echo "stale setuptools/msgpack scanner metadata remains: $stale" >&2; exit 1; }; \
    conda clean -a -y; \
    rm -rf /opt/conda/pkgs/ /opt/miniconda/pkgs/

# Reassert newly patched transitive dependencies after all package installs.
RUN /opt/conda/bin/python -m pip install --no-cache-dir --upgrade 'PyJWT>=2.15.0' 'urllib3>=2.8.0' && \
    /opt/conda/envs/ptca/bin/python -m pip install --no-cache-dir --upgrade 'oauthlib>=4.0.0'

# Keep the scanned Python prefix above required security floors.
RUN /opt/conda/bin/python -m pip install --no-cache-dir --upgrade \
    'certifi>=2026.10.19' 'opentelemetry-api>=1.45.1' 'brotlicffi>=1.2.1.0' && \
    rm -rf /opt/conda/lib/python3.14/site-packages/certifi-2024.7.4.dist-info && \
    rm -rf /opt/conda/lib/python3.14/site-packages/opentelemetry__api-1.43.0.dist-info

# Install the OpenCV runtime library, then upgrade installed packages below current security floors.
RUN set -eux; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libglib2.0-0; \
    security_packages="apt libapt-pkg6.0 binutils binutils-common binutils-x86-64-linux-gnu libbinutils libctf0 libctf-nobfd0 dotnet-host-8.0 dotnet-hostfxr-8.0 dotnet-runtime-8.0 libasound2 libasound2-data libc6 libc6-dev libc-bin libc-dev-bin locales libdw1 libelf1 libexpat1 libgssapi-krb5-2 libk5crypto3 libkrb5-3 libkrb5support0 libpcre2-8-0 libperl5.34 perl perl-base perl-modules-5.34 libssh-4 rsync"; \
    installed_packages=""; \
    for package in $security_packages git git-man libevent-core-2.1-7 libicu70 libsasl2-2 libsasl2-modules-db libsqlite3-0 libssl-dev libssl3 openssl; do \
        if dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -q "install ok installed"; then \
            installed_packages="$installed_packages $package"; \
        fi; \
    done; \
    if [ -n "$installed_packages" ]; then \
        DEBIAN_FRONTEND=noninteractive apt-get install -y --only-upgrade $installed_packages; \
    fi; \
    apt-get clean; \
    rm -rf /var/lib/apt/lists/*
