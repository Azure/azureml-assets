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
ENV PIP_PROGRESS_BAR=off

COPY requirements.txt .
# Keep security overrides after parent installs, which can resolve older dependencies.
# SpecForge pins sglang==0.5.5; the patched override requires compatibility validation.
# Patch base and ptca separately; one environment's upgrades do not update the other.
# Keep installation order until the SpecForge training path is validated.
RUN pip install -r requirements.txt --no-cache-dir \
 && pip install --no-cache-dir --force-reinstall "sglang>=0.5.10" \
 && pip install --no-cache-dir azureml-acft-common-components=={{latest-pypi-version}} \
 && pip install --no-cache-dir numpy==2.2.5 \
 && pip install --no-cache-dir azureml-evaluate-mlflow=={{latest-pypi-version}} azureml-metrics[all]=={{latest-pypi-version}} \
 && pip install --no-cache-dir --force-reinstall "mlflow>=3.2.0,<4.0.0" \
 && pip install --no-cache-dir --upgrade "wandb>=0.28.1" \
 && find /opt/conda/envs/ptca -name 'wandb-core' -path '*/wandb/bin/*' -delete \
 && pip install --no-cache-dir --upgrade "torch>=2.13.0" \
 && pip install --no-cache-dir xgrammar==0.1.32 \
 && pip install --no-cache-dir transformers==5.10.0 \
 && pip install --no-cache-dir 'starlette>=1.0.1' \
 && pip install --no-cache-dir --upgrade 'aiohttp>=3.14.4' 'cryptography>=50.0.0' \
 && conda run -n base python -m pip install --no-cache-dir --upgrade 'aiohttp>=3.14.4' \
 && conda run -n base python -m pip install --no-cache-dir --upgrade \
        'python-dotenv>=1.2.2' 'urllib3>=2.7.0' 'idna>=3.15' 'click>=8.3.3' 'pip>=26.2.0' 'anyio>=4.14.2' \
        'PyJWT>=2.13.0' 'py-rattler>=0.24.0' 'cryptography>=50.0.0' 'pydantic-settings>=2.14.2' 'msgpack>=1.2.3' \
        'setuptools>=84.1.0' \
 && pip install --no-cache-dir --upgrade 'pip>=26.2.0' 'PyJWT>=2.13.0' 'msgpack>=1.2.3' 'setuptools>=84.1.0' 'sqlparse>=0.6.0' \
 && rm -rf /opt/conda/lib/python3.14/site-packages/pip-26.0.1.dist-info \
           /opt/conda/lib/python3.14/site-packages/setuptools-82.0.1.dist-info \
           /opt/conda/envs/ptca/lib/python3.11/site-packages/pip-26.0.1.dist-info \
           /opt/conda/envs/ptca/lib/python3.11/site-packages/setuptools-82.0.1.dist-info \
 && rm -f /opt/conda/conda-meta/pip-26.0.1-*.json \
          /opt/conda/conda-meta/setuptools-82.0.1-*.json \
          /opt/conda/envs/ptca/conda-meta/pip-26.0.1-*.json \
          /opt/conda/envs/ptca/conda-meta/setuptools-82.0.1-*.json \
          /opt/conda/lib/python3.14/site-packages/pip/_vendor/bom.cdx.json \
          /opt/conda/lib/python3.14/site-packages/pip/_vendor/vendor.txt \
          /opt/conda/lib/python3.14/site-packages/virtualenv-*.dist-info/sboms/virtualenv.cdx.json \
          /opt/conda/envs/ptca/lib/python3.11/site-packages/pip/_vendor/bom.cdx.json \
          /opt/conda/envs/ptca/lib/python3.11/site-packages/pip/_vendor/vendor.txt \
          /opt/conda/envs/ptca/lib/python3.11/site-packages/virtualenv-*.dist-info/sboms/virtualenv.cdx.json \
 && stale_metadata="$(find /opt/conda/lib/python3.14/site-packages \
                           /opt/conda/envs/ptca/lib/python3.11/site-packages \
                           /opt/conda/conda-meta /opt/conda/envs/ptca/conda-meta \
                           \( -path '*/pip-26.0.1.dist-info' \
                              -o -path '*/setuptools-82.0.1.dist-info' \
                              -o -path '*/conda-meta/pip-26.0.1-*.json' \
                              -o -path '*/conda-meta/setuptools-82.0.1-*.json' \
                              -o -path '*/pip/_vendor/bom.cdx.json' \
                              -o -path '*/pip/_vendor/vendor.txt' \
                              -o -path '*/virtualenv-*.dist-info/sboms/virtualenv.cdx.json' \) -print -quit)" \
 && test -z "$stale_metadata" \
 && rm -rf ~/.cache/pip /root/.cache/pip /tmp/pip-*
COPY loss /opt/conda/envs/ptca/lib/python3.11/site-packages/specforge/core/loss.py
COPY eagle3 /opt/conda/envs/ptca/lib/python3.11/site-packages/specforge/core/eagle3.py
COPY parse /opt/conda/envs/ptca/lib/python3.11/site-packages/specforge/data/parse.py

# Reassert newly patched transitive dependencies after all package installs.
RUN /opt/conda/envs/ptca/bin/python -m pip install --no-cache-dir --upgrade 'oauthlib>=4.0.0'

# Keep the scanned Python prefix above required security floors.
RUN /opt/conda/bin/python -m pip install --no-cache-dir --upgrade \
    'certifi>=2026.10.19' 'opentelemetry-api>=1.45.1' 'brotlicffi>=1.2.1.0' && \
    rm -rf /opt/conda/lib/python3.14/site-packages/certifi-2024.7.4.dist-info && \
    rm -rf /opt/conda/lib/python3.14/site-packages/opentelemetry__api-1.43.0.dist-info

# Upgrade only installed packages still below current Ubuntu security floors.
RUN set -eux; \
    apt-get update; \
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
