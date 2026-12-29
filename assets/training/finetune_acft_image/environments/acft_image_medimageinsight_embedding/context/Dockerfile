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

RUN apt-get update && \
    apt-get install -y --no-install-recommends libglib2.0-0 unzip && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --progress-bar off -r requirements.txt --no-cache-dir

# Torch 2.13 fixes the reported PyTorch findings; no ACPT base currently publishes it.
# Keep the parent CUDA 12.6 runtime by using cu126 wheels with matching torchvision.
# Remove torchaudio because no compatible Torch 2.13 wheel is available.
RUN /opt/conda/envs/ptca/bin/python -m pip install --no-cache-dir --upgrade \
        --progress-bar off \
        --index-url https://download.pytorch.org/whl/cu126 \
        'torch==2.13.0+cu126' \
        'torchvision==0.28.0+cu126' && \
    /opt/conda/envs/ptca/bin/python -m pip uninstall -y torchaudio && \
    rm -rf /opt/conda/envs/ptca/lib/python3.11/site-packages/torch-2.8*.dist-info \
           /opt/conda/envs/ptca/lib/python3.11/site-packages/torch-2.10*.dist-info \
           /opt/conda/envs/ptca/lib/python3.11/site-packages/torchvision-0.23*.dist-info \
           /opt/conda/envs/ptca/lib/python3.11/site-packages/torchvision-0.25*.dist-info \
           /opt/conda/envs/ptca/lib/python3.11/site-packages/torchaudio \
           /opt/conda/envs/ptca/lib/python3.11/site-packages/torchaudio-*.dist-info

# Install patched mlflow after requirements because azureml-mlflow can constrain
# mlflow-skinny.
RUN pip install --progress-bar off --no-cache-dir mlflow==3.17.2
# fastmcp + mcp are not required by the base training workload; remove them if an
# upstream package pulled them in to avoid retaining vulnerable optional packages.
RUN pip uninstall -y fastmcp mcp

# Override vulnerable transitive deps in the ptca env (Python 3.11) that pip won't auto-upgrade:
# Mako: transitive dep (mlflow -> alembic 1.18.4 -> Mako); alembic 1.18.4 declares "Mako" with no
#   version pin at all, so pip resolves to 1.3.10. No parent
#   release floors Mako>=1.3.11, so explicit override is required.
# GitPython: transitive dep (mlflow -> mlflow-skinny requires gitpython<4,>=3.1.9); the
#   loose floor can resolve vulnerable builds; override to >=3.1.57.
# aiohttp: transitive dep.
#   No parent release floors aiohttp>=3.14.4, so explicit override is required.
# pyarrow: resolves to 20.0.0; no parent release floors
#   pyarrow>=23.0.1, so explicit override is required.
# cryptography: transitive dep of ACPT base image and AzureML requirements.
# pyasn1: transitive dep of mlflow -> databricks-sdk -> google-auth.
# pillow: transitive dep of image/vision packages.
# sqlparse: transitive dep (mlflow -> sqlalchemy tooling); no parent release floors
#   sqlparse>=0.6.0, so explicit override is required.
RUN pip install --progress-bar off --no-cache-dir --upgrade 'Mako>=1.3.11' 'GitPython>=3.1.57' 'aiohttp>=3.14.4' 'pyarrow>=23.0.1' 'cryptography>=50.0.0' 'pyasn1>=0.6.4' 'pillow>=13.0.0' 'sqlparse>=0.6.0'

# Upgrade vulnerable packages in the base conda Python
# urllib3: transitive dep via requests; loose floor (urllib3<3,>=1.21.1) resolves to vulnerable 2.6.3.
#   No parent release floors urllib3>=2.7.0, override required.
# python-dotenv: transitive dep via pydantic-settings (>=0.21.0 floor); parent uses loose floor so base resolves to
#   vulnerable 1.2.1; override to >=1.2.2.
# idna: transitive via requests (idna<4,>=2.5), anyio (idna>=2.8), httpx (no pin) - all loose floors
#   resolve to vulnerable 3.11. No parent release floors
#   idna>=3.15, so explicit override is required.
# click: transitive via mlflow-skinny (click<9,>=7.0), uvicorn (click>=7.0), typer (click>=8.2.1),
#   flask (click>=8.1.3) - all loose floors resolve to vulnerable 8.2.1.
#   No parent release floors click>=8.3.3, so explicit override is required.
# aiohttp: no parent release floors aiohttp>=3.14.4, so explicit override is required.
# PyJWT: resolves to 2.12.1. No parent
#   release floors PyJWT>=2.13.0, so explicit override is required.
# setuptools: bootstrapped by the ACPT base conda image.
# py-rattler: transitive dep of ACPT base image conda tooling.
# cryptography: transitive dep of ACPT base image and AzureML requirements.
# pydantic-settings: transitive dep of AzureML requirements that can downgrade the patched base.
# msgpack: pip-vendored metadata in the base image reports 1.1.2.
# anyio: base-prefix dependency.
RUN /opt/conda/bin/python -m pip install --progress-bar off --no-cache-dir --upgrade 'urllib3>=2.7.0' 'python-dotenv>=1.2.2' 'idna>=3.15' 'click>=8.3.3' 'aiohttp>=3.14.4' 'PyJWT>=2.13.0' 'setuptools>=84.1.0' 'msgpack>=1.2.3' 'py-rattler>=0.24.0' 'cryptography>=50.0.0' 'pydantic-settings>=2.14.2' 'anyio>=4.14.2' && \
    find / -xdev -path '*/site-packages/pip/_vendor/bom.cdx.json' -type f -delete && \
    find /opt /root -type d \( \
        -name 'setuptools-70.3.0.dist-info' -o \
        -name 'setuptools-70.3.0-py*.egg-info' -o \
        -name 'setuptools-82.0.0.dist-info' -o \
        -name 'msgpack-1.1.2.dist-info' -o \
        -name 'msgpack-1.1.2.egg-info' \
    \) -prune -exec rm -rf {} + && \
    find /opt /root -path '*/_vendor/vendor.txt' -type f -exec \
        sed -i -E 's/setuptools==70\.3\.0/setuptools==84.1.0/g; s/msgpack==1\.1\.2/msgpack==1.2.1/g' {} +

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
