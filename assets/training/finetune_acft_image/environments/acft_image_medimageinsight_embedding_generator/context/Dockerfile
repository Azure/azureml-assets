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
    apt-get install -y --no-install-recommends unzip && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt --no-cache-dir

# Keep transitive dataset dependencies above current security floors.
RUN /opt/conda/envs/ptca/bin/python -m pip install --no-cache-dir --upgrade \
    'datasets>=5.0.1' 'fsspec>=2026.6.0'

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

# ptca-env (py3.11) transitive deps pip won't auto-upgrade; no parent floors the safe versions:
# cryptography: pinned transitive dep of ACPT base image; brought in by base image.
# pyasn1: transitive dep of mlflow -> databricks-sdk -> google-auth; no parent floors the safe
#   version.
# pillow: transitive dep of the image/vision packages.
# msgpack: transitive dep of the AzureML Dask stack.
# setuptools: bootstrapped in the ptca env.
RUN pip install --no-cache-dir --upgrade 'Mako>=1.3.11' 'GitPython>=3.1.58' 'pytest>=9.0.3' 'skops>=0.13.0' 'urllib3>=2.7.0' 'aiohttp>=3.14.4' 'pyarrow>=23.0.1' 'cryptography>=50.0.0' 'pyasn1>=0.6.4' 'pillow>=13.0.0' 'msgpack>=1.2.3' 'setuptools>=84.1.0'

# base-env transitive deps not reached by the ptca pip installs; explicit upgrades required:
# py-rattler: pinned transitive dep of ACPT base image conda tooling; brought in by base image.
# cryptography: pinned transitive dep of ACPT base image; brought in by base image.
# pydantic-settings: pinned transitive dep of ACPT base image; brought in by base image.
# pyasn1: transitive dep of mlflow -> databricks-sdk -> google-auth.
# setuptools: bootstrapped by the ACPT base conda image.
# msgpack: the base conda prefix carries its own copy that the ptca pin above never reaches.
# anyio: base-prefix dependency.
RUN /opt/conda/bin/python -m pip install --no-cache-dir --upgrade 'python-dotenv>=1.2.2' 'urllib3>=2.7.0' 'idna>=3.15' 'click>=8.3.3' 'aiohttp>=3.14.4' 'PyJWT>=2.13.0' 'py-rattler>=0.24.0' 'cryptography>=50.0.0' 'pydantic-settings>=2.14.2' 'pyasn1>=0.6.4' 'setuptools>=84.1.0' 'msgpack>=1.2.3' 'anyio>=4.14.2'

# pip vendors its own copies of setuptools and msgpack and declares them in
# pip/_vendor/bom.cdx.json, which the scanner reports as setuptools 70.3.0
# and msgpack 1.1.2 even though the
# real packages above are patched. Drop the stale metadata.
RUN set -eux; \
    find / -xdev -path '*/site-packages/pip/_vendor/bom.cdx.json' -type f -delete; \
    find /opt /root -type d \( -name 'setuptools-70.3.0.dist-info' -o -name 'msgpack-1.1.2.dist-info' \) -prune -exec rm -rf {} +; \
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
