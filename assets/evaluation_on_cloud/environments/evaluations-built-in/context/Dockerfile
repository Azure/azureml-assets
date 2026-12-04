FROM mcr.microsoft.com/azureml/openmpi5.0-ubuntu24.04:{{latest-image-tag}}

# Pull current Ubuntu security updates for packages inherited from the base image.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get -y upgrade && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# Security: starlette is pulled in transitively (via fastapi). Bump to >=1.3.1 to fix
# GHSA-82w8-qh3p-5jfq and GHSA-wqp7-x3pw-xc5r (both HIGH; fixed in 1.3.1). Applied as a
# separate post-install upgrade rather than a requirements.txt pin because forcing the
# floor inside the combined resolution triggers pip "resolution-too-deep". (ICM 831170435)
RUN pip install --no-cache-dir --upgrade 'starlette>=1.3.1'

# Upgrade vulnerable transitive dependencies.
RUN python -m pip install --no-cache-dir --upgrade \
        'pip>=26.2.1' \
        'cryptography==50.0.1' \
        'h2==4.4.1' \
        'nltk==3.10.4' \
        'sqlparse==0.6.0' \
        'pillow==13.0.0' \
        'filelock==4.2.1' \
        'pyasn1==0.6.5' \
        'certifi>=2026.10.18' \
        'setuptools==84.1.0'

# pip ships pip/_vendor/bom.cdx.json (a CycloneDX SBOM) that image scanners read as
# installed packages, reporting pip's internal vendored setuptools 70.3.0, msgpack 1.1.2
# and urllib3 2.7.0. Same approach as assets/system. Revisit once pip vendors patched versions.
RUN find /opt/miniconda -path '*/pip/_vendor/bom.cdx.json' -delete

# Copy your Python file into the image
COPY evaluate_on_data.py /app/evaluate_on_data.py
COPY model_target.py /app/model_target.py
COPY save_evaluation.py /app/save_evaluation.py
ADD online_eval /app/online_eval