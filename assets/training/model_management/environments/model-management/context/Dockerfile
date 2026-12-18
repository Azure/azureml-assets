FROM mcr.microsoft.com/aifx/acpt/stable-ubuntu2204-cu126-py310-torch280:{{latest-image-tag:biweekly\.\d{6}\.\d{1}.*}}

USER root
RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y --no-install-recommends git git-lfs libglib2.0-0 libgl1 libxml2 nscd wget && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /
ENV CONDA_PREFIX=/azureml-envs/model-management
ENV CONDA_DEFAULT_ENV=$CONDA_PREFIX

COPY conda.yaml .
RUN conda env create -p $CONDA_PREFIX -f conda.yaml -q && \
    rm conda.yaml && conda clean -a -y

ENV PATH=$CONDA_PREFIX/bin:$PATH
ENV LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu126 \
    'torch==2.8.0+cu126' 'torchvision==0.23.0+cu126'

COPY requirements.txt .
# AutoML's dependencies conflict with the evaluator and are not yet fully installed.
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --no-deps azureml-automl-dnn-vision==1.62.0.post1 && \
    rm requirements.txt
