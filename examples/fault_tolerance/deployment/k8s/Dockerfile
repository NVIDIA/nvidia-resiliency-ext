# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# CPU-only test image for the kind cluster in kind/. It has no GPU libraries.
# For real GPU jobs, install NVRx into your own training image instead.
#
# Build from the repository root:
#   docker build -f examples/fault_tolerance/deployment/k8s/Dockerfile -t nvrx-k8s-test:dev .
FROM python:3.12-slim

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir psutil numpy typing-extensions packaging nvidia-ml-py \
        defusedxml httpx fastapi uvicorn pydantic pydantic-settings slowapi slack-sdk \
        grpcio grpcio-tools protobuf

COPY src /opt/nvrx/src
# The generated protobuf modules are not stored in git; build them here.
RUN cd /opt/nvrx/src \
 && for f in $(find nvidia_resiliency_ext/shared_utils/proto -name '*.proto'); do \
        python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. "$f"; \
    done
COPY examples/fault_tolerance/deployment/k8s/train_stub.py /opt/nvrx/train_stub.py

ENV PYTHONPATH=/opt/nvrx/src PYTHONUNBUFFERED=1
