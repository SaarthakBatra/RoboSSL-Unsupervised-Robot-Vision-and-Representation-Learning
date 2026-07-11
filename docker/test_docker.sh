#!/usr/bin/env bash
# Script to test the docker environment build and execution

set -e

# Visual formatting helper
info() { echo -e "\033[1;34m[INFO]\033[0m $1"; }
error() { echo -e "\033[1;31m[ERROR]\033[0m $1"; }

# Check for Docker daemon
if ! docker info >/dev/null 2>&1; then
    error "Docker is not running. Please start docker and try again."
    exit 1
fi

# Determine CUDA / GPU availability
if command -v nvidia-smi &>/dev/null && nvidia-smi >/dev/null 2>&1; then
    info "NVIDIA GPU detected. Building GPU Docker image..."
    docker build -t eric-robotics-ssl:latest -f docker/Dockerfile.gpu .
    info "Running tests inside GPU container..."
    docker run --gpus all --rm eric-robotics-ssl:latest
else
    info "No GPU detected. Building CPU-only Docker image..."
    docker build -t eric-robotics-ssl:latest -f docker/Dockerfile.cpu .
    info "Running tests inside CPU container..."
    docker run --rm eric-robotics-ssl:latest
fi

info "Docker build and verification tests passed successfully!"
