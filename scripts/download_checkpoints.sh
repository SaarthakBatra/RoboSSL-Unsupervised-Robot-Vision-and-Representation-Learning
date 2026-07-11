#!/bin/bash

# Create checkpoints directory if it does not exist
mkdir -p checkpoints

# Define the model repository base URL
REPO_URL="https://huggingface.co/saarthak-batra/unsupervised-robotics/resolve/main"

# Download the model checkpoints
curl -L -o checkpoints/byol_resnet18_epoch_200.pt "${REPO_URL}/byol_resnet18_epoch_200.pt"
curl -L -o checkpoints/byol_vit_tiny_epoch_200.pt "${REPO_URL}/byol_vit_tiny_epoch_200.pt"
curl -L -o checkpoints/mocov2_resnet18_epoch_100.pt "${REPO_URL}/mocov2_resnet18_epoch_100.pt"
curl -L -o checkpoints/mocov2_vit_tiny_epoch_100.pt "${REPO_URL}/mocov2_vit_tiny_epoch_100.pt"
curl -L -o checkpoints/simclr_resnet18_epoch_100.pt "${REPO_URL}/simclr_resnet18_epoch_100.pt"
curl -L -o checkpoints/simclr_vit_tiny_epoch_100.pt "${REPO_URL}/simclr_vit_tiny_epoch_100.pt"

echo "Checkpoints download complete"
