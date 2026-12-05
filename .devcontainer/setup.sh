#!/usr/bin/env bash
# One-time setup for GitHub Codespaces (CPU only — Codespaces has no GPU for personal accounts).
set -euo pipefail

echo ">> Installing Tesseract OCR"
sudo apt-get update -qq
sudo apt-get install -y -qq tesseract-ocr build-essential cmake

echo ">> Installing CPU-only PyTorch (avoids several GB of unusable CUDA libraries)"
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

echo ">> Installing project requirements (llama-cpp-python compiles from source; takes a few minutes)"
pip install --no-cache-dir -r requirements.txt

echo ">> Done. Run:  python app.py   (the Mistral model, ~4.4 GB, downloads on first start)"
