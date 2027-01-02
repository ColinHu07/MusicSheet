#!/bin/bash
# MusicSheet for Mac (Apple silicon) and Linux.
cd "$(dirname "$0")" || exit 1
export UV_CACHE_DIR="$PWD/program/cache" UV_PYTHON_INSTALL_DIR="$PWD/program/python"
failed() { echo; echo "MusicSheet stopped. The lines above say why. Starting it again goes on where it stopped."; exit 1; }
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) BUILD=uv-aarch64-apple-darwin ;;
  Linux-x86_64) BUILD=uv-x86_64-unknown-linux-gnu ;;
  *) echo "MusicSheet needs a Mac with an Apple chip, a Windows PC or 64-bit Linux."; exit 1 ;;
esac
if [ ! -f program/ready ]; then
  echo "Setting up MusicSheet. This happens once and needs the internet."
  mkdir -p program
  if [ ! -x program/uv ]; then
    curl -fL --retry 3 "https://github.com/astral-sh/uv/releases/download/0.11.32/$BUILD.tar.gz" | tar -xz -C program --strip-components 1 || failed
  fi
  TORCH=()
  if [ "$(uname -s)" = Linux ]; then
    TORCH=(--torch-backend cpu)
    nvidia-smi >/dev/null 2>&1 && TORCH=(--torch-backend cu128)
  fi
  program/uv venv --quiet --allow-existing --python 3.11 program/env || failed
  program/uv pip install --python program/env/bin/python "${TORCH[@]}" -r download/requirements.txt || failed
  rm -rf program/cache
  touch program/ready
fi
program/env/bin/python download/start.py || failed
