#!/usr/bin/env bash
# Download CIFAR-10 dataset
set -e

DATA_DIR="data"
URL="https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
TARBALL="$DATA_DIR/cifar-10-python.tar.gz"

mkdir -p "$DATA_DIR"

if [ -d "$DATA_DIR/cifar-10-batches-py" ]; then
    echo "CIFAR-10 already extracted at $DATA_DIR/cifar-10-batches-py"
    exit 0
fi

if [ ! -f "$TARBALL" ]; then
    echo "Downloading CIFAR-10 from $URL ..."
    curl -L -o "$TARBALL" "$URL"
fi

echo "Extracting..."
tar xzf "$TARBALL" -C "$DATA_DIR"
echo "Done. Dataset at $DATA_DIR/cifar-10-batches-py/"
