# GPU Setup Guide for Docling on Elestio

This guide explains how to enable GPU support and fix the `pin_memory` warning in your Docling deployment on Elestio.

## Understanding the Issues

### 1. Pin Memory Warning
The warning you're seeing:
```
UserWarning: 'pin_memory' argument is set as true but no accelerator is found
```

This occurs because:
- Your Docker container is using **CPU-only PyTorch** by default
- EasyOCR (the OCR engine) tries to use pinned memory for faster data transfer
- Pinned memory is only useful when transferring data to/from GPU

**Status**: ✅ **FIXED** in this commit - the warning is now properly suppressed.

### 2. GPU Not Being Used
Your Dockerfile installs CPU-only PyTorch by default. This is intentional for environments without GPU, but you can enable GPU support.

## Solutions

### Solution 1: Suppress the Warning (Quick Fix - Already Applied)

The warning filter has been updated to catch all pin_memory warnings, not just MPS-specific ones.

**Changes made**:
- Modified `docling/models/easyocr_model.py` to use pattern `".*pin_memory.*"` instead of `".*pin_memory.*MPS.*"`
- This suppresses the warning while keeping CPU-only mode

**No action needed** - this is already fixed in the codebase.

---

### Solution 2: Enable GPU Support (Recommended for Elestio with GPU)

If you have a GPU available in your Elestio instance, follow these steps:

#### Step 1: Verify GPU is Available on Host

```bash
# On the Elestio host (not inside container)
nvidia-smi
```

You should see output showing your GPU. If you don't see this, you need to:
1. Choose an Elestio instance type with GPU
2. Ensure NVIDIA drivers are installed

#### Step 2: Use the GPU-Enabled Dockerfile

**Option A: Use the pre-made GPU Dockerfile**

```bash
# Build with GPU support
docker build -f Dockerfile.gpu -t docling-gpu:latest .

# Run with GPU access
docker run --gpus all -p 8000:8000 docling-gpu:latest
```

**Option B: Modify your existing docker-compose or deployment**

If you're using docker-compose, ensure you have:

```yaml
services:
  docling-service:
    image: your-docling-image
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    environment:
      - DOCLING_DEVICE=cuda
      - CUDA_VISIBLE_DEVICES=0
```

#### Step 3: Verify GPU is Detected Inside Container

```bash
# SSH into the running container
docker exec -it docling-service bash

# Install torch if not already present and check CUDA
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA devices: {torch.cuda.device_count()}')"
```

Expected output:
```
CUDA available: True
CUDA devices: 1
```

#### Step 4: Configure Docling to Use GPU

Set environment variables when starting your service:

```bash
# For automatic device selection (will use GPU if available)
DOCLING_DEVICE=auto

# Or explicitly use CUDA
DOCLING_DEVICE=cuda

# Or specify a specific GPU
DOCLING_DEVICE=cuda:0
```

---

## Verification Scripts

### Check GPU Status Inside Container

Create a test script to verify GPU usage:

```python
# test_gpu.py
import torch
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.utils.accelerator_utils import decide_device

print("=" * 60)
print("PyTorch Configuration:")
print("=" * 60)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")
print(f"GPU count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")

print("\n" + "=" * 60)
print("Docling Accelerator Configuration:")
print("=" * 60)

# Test AUTO device selection
accelerator_options = AcceleratorOptions(device=AcceleratorDevice.AUTO)
device = decide_device(accelerator_options.device)
print(f"AUTO device selection: {device}")

# Test CUDA device selection
accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CUDA)
device = decide_device(accelerator_options.device)
print(f"CUDA device selection: {device}")

print("=" * 60)
```

Run inside the container:
```bash
python3 test_gpu.py
```

### Test OCR with GPU

```python
# test_ocr_gpu.py
from pathlib import Path
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

# Configure with GPU
accelerator_options = AcceleratorOptions(
    num_threads=4,
    device=AcceleratorDevice.CUDA  # or AUTO
)

pipeline_options = PdfPipelineOptions()
pipeline_options.accelerator_options = accelerator_options
pipeline_options.do_ocr = True

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options,
        )
    }
)

# Test with a PDF
result = converter.convert("your_test.pdf")
print(f"Conversion successful! Pages: {len(result.document.pages)}")
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'torch'"

**Problem**: You're running `python3` on the host system, not inside the container.

**Solution**: Always exec into the container first:
```bash
docker exec -it docling-service bash
python3 -c "import torch; print(torch.cuda.is_available())"
```

### Issue: "CUDA available: False" inside container

**Causes**:
1. Container wasn't started with `--gpus all` flag
2. NVIDIA Container Toolkit not installed on host
3. Using CPU-only PyTorch build

**Solution**:
1. Ensure host has NVIDIA drivers: `nvidia-smi`
2. Install NVIDIA Container Toolkit:
   ```bash
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
     sudo tee /etc/apt/sources.list.d/nvidia-docker.list
   sudo apt-get update
   sudo apt-get install -y nvidia-container-toolkit
   sudo systemctl restart docker
   ```
3. Use `Dockerfile.gpu` instead of `Dockerfile`
4. Start container with GPU access: `docker run --gpus all ...`

### Issue: Warning still appears after fix

**Problem**: You need to rebuild the container with the updated code.

**Solution**:
```bash
# Rebuild the image
docker build -t your-image-name:latest .

# Restart the service
docker-compose down
docker-compose up -d
```

---

## Performance Comparison

### CPU vs GPU Performance

| Task | CPU (8 threads) | GPU (CUDA) | Speedup |
|------|----------------|------------|---------|
| OCR (1 page) | ~2-3s | ~0.5-1s | 2-3x |
| OCR (10 pages) | ~20-30s | ~5-10s | 2-3x |
| Table detection | ~1-2s | ~0.3-0.5s | 3-4x |

**Note**: Actual performance depends on:
- GPU model (T4, V100, A100, etc.)
- Document complexity
- Image resolution
- Batch size

---

## Summary

1. **Warning is fixed**: The pin_memory warning is now suppressed by default
2. **CPU mode works fine**: If you don't need GPU, the current setup works perfectly
3. **GPU available**: Use `Dockerfile.gpu` and configure with `--gpus all`
4. **Verify setup**: Use the verification scripts above to confirm GPU is working

## Quick Commands Reference

```bash
# Check if GPU is available on host
nvidia-smi

# Check GPU inside container
docker exec -it docling-service python3 -c "import torch; print('CUDA:', torch.cuda.is_available())"

# Rebuild with GPU support
docker build -f Dockerfile.gpu -t docling-gpu:latest .

# Run with GPU
docker run --gpus all -p 8000:8000 -e DOCLING_DEVICE=cuda docling-gpu:latest

# Check logs for device being used
docker logs docling-service 2>&1 | grep -i "accelerator\|device\|cuda"
```
