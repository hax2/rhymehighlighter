from __future__ import annotations


def get_gpu_diagnostics() -> dict[str, object]:
    try:
        import torch
    except Exception as exc:
        return {
            "torch_available": False,
            "cuda_available": False,
            "device_count": 0,
            "device_name": None,
            "summary": f"PyTorch unavailable: {exc}",
        }

    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:
        return {
            "torch_available": True,
            "cuda_available": False,
            "device_count": 0,
            "device_name": None,
            "summary": f"CUDA check failed: {exc}",
        }

    if not cuda_available:
        return {
            "torch_available": True,
            "cuda_available": False,
            "device_count": 0,
            "device_name": None,
            "summary": "CUDA not available to PyTorch. Whisper will run on CPU.",
        }

    try:
        device_count = int(torch.cuda.device_count())
        device_name = torch.cuda.get_device_name(0) if device_count > 0 else None
    except Exception as exc:
        return {
            "torch_available": True,
            "cuda_available": False,
            "device_count": 0,
            "device_name": None,
            "summary": f"CUDA detected but device query failed: {exc}",
        }

    summary = f"CUDA available. Whisper will use GPU: {device_name or 'unknown device'}."
    return {
        "torch_available": True,
        "cuda_available": True,
        "device_count": device_count,
        "device_name": device_name,
        "summary": summary,
    }
