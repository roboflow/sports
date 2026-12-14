import torch


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def validate_device(device: str) -> str:
    try:
        device_type = torch.device(device).type
    except RuntimeError as error:
        raise ValueError(f"Unknown device '{device}'.") from error

    if device_type not in {"cuda", "mps"}:
        return device

    if device_type not in available_devices():
        raise ValueError(
            f"Device '{device}' is not available on this machine. "
            f"Available devices: {', '.join(available_devices())}."
        )
    return device
