import pytest
import torch

from sports.common.device import available_devices, validate_device


@pytest.fixture
def no_accelerators(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


class TestValidateDevice:
    def test_cpu_is_always_accepted(self, no_accelerators):
        assert validate_device("cpu") == "cpu"

    @pytest.mark.parametrize("device", ["cuda", "cuda:0", "mps"])
    def test_missing_accelerator_is_rejected(self, no_accelerators, device):
        with pytest.raises(ValueError, match="not available on this machine"):
            validate_device(device)

    def test_error_lists_what_is_available(self, no_accelerators):
        with pytest.raises(ValueError, match="Available devices: cpu"):
            validate_device("mps")

    def test_cuda_is_accepted_when_present(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert validate_device("cuda:0") == "cuda:0"

    def test_mps_is_accepted_when_present(self, monkeypatch):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert validate_device("mps") == "mps"

    def test_unknown_device_name_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown device 'gpu'"):
            validate_device("gpu")


class TestAvailableDevices:
    def test_cpu_only(self, no_accelerators):
        assert available_devices() == ["cpu"]

    def test_lists_every_present_accelerator(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert available_devices() == ["cpu", "cuda", "mps"]
