from pathlib import Path

import pytest

from mufu_server.config import Settings

REQUIRED = {"MUFU_CHECKPOINT_DIR": "checkpoints", "MUFU_API_KEY": "s3cr3t"}


def test_from_env_reads_overrides():
    settings = Settings.from_env(
        {
            **REQUIRED,
            "MUFU_MODEL_NAME": "mufu_test",
            "MUFU_PORT": "9000",
            "MUFU_REQUEST_TIMEOUT_S": "2.5",
            "MUFU_HF_REPO": "org/mufu",
            "MUFU_MODEL_VERSION": "v1.0.0",
            "MUFU_API_KEYS_FILE": "keys",
        }
    )
    assert settings.checkpoint_dir == Path("checkpoints")
    assert settings.model_name == "mufu_test"
    assert settings.port == 9000
    assert settings.request_timeout_s == 2.5
    assert settings.hf_repo == "org/mufu"
    assert settings.api_keys_file == Path("keys")
    assert "s3cr3t" not in repr(settings)


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"MUFU_API_KEY": "s3cr3t"}, "MUFU_CHECKPOINT_DIR"),
        ({"MUFU_CHECKPOINT_DIR": "x", "MUFU_API_KEY": " "}, "MUFU_API_KEYS_FILE"),
        ({**REQUIRED, "MUFU_PORT": "0"}, "MUFU_PORT"),
        ({**REQUIRED, "MUFU_PORT": "70000"}, "MUFU_PORT"),
        ({**REQUIRED, "MUFU_REQUEST_TIMEOUT_S": "0"}, "MUFU_REQUEST_TIMEOUT_S"),
        ({**REQUIRED, "MUFU_REQUEST_TIMEOUT_S": "nan"}, "MUFU_REQUEST_TIMEOUT_S"),
        ({**REQUIRED, "MUFU_HF_REPO": "org/mufu"}, "MUFU_MODEL_VERSION"),
    ],
)
def test_invalid_settings_fail_fast(env, match):
    with pytest.raises(ValueError, match=match):
        Settings.from_env(env)


def test_runtime_defaults_to_auto():
    assert Settings.from_env(REQUIRED).runtime == "auto"


@pytest.mark.parametrize(
    ("mode", "device"),
    [("auto", "cpu"), ("pytorch", "cpu"), ("onnx", "cpu"), ("auto", "cuda")],
)
def test_runtime_overrides(mode, device):
    settings = Settings.from_env(
        {**REQUIRED, "MUFU_RUNTIME": mode, "MUFU_DEVICE": device}
    )
    assert (settings.runtime, settings.device) == (mode, device)


@pytest.mark.parametrize(
    ("mode", "device", "message"),
    [
        ("other", "cpu", "MUFU_RUNTIME must be auto, pytorch, or onnx"),
        ("onnx", "cuda", "MUFU_RUNTIME=onnx requires MUFU_DEVICE=cpu"),
    ],
)
def test_invalid_runtime_combinations(mode, device, message):
    with pytest.raises(ValueError, match=message):
        Settings.from_env({**REQUIRED, "MUFU_RUNTIME": mode, "MUFU_DEVICE": device})
