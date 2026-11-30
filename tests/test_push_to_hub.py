"""push_to_hub no sube artefactos de entrenamiento (sin red: HfApi falso)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from adapterforge.serve import push_to_hub


class _FakeApi:
    calls: list[dict] = []

    def __init__(self, token: str) -> None:
        self.token = token

    def create_repo(self, **kwargs) -> None:
        pass

    def upload_folder(self, **kwargs) -> None:
        _FakeApi.calls.append(kwargs)


def test_training_args_pickle_is_never_uploaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = _FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    _FakeApi.calls.clear()

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"")
    (adapter / "training_args.bin").write_bytes(b"pickle")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"experiment": "t", "steps": 1}), encoding="utf-8")

    push_to_hub.push(
        adapter,
        "user/repo",
        metrics_path=metrics,
        template_path=repo_root / "serve" / "templates" / "model_card.md",
        token="x",
    )

    (call,) = _FakeApi.calls
    assert "training_args.bin" in call["ignore_patterns"]
    assert "checkpoint-*" in call["ignore_patterns"]
    # Lo que una publicación anterior ya subió se borra del Hub en el mismo commit.
    assert "training_args.bin" in call["delete_patterns"]
    assert "checkpoint-*" in call["delete_patterns"]


class _RecordingApi:
    """HfApi falso que apunta el orden de las llamadas."""

    calls: list[tuple[str, dict]] = []

    def __init__(self, token: str) -> None:
        self.token = token

    def create_repo(self, **kwargs) -> None:
        _RecordingApi.calls.append(("create_repo", kwargs))

    def update_repo_settings(self, **kwargs) -> None:
        _RecordingApi.calls.append(("update_repo_settings", kwargs))

    def upload_folder(self, **kwargs) -> None:
        _RecordingApi.calls.append(("upload_folder", kwargs))


def _push_with_recording_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path, *, private: bool
) -> list[str]:
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = _RecordingApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    _RecordingApi.calls = []
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"experiment": "t", "steps": 1}), encoding="utf-8")
    push_to_hub.push(
        adapter,
        "user/repo",
        metrics_path=metrics,
        template_path=repo_root / "serve" / "templates" / "model_card.md",
        token="x",
        private=private,
    )
    return [name for name, _ in _RecordingApi.calls]


def test_private_makes_an_existing_public_repo_private_before_uploading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    # create_repo(exist_ok=True) no cambia la visibilidad de un repo que ya existe.
    names = _push_with_recording_api(tmp_path, monkeypatch, repo_root, private=True)

    assert names.index("update_repo_settings") < names.index("upload_folder")
    assert dict(_RecordingApi.calls)["update_repo_settings"] == {
        "repo_id": "user/repo",
        "repo_type": "model",
        "private": True,
    }


def test_without_private_an_existing_repo_keeps_its_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    # Sin --private no se sabe si se quiere público: un repo privado no se abre.
    names = _push_with_recording_api(tmp_path, monkeypatch, repo_root, private=False)

    assert "update_repo_settings" not in names


def test_nothing_is_uploaded_if_the_repo_cannot_be_made_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    # Token sin permiso sobre los ajustes: el adapter no acaba en el repo público.
    def _refuse(self: _RecordingApi, **kwargs: object) -> None:
        raise PermissionError("403 Forbidden")

    monkeypatch.setattr(_RecordingApi, "update_repo_settings", _refuse)

    with pytest.raises(PermissionError):
        _push_with_recording_api(tmp_path, monkeypatch, repo_root, private=True)

    assert "upload_folder" not in [name for name, _ in _RecordingApi.calls]
