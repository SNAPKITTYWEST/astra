from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
import json
import pickle

import numpy as np
import jax
import jax.numpy as jnp


@dataclass
class TensorRecord:
    path: str
    name: str
    shape: tuple[int, ...]
    dtype: str
    rank: int
    size: int
    nbytes: int
    source: str
    role: str
    metadata: dict[str, Any]
    tensor: Any


class RecursiveTensorExtractor:
    def __init__(self) -> None:
        self.records: dict[str, TensorRecord] = {}
        self.unknown: dict[str, Any] = {}

    def recurse(
        self,
        source: Any,
        *,
        path: str = "root",
        source_location: str = "<memory>",
    ) -> dict[str, TensorRecord]:
        self._walk(source, path, source_location)
        return self.records

    def recurse_path(
        self,
        source_path: str | Path,
        *,
        path: str = "root",
    ) -> dict[str, TensorRecord]:
        source_path = Path(source_path)

        if source_path.is_dir():
            for child in sorted(source_path.iterdir()):
                child_path = f"{path}.{self._safe(child.stem)}"
                self.recurse_path(child, path=child_path)
            return self.records

        suffix = source_path.suffix.lower()

        if suffix == ".npy":
            self._walk(
                np.load(source_path, allow_pickle=False),
                path,
                str(source_path),
            )
        elif suffix == ".npz":
            archive = np.load(source_path, allow_pickle=False)
            self._walk(
                {key: archive[key] for key in archive.files},
                path,
                str(source_path),
            )
        elif suffix == ".json":
            self._walk(
                json.loads(source_path.read_text(encoding="utf-8")),
                path,
                str(source_path),
            )
        elif suffix in {".pkl", ".pickle"}:
            with source_path.open("rb") as handle:
                self._walk(pickle.load(handle), path, str(source_path))
        elif suffix == ".safetensors":
            try:
                from safetensors.numpy import load_file
            except ImportError as exc:
                raise RuntimeError(
                    "Install safetensors to read .safetensors files"
                ) from exc

            self._walk(load_file(str(source_path)), path, str(source_path))
        elif suffix in {".pt", ".pth", ".bin", ".ckpt"}:
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    "Install torch to read PyTorch files"
                ) from exc

            value = torch.load(
                source_path,
                map_location="cpu",
                weights_only=False,
            )
            self._walk(value, path, str(source_path))
        else:
            self.unknown[path] = {
                "source": str(source_path),
                "reason": "unsupported file",
            }

        return self.records

    def tree(self) -> dict[str, Any]:
        root: dict[str, Any] = {}

        for path, record in sorted(self.records.items()):
            node = root
            parts = path.split(".")

            for part in parts[:-1]:
                node = node.setdefault(part, {})

            node[parts[-1]] = record.tensor

        if self.unknown:
            root["unknown"] = self.unknown

        return root

    def pytree(self) -> dict[str, Any]:
        return jax.tree_util.tree_map(
            lambda value: jnp.asarray(value)
            if self._is_tensor(value)
            else value,
            self.tree(),
        )

    def manifest(self) -> dict[str, Any]:
        return {
            "tensors": [
                {
                    key: value
                    for key, value in asdict(record).items()
                    if key != "tensor"
                }
                for record in self.records.values()
            ],
            "unknown": sorted(self.unknown),
        }

    def dump_manifest(self, target: str | Path) -> None:
        Path(target).write_text(
            json.dumps(self.manifest(), indent=2, default=str),
            encoding="utf-8",
        )

    def dump_npz(self, target: str | Path) -> None:
        arrays = {
            path.replace(".", "__"): np.asarray(record.tensor)
            for path, record in self.records.items()
        }
        np.savez(target, **arrays)

    def _walk(
        self,
        value: Any,
        path: str,
        source_location: str,
    ) -> None:
        if self._is_tensor(value):
            self._record(value, path, source_location)
            return

        if isinstance(value, Mapping):
            for key, child in value.items():
                child_path = f"{path}.{self._safe(str(key))}"
                self._walk(child, child_path, source_location)
            return

        if isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                self._walk(
                    child,
                    f"{path}.{index}",
                    source_location,
                )
            return

        if hasattr(value, "__dict__"):
            for key, child in vars(value).items():
                if not key.startswith("_"):
                    self._walk(
                        child,
                        f"{path}.{self._safe(key)}",
                        source_location,
                    )
            return

        if not isinstance(value, (str, int, float, bool, type(None))):
            self.unknown[path] = value

    def _record(
        self,
        value: Any,
        path: str,
        source_location: str,
    ) -> None:
        array = self._numpy(value)
        metadata = self._metadata(value)

        if path in self.records:
            raise ValueError(f"DUPLICATE_PARAMETER: {path}")

        self.records[path] = TensorRecord(
            path=path,
            name=path.rsplit(".", 1)[-1],
            shape=tuple(int(size) for size in array.shape),
            dtype=str(array.dtype),
            rank=int(array.ndim),
            size=int(array.size),
            nbytes=int(array.nbytes),
            source=source_location,
            role=self._role(path, metadata),
            metadata=metadata,
            tensor=jnp.asarray(array),
        )

    @staticmethod
    def _is_tensor(value: Any) -> bool:
        if isinstance(value, np.ndarray):
            return True

        if isinstance(value, jax.Array):
            return True

        try:
            import torch
            return isinstance(value, torch.Tensor)
        except ImportError:
            return (
                hasattr(value, "shape")
                and hasattr(value, "dtype")
                and not isinstance(value, (str, bytes, Mapping))
            )

    @staticmethod
    def _numpy(value: Any) -> np.ndarray:
        if isinstance(value, np.ndarray):
            return value

        if isinstance(value, jax.Array):
            return np.asarray(value)

        try:
            import torch
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().numpy()
        except ImportError:
            pass

        return np.asarray(value)

    @staticmethod
    def _metadata(value: Any) -> dict[str, Any]:
        metadata: dict[str, Any] = {}

        for key in (
            "device",
            "backend",
            "trainable",
            "requires_grad",
            "role",
        ):
            if hasattr(value, key):
                try:
                    metadata[key] = str(getattr(value, key))
                except Exception:
                    pass

        return metadata

    @staticmethod
    def _role(path: str, metadata: dict[str, Any]) -> str:
        if "role" in metadata:
            return metadata["role"]

        name = path.lower()

        for token, role in (
            ("embedding", "embedding"),
            ("embed", "embedding"),
            ("weight", "weight"),
            ("kernel", "weight"),
            ("bias", "bias"),
            ("norm", "normalization"),
            ("scale", "scale"),
            ("mask", "mask"),
            ("index", "index"),
            ("position", "positional"),
            ("router", "routing"),
            ("gate", "routing"),
            ("cache", "auxiliary_state"),
        ):
            if token in name:
                return role

        return "unknown"

    @staticmethod
    def _safe(value: str) -> str:
        return "".join(
            char if char.isalnum() or char in "_-" else "_"
            for char in value
        )


def recurse_all_tensors(
    source: Any,
    *,
    source_location: str = "<memory>",
) -> RecursiveTensorExtractor:
    extractor = RecursiveTensorExtractor()
    extractor.recurse(
        source,
        source_location=source_location,
    )
    return extractor


def recurse_all_tensors_from_path(
    source_path: str | Path,
) -> RecursiveTensorExtractor:
    extractor = RecursiveTensorExtractor()
    extractor.recurse_path(source_path)
    return extractor


if __name__ == "__main__":
    import sys

    extractor = (
        recurse_all_tensors_from_path(sys.argv[1])
        if len(sys.argv) > 1
        else recurse_all_tensors(
            {
                "layers": [
                    {
                        "attention": {
                            "q": np.zeros((8, 8), dtype=np.float32),
                            "k": np.zeros((8, 8), dtype=np.float32),
                            "v": np.zeros((8, 8), dtype=np.float32),
                        },
                        "norm": {
                            "weight": np.ones((8,), dtype=np.float32),
                        },
                    }
                ]
            }
        )
    )

    print(json.dumps(extractor.manifest(), indent=2, default=str))
