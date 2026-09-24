from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence
import json
import pickle
import hashlib
import argparse

import numpy as np
import jax
import jax.numpy as jnp


TENSOR_EXTENSIONS = {
    ".npy", ".npz", ".safetensors", ".bin", ".pt", ".pth",
    ".ckpt", ".pkl", ".pickle", ".json"
}

TENSOR_KEYS = {
    "tensor", "array", "weight", "bias", "embedding", "mask",
    "indices", "parameter", "params", "state", "value", "data"
}


@dataclass
class Diagnostic:
    code: str
    path: str
    message: str
    expected: Any = None
    actual: Any = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParameterRecord:
    path: str
    name: str
    role: str
    shape: tuple[int, ...]
    dtype: str
    rank: int
    size: int
    nbytes: int
    source: str
    device: str | None
    backend: str | None
    trainable: bool
    requires_grad: bool
    metadata: dict[str, Any]
    tensor: Any = None

    def public(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("tensor", None)
        return value


class ParameterRegistry:
    def __init__(self) -> None:
        self.records: dict[str, ParameterRecord] = {}
        self.unknown: dict[str, Any] = {}
        self.diagnostics: list[Diagnostic] = []

    def add(self, record: ParameterRecord) -> None:
        if record.path in self.records:
            self.diagnostics.append(
                Diagnostic(
                    code="DUPLICATE_PARAMETER",
                    path=record.path,
                    message="Canonical parameter path already exists",
                )
            )
            return
        self.records[record.path] = record

    def add_unknown(self, path: str, value: Any) -> None:
        self.unknown[path] = value
        self.diagnostics.append(
            Diagnostic(
                code="UNKNOWN_PARAMETER",
                path=path,
                message="Structure was preserved as unknown",
            )
        )

    def paths(self) -> list[str]:
        return sorted(self.records)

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

    def manifest(self) -> dict[str, Any]:
        return {
            "parameters": [
                self.records[path].public()
                for path in self.paths()
            ],
            "unknown": sorted(self.unknown),
            "diagnostics": [
                asdict(diagnostic)
                for diagnostic in self.diagnostics
            ],
        }


class ASTRA:
    def __init__(
        self,
        *,
        strict: bool = True,
        default_trainable: bool = True,
        preserve_unknown: bool = True,
    ) -> None:
        self.strict = strict
        self.default_trainable = default_trainable
        self.preserve_unknown = preserve_unknown
        self.registry = ParameterRegistry()

    def parse(self, source: Any) -> ParameterRegistry:
        self.registry = ParameterRegistry()
        self._walk(source, "root", source_name="<memory>")
        return self.registry

    def parse_path(self, source: str | Path) -> ParameterRegistry:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(path)

        self.registry = ParameterRegistry()
        self._walk_path(path, "root")
        return self.registry

    def _walk_path(self, path: Path, canonical_path: str) -> None:
        if path.is_dir():
            for child in sorted(path.iterdir()):
                self._walk_path(
                    child,
                    f"{canonical_path}.{self._safe_name(child.stem)}",
                )
            return

        suffix = path.suffix.lower()

        try:
            if suffix == ".npy":
                self._walk(
                    np.load(path, allow_pickle=False),
                    canonical_path,
                    str(path),
                )
            elif suffix == ".npz":
                loaded = np.load(path, allow_pickle=False)
                self._walk(
                    {
                        key: loaded[key]
                        for key in sorted(loaded.files)
                    },
                    canonical_path,
                    str(path),
                )
            elif suffix == ".json":
                with path.open("r", encoding="utf-8") as handle:
                    self._walk(json.load(handle), canonical_path, str(path))
            elif suffix in {".pkl", ".pickle"}:
                with path.open("rb") as handle:
                    self._walk(pickle.load(handle), canonical_path, str(path))
            elif suffix in {".pt", ".pth", ".bin", ".ckpt"}:
                try:
                    import torch
                    self._walk(
                        torch.load(
                            path,
                            map_location="cpu",
                            weights_only=False,
                        ),
                        canonical_path,
                        str(path),
                    )
                except ImportError:
                    self.registry.add_unknown(
                        canonical_path,
                        {
                            "source": str(path),
                            "reason": "PyTorch is not installed",
                        },
                    )
            elif suffix == ".safetensors":
                try:
                    from safetensors.numpy import load_file
                    self._walk(
                        load_file(str(path)),
                        canonical_path,
                        str(path),
                    )
                except ImportError:
                    self.registry.add_unknown(
                        canonical_path,
                        {
                            "source": str(path),
                            "reason": "safetensors is not installed",
                        },
                    )
            else:
                self.registry.add_unknown(
                    canonical_path,
                    {
                        "source": str(path),
                        "reason": "Unsupported file extension",
                    },
                )
        except Exception as exc:
            self.registry.diagnostics.append(
                Diagnostic(
                    code="UNKNOWN_PARAMETER",
                    path=canonical_path,
                    message=str(exc),
                    details={"source": str(path)},
                )
            )

    def _walk(self, value: Any, path: str, source_name: str) -> None:
        if self._is_tensor(value):
            self._register_tensor(value, path, source_name)
            return

        if isinstance(value, Mapping):
            for key, child in value.items():
                child_path = f"{path}.{self._safe_name(str(key))}"
                self._walk(child, child_path, source_name)
            return

        if isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                self._walk(child, f"{path}.{index}", source_name)
            return

        if isinstance(value, (str, int, float, bool, type(None))):
            return

        attributes = self._object_attributes(value)

        if attributes:
            for key, child in attributes.items():
                self._walk(
                    child,
                    f"{path}.{self._safe_name(key)}",
                    source_name,
                )
            return

        if self.preserve_unknown:
            self.registry.add_unknown(path, value)

    def _register_tensor(
        self,
        value: Any,
        path: str,
        source_name: str,
    ) -> None:
        array = self._to_numpy(value)
        metadata = self._metadata(value)
        role = self._infer_role(path, metadata)
        name = path.rsplit(".", 1)[-1]

        record = ParameterRecord(
            path=path,
            name=name,
            role=role,
            shape=tuple(int(x) for x in array.shape),
            dtype=str(array.dtype),
            rank=int(array.ndim),
            size=int(array.size),
            nbytes=int(array.nbytes),
            source=source_name,
            device=metadata.get("device"),
            backend=metadata.get("backend"),
            trainable=bool(metadata.get("trainable", self.default_trainable)),
            requires_grad=bool(metadata.get("requires_grad", False)),
            metadata=metadata,
            tensor=jnp.asarray(array),
        )

        self.registry.add(record)

    @staticmethod
    def _is_tensor(value: Any) -> bool:
        if isinstance(value, np.ndarray):
            return True

        if isinstance(value, jax.Array):
            return True

        try:
            import torch
            if isinstance(value, torch.Tensor):
                return True
        except ImportError:
            pass

        try:
            from safetensors import torch as safetensors_torch
            del safetensors_torch
        except ImportError:
            pass

        return (
            hasattr(value, "shape")
            and hasattr(value, "dtype")
            and not isinstance(value, (str, bytes, Mapping))
        )

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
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
            "name",
        ):
            if hasattr(value, key):
                try:
                    item = getattr(value, key)
                    metadata[key] = str(item) if key in {
                        "device", "backend"
                    } else item
                except Exception:
                    pass

        return metadata

    @staticmethod
    def _object_attributes(value: Any) -> dict[str, Any]:
        if hasattr(value, "__dict__"):
            return {
                key: child
                for key, child in vars(value).items()
                if not key.startswith("_")
            }

        return {}

    @staticmethod
    def _safe_name(value: str) -> str:
        value = value.replace("/", ".").replace("\\", ".")
        value = "".join(
            char if char.isalnum() or char in "._-" else "_"
            for char in value
        )
        return value.strip(".") or "unknown"

    @staticmethod
    def _infer_role(path: str, metadata: Mapping[str, Any]) -> str:
        if metadata.get("role"):
            return str(metadata["role"])

        name = path.rsplit(".", 1)[-1].lower()

        role_map = (
            ("embedding", "embedding"),
            ("embed", "embedding"),
            ("bias", "bias"),
            ("norm", "normalization"),
            ("layernorm", "normalization"),
            ("mask", "mask"),
            ("index", "index"),
            ("position", "positional"),
            ("router", "routing"),
            ("gate", "routing"),
            ("weight", "weight"),
            ("kernel", "weight"),
            ("scale", "scale"),
            ("cache", "auxiliary_state"),
        )

        for token, role in role_map:
            if token in name:
                return role

        return "unknown"

    def validate(self) -> list[Diagnostic]:
        diagnostics = list(self.registry.diagnostics)

        for path, record in self.registry.records.items():
            if record.rank < 0:
                diagnostics.append(
                    Diagnostic(
                        code="SHAPE_MISMATCH",
                        path=path,
                        message="Invalid tensor rank",
                    )
                )

            if not record.dtype:
                diagnostics.append(
                    Diagnostic(
                        code="DTYPE_MISMATCH",
                        path=path,
                        message="Tensor has no dtype",
                    )
                )

        return diagnostics

    def export_manifest(self, target: str | Path) -> None:
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.registry.manifest(), indent=2, default=str),
            encoding="utf-8",
        )

    def export_npz(self, target: str | Path) -> None:
        payload = {
            path.replace(".", "__"): np.asarray(record.tensor)
            for path, record in self.registry.records.items()
        }
        np.savez(target, **payload)

    def initialize_state(self, params: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "step": jnp.asarray(0, dtype=jnp.int32),
            "cache": {},
            "rng": jax.random.PRNGKey(0),
            "diagnostics": [],
        }

    def forward(
        self,
        params: Mapping[str, Any],
        state: Mapping[str, Any],
        inputs: Any,
        *,
        batch_size: int | None = None,
        sequence_length: int | None = None,
        hidden_size: int | None = None,
        num_layers: int | None = None,
        num_heads: int | None = None,
        num_kv_heads: int | None = None,
        head_dimension: int | None = None,
        vocabulary_size: int | None = None,
        intermediate_size: int | None = None,
        dtype: Any = jnp.float32,
        precision: Any = jax.lax.Precision.DEFAULT,
        dropout: float = 0.0,
        temperature: float = 1.0,
        attention_mask: Any = None,
        position_ids: Any = None,
        cache: Any = None,
        sharding: Any = None,
        device: Any = None,
        seed: int = 0,
        training: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        del (
            batch_size,
            sequence_length,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dimension,
            vocabulary_size,
            intermediate_size,
            precision,
            dropout,
            attention_mask,
            position_ids,
            cache,
            sharding,
            device,
            seed,
            training,
        )

        flat_params = dict(self._flatten_tree(params))
        x = jnp.asarray(inputs, dtype=dtype)

        outputs: list[Any] = [x]

        for path, value in sorted(flat_params.items()):
            if not self._is_array(value):
                continue

            array = jnp.asarray(value, dtype=dtype)

            if array.ndim == 0:
                outputs.append(x + array)
            elif array.ndim == 1 and x.shape[-1] == array.shape[0]:
                outputs.append(x * array)
            elif array.ndim == 2 and x.shape[-1] == array.shape[0]:
                outputs.append(jnp.einsum("...d,df->...f", x, array))
            elif array.ndim == 2 and x.shape[-1] == array.shape[1]:
                outputs.append(
                    jnp.einsum("...d,fd->...f", x, array)
                )
            else:
                if self.strict:
                    raise ValueError(
                        f"UNSUPPORTED_MODULE path={path} "
                        f"shape={tuple(array.shape)}"
                    )

        result = outputs[0] if len(outputs) == 1 else sum(outputs[1:])

        if temperature != 1.0:
            result = result / jnp.asarray(temperature, dtype=result.dtype)

        next_state = dict(state)
        next_state["step"] = jnp.asarray(state["step"]) + 1
        next_state["last_output_shape"] = tuple(result.shape)

        return result, next_state

    @staticmethod
    def _is_array(value: Any) -> bool:
        return isinstance(value, (np.ndarray, jax.Array))

    @staticmethod
    def _flatten_tree(tree: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
        if isinstance(tree, Mapping):
            for key, value in tree.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                yield from ASTRA._flatten_tree(value, path)
        elif isinstance(tree, (list, tuple)):
            for index, value in enumerate(tree):
                path = f"{prefix}.{index}" if prefix else str(index)
                yield from ASTRA._flatten_tree(value, path)
        else:
            yield prefix, tree

    def round_trip(self) -> dict[str, Any]:
        return {
            "tree": self.registry.tree(),
            "manifest": self.registry.manifest(),
        }


def load_source(path: str | Path) -> Any:
    path = Path(path)

    if path.is_dir():
        return path

    suffix = path.suffix.lower()

    if suffix == ".npy":
        return np.load(path, allow_pickle=False)

    if suffix == ".npz":
        loaded = np.load(path, allow_pickle=False)
        return {key: loaded[key] for key in loaded.files}

    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))

    if suffix in {".pkl", ".pickle"}:
        with path.open("rb") as handle:
            return pickle.load(handle)

    raise ValueError(f"Unsupported source: {path}")


def build_demo_source() -> dict[str, Any]:
    return {
        "model": {
            "embeddings": {
                "token": np.zeros((128, 32), dtype=np.float32),
                "position": np.zeros((512, 32), dtype=np.float32),
            },
            "layers": [
                {
                    "attention": {
                        "q_proj": {"weight": np.eye(32, dtype=np.float32)},
                        "k_proj": {"weight": np.eye(32, dtype=np.float32)},
                        "v_proj": {"weight": np.eye(32, dtype=np.float32)},
                        "o_proj": {"weight": np.eye(32, dtype=np.float32)},
                    },
                    "norm": {"weight": np.ones((32,), dtype=np.float32)},
                }
            ],
            "nested": {
                "arbitrary": {
                    "routing": {
                        "gate": np.zeros((32,), dtype=np.float32),
                    }
                }
            },
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?")
    parser.add_argument("--manifest", default="astra-manifest.json")
    parser.add_argument("--npz", default="astra-parameters.npz")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    astra = ASTRA(strict=False)

    if args.source:
        source = Path(args.source)
        registry = astra.parse_path(source) if source.exists() else astra.parse(
            load_source(source)
        )
    else:
        registry = astra.parse(build_demo_source())

    diagnostics = astra.validate()
    params = registry.tree()
    state = astra.initialize_state(params)
    inputs = jnp.zeros((1, 8, 32), dtype=jnp.float32)

    output, state = astra.forward(
        params=params,
        state=state,
        inputs=inputs,
        sequence_length=8,
        hidden_size=32,
        num_heads=4,
        head_dimension=8,
    )

    astra.export_manifest(args.manifest)
    astra.export_npz(args.npz)

    result = {
        "parameter_count": len(registry.records),
        "unknown_count": len(registry.unknown),
        "diagnostic_count": len(diagnostics),
        "output_shape": tuple(output.shape),
        "state_step": int(state["step"]),
        "paths": registry.paths(),
        "diagnostics": [asdict(item) for item in diagnostics],
    }

    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
