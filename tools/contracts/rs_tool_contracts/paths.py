"""Logical roots are independent of cwd and never persist host-specific paths."""

import os
import re
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 method environments
    import tomli as tomllib

from .execution import InputAssetNotFoundError
from .models import validate_input_path, validate_internal_reference


def project_root():
    override = os.environ.get("ERS_ROOT")
    if override:
        return Path(override).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "tools/registry.json").is_file():
            return parent
    raise RuntimeError("Set ERS_ROOT to the deployed repository")


def resolve_config_path(config=None, *, repo=None):
    """Select a local TOML file with CLI, environment, then repository precedence."""
    repo = Path(repo) if repo is not None else project_root()
    configured = os.environ.get("ERS_CONFIG")
    if config is not None:
        path = Path(config).expanduser()
    elif configured:
        path = repo / Path(configured).expanduser()
    else:
        path = repo / "mcp_server/roots.local.toml"
        return path.resolve() if path.is_file() else None

    if not path.is_file():
        raise FileNotFoundError(f"Local roots configuration does not exist: {path.absolute()}")
    return path.resolve()


def read_local_config(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def method_weights_dir(method_name, *, repo=None):
    """Resolve a method's private deployment assets inside RS-Weights."""
    if not isinstance(method_name, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", method_name) is None:
        raise ValueError("Invalid method name for weight deployment")
    repository = Path(repo).expanduser().resolve() if repo is not None else project_root()
    weights = (repository / "RS-Weights").resolve()
    directory = (weights / method_name).resolve()
    if not weights.is_relative_to(repository) or not directory.is_relative_to(weights):
        raise ValueError("Weights escape the deployed repository or RS-Weights root")
    return directory


class AssetPaths:
    def __init__(self, repo=None, data=None, outputs=None, *, allow_absolute_inputs=True):
        self.roots = {"repo": Path(repo or project_root()).resolve()}
        if data:
            self.roots["data"] = Path(data).resolve()
        if outputs:
            self.roots["outputs"] = Path(outputs).resolve()
        elif data:
            self.roots["outputs"] = self.roots["data"] / "tool-results"
        self.allow_absolute_inputs = bool(allow_absolute_inputs)

    @classmethod
    def from_environment(cls, *, allow_absolute_inputs=None):
        repo = project_root()
        config = resolve_config_path(repo=repo)
        settings = read_local_config(config).get("paths", {}) if config is not None else {}
        base = config.parent if config is not None else repo

        def root(key, env):
            value = os.environ.get(env) or settings.get(key)
            return base / Path(value).expanduser() if value else None

        data = root("data_root", "ERS_DATA_ROOT")
        outputs = root("output_root", "ERS_OUTPUT_ROOT")
        if data is None:
            dataset = repo / "RS-Data"
            data = dataset / "data"
            if outputs is None:
                outputs = dataset / "outputs"
        if allow_absolute_inputs is None:
            policy = os.environ.get("ERS_INPUT_POLICY", "").strip()
            if policy in {"", "local_absolute"}:
                allow_absolute_inputs = True
            elif policy == "confined":
                allow_absolute_inputs = False
            else:
                raise ValueError(f"Invalid deployment setting ERS_INPUT_POLICY: {policy!r}")
        return cls(repo, data, outputs, allow_absolute_inputs=allow_absolute_inputs)

    def _public_root_for_path(self, path: Path) -> tuple[str, Path] | None:
        resolved = Path(path).resolve()
        for alias in ("outputs", "data"):
            root = self.roots.get(alias)
            if root is not None:
                resolved_root = root.resolve()
                if resolved.is_relative_to(resolved_root):
                    return alias, resolved_root
        return None

    def public_root(self, path: str | Path) -> Path | None:
        owner = self._public_root_for_path(Path(path))
        return owner[1] if owner is not None else None

    def resolve(self, reference, *, must_exist=False):
        validate_internal_reference(reference)
        alias, *parts = reference.split("/")
        if alias not in self.roots:
            raise ValueError(f"Asset root {alias} is not configured; set paths.data_root/output_root or ERS_DATA_ROOT/OUTPUT_ROOT")
        root = self.roots[alias].resolve()
        path = root.joinpath(*parts).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Asset escapes its configured root (including symlinks)")
        if must_exist and not path.is_file():
            if alias == "repo":
                raise FileNotFoundError(f"Repository asset does not exist: {reference}")
            raise InputAssetNotFoundError(f"Input asset does not exist: {reference}")
        return path

    def resolve_input(self, reference: str, *, must_exist: bool = False) -> Path:
        validate_input_path(reference)
        if reference.startswith("/"):
            if not self.allow_absolute_inputs:
                raise ValueError(
                    "Absolute input paths are not allowed in confined mode; "
                    "use data/..., outputs/..., or a data_root-relative path"
                )
            raw = Path(reference)
            resolved = raw.resolve()
            ancestors = (raw, *raw.parents)
            for alias in ("outputs", "data"):
                root = self.roots.get(alias)
                if root is None:
                    continue
                resolved_root = root.resolve()
                if any(ancestor.resolve() == resolved_root for ancestor in ancestors):
                    if not resolved.is_relative_to(resolved_root):
                        raise ValueError("Asset escapes its configured root (including symlinks)")
            repo_root = self.roots["repo"].resolve()
            if resolved.is_relative_to(repo_root) and self._public_root_for_path(resolved) is None:
                raise ValueError("Public inputs cannot reference repo/... internals")
            if must_exist and not resolved.is_file():
                raise InputAssetNotFoundError(f"Input asset does not exist: {reference}")
            return resolved
        if reference.startswith("data/") or reference.startswith("outputs/") or reference in {"data", "outputs"}:
            return self.resolve(reference, must_exist=must_exist)
        return self.resolve(f"data/{reference}", must_exist=must_exist)

    def reference(self, path):
        path = Path(path).resolve()
        for alias in ("outputs", "data", "repo"):
            root = self.roots.get(alias)
            if root and path.is_relative_to(root.resolve()):
                relative = path.relative_to(root.resolve()).as_posix()
                return alias if relative == "." else f"{alias}/{relative}"
        raise ValueError("File is outside all configured asset roots")

    def redact(self, message):
        for root, alias in sorted(((str(p), a) for a, p in self.roots.items()), reverse=True, key=lambda item: len(item[0])):
            message = message.replace(root, alias)
        return message
