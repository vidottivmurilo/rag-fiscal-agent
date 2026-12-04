from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag_fiscal.config import settings

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


@dataclass(frozen=True, slots=True)
class PromptPair:
    """Par versionado de prompts (system + user template)."""

    version: str
    system_prompt: str
    user_template: str


def load_prompt_pair(
    version: str | None = None,
    *,
    prompts_dir: Path | None = None,
) -> PromptPair:
    """Carrega `system.md` e `user.md` da versão especificada a partir da raiz `prompts/`."""
    target_version = (version or settings.prompt_version).strip()
    if not target_version or "/" in target_version or "\\" in target_version or ".." in target_version:
        raise ValueError(f"Versão de prompt inválida: {version!r}")

    base_dir = prompts_dir or DEFAULT_PROMPTS_DIR
    version_dir = base_dir / target_version
    system_path = version_dir / "system.md"
    user_path = version_dir / "user.md"

    if not version_dir.is_dir() or not system_path.is_file() or not user_path.is_file():
        raise FileNotFoundError(
            f"Versão de prompt '{target_version}' não encontrada em '{base_dir}'."
        )

    return PromptPair(
        version=target_version,
        system_prompt=system_path.read_text(encoding="utf-8").strip(),
        user_template=user_path.read_text(encoding="utf-8").strip(),
    )
