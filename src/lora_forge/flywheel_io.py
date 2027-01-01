"""Data Flywheel schemas, JSONL IO, diff-hunk/patch parsers, and pytest sandbox runner."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from lora_forge.dora_qlora import PEFTMethod


class FlywheelHeldoutEval(BaseModel):
    """Held-out evaluation on strictly unseen coding tasks."""

    arm: str
    num_tasks: int
    mean_nll: float
    perplexity: float
    json_valid_rate: float
    file_match_rate: float
    ast_valid_rate: float
    pytest_pass_rate: float
    mean_latency_ms: float
    per_task: list[dict[str, Any]] = Field(default_factory=list)


class FlywheelDistillationReport(BaseModel):
    """End-to-end Base vs Trajectory-Distilled SLM Data Flywheel report."""

    model_name: str
    peft_method: PEFTMethod
    trajectories_path: str
    train_trajectories: int
    heldout_tasks: int
    train_task_ids: list[str]
    heldout_task_ids: list[str]
    total_params: int
    trainable_params: int
    trainable_pct: float
    epochs: int
    initial_train_loss: float
    final_train_loss: float
    train_sec: float
    base_eval: FlywheelHeldoutEval
    distilled_eval: FlywheelHeldoutEval
    perplexity_reduction_pct: float
    json_valid_gain: float
    pytest_pass_gain: float


class IterativeFlywheelReport(BaseModel):
    """2-Stage Closed-Loop Flywheel: Compact Diff-Hunk SFT -> On-Policy Execution-DPO."""

    model_name: str
    representation: str = "diff_hunk"
    train_tasks: int
    heldout_tasks: int
    sft_epochs: int
    dpo_epochs: int
    dpo_pairs_collected: int
    dpo_execution_rollouts: int
    dpo_initial_loss: float
    dpo_final_loss: float
    dpo_preference_acc: float
    dpo_reward_margin: float
    base_eval: FlywheelHeldoutEval
    sft_eval: FlywheelHeldoutEval
    dpo_eval: FlywheelHeldoutEval
    total_sec: float


def default_flywheel_jsonl_path() -> Path:
    """Default location of forge-agent rejection-sampled Data Flywheel export."""
    return (
        Path(__file__).resolve().parents[3]
        / "forge-agent"
        / ".forge"
        / "flywheel_trajectories.jsonl"
    )


def lora_research_summary_path() -> Path:
    """Path to persisted lora-forge research experiment summary JSON."""
    return Path.home() / ".cache" / "lora-forge" / "research_summary.json"


def load_lora_research_summary() -> dict[str, Any]:
    """Load cached lora-forge research results if present."""
    p = lora_research_summary_path()
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_lora_research_section(section: str, payload: Any) -> Path:
    """Persist one research section atomically into lora-forge summary JSON."""
    p = lora_research_summary_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = load_lora_research_summary()
    cur[section] = payload
    p.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return p


def load_flywheel_records(
    jsonl_path: Path | str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load split trajectories & assert zero task-ID leakage between train & heldout."""
    p = Path(jsonl_path)
    if not p.exists():
        raise FileNotFoundError(f"Flywheel JSONL not found: {p}")

    train_recs: list[dict[str, Any]] = []
    eval_recs: list[dict[str, Any]] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        split = str(rec.get("split", ""))
        if split == "train" and bool(rec.get("resolved", False)):
            train_recs.append(rec)
        elif split == "eval_heldout":
            eval_recs.append(rec)

    train_ids = {str(r["task_id"]) for r in train_recs}
    eval_ids = {str(r["task_id"]) for r in eval_recs}
    overlap = train_ids & eval_ids
    if overlap:
        raise ValueError(f"Data Flywheel task-ID leakage between train & eval_heldout: {overlap}")
    if not train_recs or not eval_recs:
        raise ValueError("Flywheel JSONL must contain both resolved `train` and `eval_heldout`.")
    return train_recs, eval_recs


def parse_patch_json(raw_text: str) -> tuple[str | None, str | None, bool]:
    """Strictly parse `{ "file": ..., "patched_code": ... }` JSON from generated text."""
    text = raw_text.strip()
    start = text.find("{")
    if start < 0:
        return None, None, False
    try:
        obj = json.loads(text[start:])
    except json.JSONDecodeError:
        end = text.rfind("}")
        if end <= start:
            return None, None, False
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None, None, False

    if not isinstance(obj, dict):
        return None, None, False
    f = obj.get("file")
    code = obj.get("patched_code")
    if isinstance(f, str) and isinstance(code, str) and bool(code.strip()):
        return f, code, True
    return None, None, False


def parse_diff_hunk_json(
    raw_text: str, buggy_code: str
) -> tuple[str | None, str | None, bool]:
    """Parse `{ "file": ..., "search": ..., "replace": ... }` JSON and reconstruct code."""
    text = raw_text.strip()
    start = text.find("{")
    if start < 0:
        return None, None, False
    obj: Any = None
    try:
        obj = json.loads(text[start:])
    except json.JSONDecodeError:
        end = text.rfind("}")
        if end <= start:
            return None, None, False
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None, None, False

    if not isinstance(obj, dict):
        return None, None, False
    f = obj.get("file")
    search = obj.get("search")
    replace = obj.get("replace")
    if not (isinstance(f, str) and isinstance(search, str) and isinstance(replace, str)):
        return None, None, False
    if search and search in buggy_code:
        return f, buggy_code.replace(search, replace, 1), True
    stripped = search.strip()
    if stripped and buggy_code.count(stripped) == 1:
        return f, buggy_code.replace(stripped, replace.strip(), 1), True
    return f, None, True


def _run_pytest_sandbox(
    files: dict[str, str], target_file: str, code: str, timeout: int = 12
) -> bool:
    """Write unseen repo workspace with generated code and execute real pytest verification."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="lora_fw_"))
    try:
        root = tmp_dir.resolve()
        updated = dict(files)
        updated[target_file] = code
        for rel, content in updated.items():
            dest = (root / rel).resolve()
            dest.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


RepresentationMode = Literal["full_module", "diff_hunk"]

__all__ = [
    "FlywheelDistillationReport",
    "FlywheelHeldoutEval",
    "IterativeFlywheelReport",
    "RepresentationMode",
    "_run_pytest_sandbox",
    "default_flywheel_jsonl_path",
    "load_flywheel_records",
    "load_lora_research_summary",
    "lora_research_summary_path",
    "parse_diff_hunk_json",
    "parse_patch_json",
    "save_lora_research_section",
]
