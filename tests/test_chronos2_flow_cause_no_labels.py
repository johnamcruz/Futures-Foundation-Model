"""No-labels rule: training, selection and pass-rule code never reach a label or report module."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "futures_foundation/finetune/classifiers/chronos2/flow_cause"
TRAINING_AND_SELECTION = ("train", "model", "dataset", "features", "normalize", "lin", "stats",
                          "decision", "evaluate", "checks", "folds", "store", "touch", "price_cache",
                          "temporal", "temporal_model", "contract", "contrastive",
                          "dataset3", "model3", "train3", "evaluate3", "decision3", "fail_fast3",
                          "depth_features", "depth_book", "ofi",
                          "temporal3", "temporal_model3", "evaluate_c3", "fail_fast_c3")
FORBIDDEN = ("report", "futures_foundation.labels", "futures_foundation.regime", "futures_foundation.trend",
             "futures_foundation.market_context", "futures_foundation.market_context_training",
             "futures_foundation.candle_psychology", "futures_foundation.pivots",
             "futures_foundation.primitives.detection", "futures_foundation.changepoint")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                found |= {(node.module or "") if node.module else a.name for a in node.names}
                found |= {f"{node.module}.{a.name}" if node.module else a.name for a in node.names}
            else:
                found.add(node.module or "")
                found |= {f"{node.module}.{a.name}" for a in node.names}
    return found


def _local(name: str) -> str | None:
    head = name.split(".")[0]
    return head if (PKG / f"{head}.py").is_file() else None


def _closure(start: str) -> set[str]:
    seen, todo = set(), [start]
    while todo:
        mod = todo.pop()
        if mod in seen or not (PKG / f"{mod}.py").is_file():
            continue
        seen.add(mod)
        for name in _imports(PKG / f"{mod}.py"):
            short = name.replace("futures_foundation.finetune.classifiers.chronos2.flow_cause.", "")
            local = _local(short)
            if local:
                todo.append(local)
            seen.add("ext:" + name)
    return seen


def test_training_and_selection_never_reach_labels_or_reports():
    for module in TRAINING_AND_SELECTION:
        if not (PKG / f"{module}.py").is_file():
            continue
        closure = _closure(module)
        assert not closure & {"report", "report_temporal", "report3", "report_learning"}, \
            f"{module} reaches a report module"
        externals = {x[4:] for x in closure if x.startswith("ext:")}
        for banned in FORBIDDEN[1:]:
            assert not any(e == banned or e.startswith(banned + ".") for e in externals), (module, banned)


def test_report_is_only_called_after_the_decision():
    text = (ROOT / "futures_foundation/orchestration/flow_cause.py").read_text()
    decision = text.index('_atomic_json(fold_dir / "decision.json", decision)')
    report = text.index("report = hooks.report(")
    assert decision < report


def test_no_state_label_words_in_training_code():
    for module in ("train", "model", "lin", "normalize", "dataset", "dataset3", "model3", "train3"):
        source = (PKG / f"{module}.py").read_text().lower()
        code = "\n".join(line for line in source.splitlines() if not line.strip().startswith(("#", '"', "'")))
        for word in ("absorption", "exhaustion", "quadrant", "vacuum", "setup"):
            assert word not in code, (module, word)


def test_hook_modules_import_reports_only_inside_report_methods():
    for module in ("stage_a", "stage_c", "stage_a3"):
        tree = ast.parse((PKG / f"{module}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name not in ("report", "markdown"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.ImportFrom):
                        names = {a.name for a in sub.names} | {sub.module or ""}
                        assert not names & {"report", "report_temporal", "report3"}, (module, node.name)
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        for n in top:
            names = {a.name for a in n.names} | {getattr(n, "module", "") or ""}
            assert not names & {"report", "report_temporal", "report3"}, module


def test_training_and_selection_never_reach_the_probe_atlas():
    """The atlas's probe labels are evaluation-only: no training/selection module reaches the atlas code."""
    for module in TRAINING_AND_SELECTION:
        if not (PKG / f"{module}.py").is_file():
            continue
        externals = {x[4:] for x in _closure(module) if x.startswith("ext:")}
        assert not any("flow_cause_atlas" in e or "probe_atlas" in e for e in externals), module
    for path in (ROOT / "futures_foundation/orchestration/flow_cause.py",
                 ROOT / "futures_foundation/orchestration/flow_cause_cli.py"):
        assert "flow_cause_atlas" not in path.read_text() and "probe_atlas" not in path.read_text(), path
