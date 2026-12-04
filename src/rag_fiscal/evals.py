from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deepeval.test_case import LLMTestCase
from psycopg import Error as PsycopgError

from rag_fiscal.config import settings
from rag_fiscal.db import get_connection
from rag_fiscal.evals_judge import (
    DEFAULT_GOLDEN_DATASET_PATH,
    OllamaDeepEvalLLM,
    build_deepeval_metrics,
    is_safe_abstention,
    load_golden_dataset,
)
from rag_fiscal.graph import build_rag_graph

DEFAULT_RESULTS_JSON_PATH = Path(__file__).resolve().parents[2] / "evals" / "results.json"
DEFAULT_RESULTS_MD_PATH = Path(__file__).resolve().parents[2] / "docs" / "evals-results.md"

DEFAULT_EVAL_THRESHOLDS: dict[str, float] = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.88,
    "context_precision": 0.90,
    "abstention_accuracy": 1.00,
}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def ensure_corpus_indexed() -> int:
    """Garante que há documentos indexados no PostgreSQL antes de rodar Evals."""
    try:
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM documents")
            row = cur.fetchone()
            doc_count = int(row[0]) if row else 0
    except PsycopgError as exc:
        raise RuntimeError(
            "Não foi possível conectar ao PostgreSQL. Execute `docker compose up -d postgres` "
            "e verifique `DATABASE_URL`."
        ) from exc

    if doc_count == 0:
        raise RuntimeError(
            "Nenhum documento indexado no PostgreSQL. Execute `uv run python -m rag_fiscal.ingest` "
            "antes de rodar a suíte de Evals."
        )
    return doc_count


def _evaluate_single_version(
    version: str,
    *,
    dataset_path: Path,
    judge: OllamaDeepEvalLLM,
    limit: int | None = None,
) -> dict[str, Any]:
    dataset = load_golden_dataset(dataset_path)
    cases = dataset.cases[:limit] if limit is not None else dataset.cases
    graph = build_rag_graph(prompt_version=version)
    faithfulness_metric, relevancy_metric, precision_metric = build_deepeval_metrics(judge)

    case_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    faithfulness_scores: list[float] = []
    relevancy_scores: list[float] = []
    precision_scores: list[float] = []
    abstention_outcomes: list[float] = []
    evaluated_cases = 0

    for idx, case in enumerate(cases, start=1):
        print(f"[{version}] ({idx}/{len(cases)}) {case.id} ({case.category})...")
        t0 = time.perf_counter()
        out = graph.invoke(
            {
                "question": case.question,
                "top_k": 4,
                "prompt_version": version,
                "steps": [],
            }
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(latency_ms)

        answer = str(out.get("answer", ""))
        sufficient = bool(out.get("context_sufficient", False))
        hits = out.get("hits", [])
        retrieval_context = [h.content for h in hits]

        entry: dict[str, Any] = {
            "id": case.id,
            "category": case.category,
            "question": case.question,
            "answer": answer,
            "context_sufficient": sufficient,
            "steps": list(out.get("steps", [])),
            "tool_used": out.get("tool_name"),
            "latency_ms": latency_ms,
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "abstention_passed": None,
            "error": None,
        }

        if case.category == "abstention":
            passed = is_safe_abstention(sufficient, answer)
            entry["abstention_passed"] = passed
            abstention_outcomes.append(1.0 if passed else 0.0)
            evaluated_cases += 1
            case_results.append(entry)
            continue

        if not retrieval_context:
            entry["error"] = "retrieval_context vazio para caso documental"
            case_results.append(entry)
            continue

        test_case = LLMTestCase(
            input=case.question,
            actual_output=answer,
            expected_output=case.expected_answer,
            retrieval_context=retrieval_context,
        )
        try:
            f_score = float(faithfulness_metric.measure(test_case))
            r_score = float(relevancy_metric.measure(test_case))
            p_score = float(precision_metric.measure(test_case))
            entry["faithfulness"] = round(f_score, 4)
            entry["answer_relevancy"] = round(r_score, 4)
            entry["context_precision"] = round(p_score, 4)
            faithfulness_scores.append(f_score)
            relevancy_scores.append(r_score)
            precision_scores.append(p_score)
            evaluated_cases += 1
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"

        case_results.append(entry)

    by_category: dict[str, dict[str, float | int]] = {}
    for category in ("fiscal", "canary", "abstention"):
        cat_items = [c for c in case_results if c["category"] == category]
        if not cat_items:
            continue
        if category == "abstention":
            passed_cnt = sum(1 for c in cat_items if c["abstention_passed"])
            by_category[category] = {
                "count": len(cat_items),
                "abstention_accuracy": round(passed_cnt / len(cat_items), 4),
            }
        else:
            f_vals = [float(c["faithfulness"]) for c in cat_items if c["faithfulness"] is not None]
            r_vals = [
                float(c["answer_relevancy"])
                for c in cat_items
                if c["answer_relevancy"] is not None
            ]
            p_vals = [
                float(c["context_precision"])
                for c in cat_items
                if c["context_precision"] is not None
            ]
            by_category[category] = {
                "count": len(cat_items),
                "faithfulness": _mean(f_vals),
                "answer_relevancy": _mean(r_vals),
                "context_precision": _mean(p_vals),
            }

    total_cases = len(cases)
    return {
        "faithfulness": _mean(faithfulness_scores),
        "answer_relevancy": _mean(relevancy_scores),
        "context_precision": _mean(precision_scores),
        "abstention_accuracy": _mean(abstention_outcomes),
        "latency_p50_ms": round(_percentile(latencies_ms, 50), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
        "evaluated_cases": evaluated_cases,
        "total_cases": total_cases,
        "success_rate": round(evaluated_cases / total_cases, 4) if total_cases else 0.0,
        "by_category": by_category,
        "cases": case_results,
    }


def render_markdown_report(results: dict[str, Any]) -> str:
    """Gera o relatório Markdown `docs/evals-results.md` a partir de `results`."""
    versions = results["versions"]
    thresholds = results["thresholds"]
    models = results["models"]

    lines = [
        "# Resultados de Evals Comparativos (`v1` vs `v2`)",
        "",
        f"- **Data (UTC):** {results['generated_at']}",
        f"- **Dataset:** `evals/golden_dataset.json` (`{results['dataset_size']}` casos)",
        (
            f"- **Modelos:** chat=`{models['chat']}`, embed=`{models['embed']}`, "
            f"rerank=`{models['rerank']}`, judge=`{models['judge']}`"
        ),
        "",
        "## Comparativo Geral (`v1` vs `v2`)",
        "",
        (
            "| Versão | Faithfulness | Answer Relevancy | Context Precision | "
            "Abstention Acc | p50 (ms) | p95 (ms) | Sucesso |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for ver, data in versions.items():
        lines.append(
            f"| `{ver}` | {data['faithfulness']:.4f} | {data['answer_relevancy']:.4f} | "
            f"{data['context_precision']:.4f} | {data['abstention_accuracy']:.4f} | "
            f"{data['latency_p50_ms']:.2f} | {data['latency_p95_ms']:.2f} | "
            f"{data['evaluated_cases']}/{data['total_cases']} |"
        )

    lines.extend(
        [
            "",
            "## Quebra por Categoria",
            "",
            "| Versão | Categoria | Casos | Faithfulness | Answer Relevancy | Context Precision | Abstention Acc |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for ver, data in versions.items():
        for cat, cat_data in data.get("by_category", {}).items():
            if cat == "abstention":
                lines.append(
                    f"| `{ver}` | `{cat}` | {cat_data['count']} | - | - | - | "
                    f"{cat_data['abstention_accuracy']:.4f} |"
                )
            else:
                lines.append(
                    f"| `{ver}` | `{cat}` | {cat_data['count']} | "
                    f"{cat_data['faithfulness']:.4f} | {cat_data['answer_relevancy']:.4f} | "
                    f"{cat_data['context_precision']:.4f} | - |"
                )

    lines.extend(
        [
            "",
            "## Thresholds Calibrados no Pytest (`EVAL_THRESHOLDS`)",
            "",
            "| Métrica | Threshold Mínimo |",
            "|---|---:|",
        ]
    )
    for metric_name, min_val in thresholds.items():
        lines.append(f"| `{metric_name}` | {min_val:.2f} |")

    if "v1" in versions and "v2" in versions:
        v1 = versions["v1"]
        v2 = versions["v2"]
        df = round(v2["faithfulness"] - v1["faithfulness"], 4)
        dr = round(v2["answer_relevancy"] - v1["answer_relevancy"], 4)
        dp = round(v2["context_precision"] - v1["context_precision"], 4)
        da = round(v2["abstention_accuracy"] - v1["abstention_accuracy"], 4)
        lines.extend(
            [
                "",
                "## Análise Técnica (`v2` vs `v1`)",
                "",
                f"- **Delta Faithfulness:** `{df:+.4f}` (`v1={v1['faithfulness']:.4f}` -> `v2={v2['faithfulness']:.4f}`)",
                f"- **Delta Answer Relevancy:** `{dr:+.4f}` (`v1={v1['answer_relevancy']:.4f}` -> `v2={v2['answer_relevancy']:.4f}`)",
                f"- **Delta Context Precision:** `{dp:+.4f}` (`v1={v1['context_precision']:.4f}` -> `v2={v2['context_precision']:.4f}`)",
                f"- **Delta Abstention Accuracy:** `{da:+.4f}` (`v1={v1['abstention_accuracy']:.4f}` -> `v2={v2['abstention_accuracy']:.4f}`)",
                (
                    "- O prompt `v2` reforça fidelidade estrita ao contexto, citações `[arquivo#chunk]`, "
                    "preservação literal de normas internas/canários e incorporação exata da saída de tools."
                ),
            ]
        )

    lines.append("")
    return "\n".join(lines)


def write_eval_artifacts(
    results: dict[str, Any],
    *,
    output_json: Path = DEFAULT_RESULTS_JSON_PATH,
    output_md: Path = DEFAULT_RESULTS_MD_PATH,
) -> None:
    """Grava `evals/results.json` e `docs/evals-results.md`."""
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.write_text(render_markdown_report(results), encoding="utf-8")


def run_evals(
    *,
    versions: list[str] | None = None,
    dataset_path: Path = DEFAULT_GOLDEN_DATASET_PATH,
    output_json: Path = DEFAULT_RESULTS_JSON_PATH,
    output_md: Path = DEFAULT_RESULTS_MD_PATH,
    limit: int | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Executa o benchmark comparativo de Evals contra o stack local real."""
    ensure_corpus_indexed()
    target_versions = versions or ["v1", "v2"]
    dataset = load_golden_dataset(dataset_path)
    selected_count = len(dataset.cases[:limit] if limit is not None else dataset.cases)
    judge = OllamaDeepEvalLLM()

    version_results: dict[str, Any] = {}
    for ver in target_versions:
        version_results[ver] = _evaluate_single_version(
            ver,
            dataset_path=dataset_path,
            judge=judge,
            limit=limit,
        )

    results = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_size": selected_count,
        "models": {
            "chat": settings.ollama_chat_model,
            "embed": settings.ollama_embed_model,
            "rerank": settings.rerank_model,
            "judge": settings.ollama_chat_model,
        },
        "thresholds": dict(thresholds or DEFAULT_EVAL_THRESHOLDS),
        "versions": version_results,
    }
    write_eval_artifacts(results, output_json=output_json, output_md=output_md)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner comparativo de Evals (DeepEval + Ollama)")
    parser.add_argument(
        "--versions",
        "--compare",
        nargs="+",
        default=["v1", "v2"],
        help="Versões de prompt para comparar (default: v1 v2).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_RESULTS_JSON_PATH,
        help="Caminho de saída para results.json.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_RESULTS_MD_PATH,
        help="Caminho de saída para evals-results.md.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita a quantidade de casos executados (opcional).",
    )
    args = parser.parse_args()
    results = run_evals(
        versions=args.versions,
        output_json=args.output_json,
        output_md=args.output_md,
        limit=args.limit,
    )
    for ver, metrics in results["versions"].items():
        print(
            f"[{ver}] faithfulness={metrics['faithfulness']:.4f}, "
            f"answer_relevancy={metrics['answer_relevancy']:.4f}, "
            f"context_precision={metrics['context_precision']:.4f}, "
            f"abstention_accuracy={metrics['abstention_accuracy']:.4f}, "
            f"p50={metrics['latency_p50_ms']:.1f}ms, p95={metrics['latency_p95_ms']:.1f}ms"
        )


if __name__ == "__main__":
    main()
