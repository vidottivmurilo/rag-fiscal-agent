from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rag_fiscal.config import settings
from rag_fiscal.reranker import CrossEncoderReranker
from rag_fiscal.retrieval import HybridSearchHit, hybrid_search_with_timings

DEFAULT_BENCHMARK_OUTPUT = Path(__file__).resolve().parents[2] / "docs" / "rerank-benchmark.md"


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    query: str
    expected_source: str


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        query="Qual a diferença entre CFOP 5102 e CFOP 6102 na venda de mercadoria?",
        expected_source="01_cfop_venda_mercadorias.md",
    ),
    BenchmarkCase(
        query="Quando usar CSOSN 101 versus CSOSN 500 no Simples Nacional?",
        expected_source="02_simples_nacional_csosn.md",
    ),
    BenchmarkCase(
        query="Qual o prazo padrão para cancelamento de NF-e modelo 55 (evento 110111)?",
        expected_source="03_nfe_cancelamento_cce.md",
    ),
    BenchmarkCase(
        query="Quais são as alíquotas mínima e máxima do ISS na LC 116/2003?",
        expected_source="04_retencao_iss_lc116.md",
    ),
    BenchmarkCase(
        query="Qual o valor mínimo para dispensa de retenção do IRRF DARF 1708 e da CSRF 5952?",
        expected_source="05_retencao_irrf_csrf.md",
    ),
    BenchmarkCase(
        query="Quais as alíquotas de PIS e COFINS no regime cumulativo versus não cumulativo?",
        expected_source="06_pis_cofins_regimes.md",
    ),
    BenchmarkCase(
        query="Quais séries da EFD-Reinf tratam retenções e como funciona a multa MAED na DCTFWeb?",
        expected_source="07_efd_reinf_dctfweb.md",
    ),
    BenchmarkCase(
        query="Qual a diferença entre código NCM de 8 dígitos e código CEST de 7 dígitos?",
        expected_source="08_ncm_cest_classificacao.md",
    ),
    BenchmarkCase(
        query="Quais tributos serão substituídos por IBS e CBS na Reforma Tributária EC 132/2023?",
        expected_source="09_reforma_tributaria_ibs_cbs.md",
    ),
    BenchmarkCase(
        query="O que é a DIMP e como ocorre a conciliação financeira de PIX e cartões?",
        expected_source="10_conciliacao_pix_dimp.md",
    ),
    BenchmarkCase(
        query="Qual a retenção e o código da Taxa de Desempacotamento Emocional do Grupo Pato Dourado?",
        expected_source="11_politica_interna_empresa_ficticia.md",
    ),
    BenchmarkCase(
        query="Qual ferramenta e pressão em bar usar para sacar o pino do coquilho do Guindaste Zulaine?",
        expected_source="12_manual_pino_coquilho_guindaste_zulaine.md",
    ),
)


def compute_percentile(values: list[float], percentile: float) -> float:
    """Calcula percentil linearmente interpolado (ex.: 50 para p50, 95 para p95)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (percentile / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def find_expected_rank(hits: list[HybridSearchHit], expected_source: str) -> int | None:
    """Retorna a posição (1-based) do primeiro hit cujo `source` corresponde ao esperado."""
    for idx, hit in enumerate(hits, start=1):
        if hit.source == expected_source:
            return idx
    return None


def compute_hit_and_mrr(
    ranks: list[int | None],
    *,
    k: int = 4,
) -> tuple[float, float]:
    """Calcula Hit@k e MRR@k a partir da lista de posições encontradas."""
    if not ranks:
        return 0.0, 0.0
    hits_in_k = sum(1 for r in ranks if r is not None and r <= k)
    rr_sum = sum(1.0 / r for r in ranks if r is not None and r <= k)
    return hits_in_k / len(ranks), rr_sum / len(ranks)


def run_benchmark(
    *,
    output_path: Path = DEFAULT_BENCHMARK_OUTPUT,
    top_k: int = 4,
    candidate_pool: int = 20,
) -> dict[str, object]:
    """Executa benchmark real comparando RRF puro vs RRF top-20 + CrossEncoder."""
    reranker = CrossEncoderReranker(model_name=settings.rerank_model)

    t_warm_start = time.perf_counter()
    reranker.score("aquecimento do modelo cross encoder", ["documento de aquecimento"])
    warmup_ms = (time.perf_counter() - t_warm_start) * 1000.0
    # Warm-up da conexão Postgres/Ollama fora da janela de medição
    hybrid_search_with_timings(
        BENCHMARK_CASES[0].query,
        limit=top_k,
        candidate_pool=candidate_pool,
        use_rerank=False,
    )

    rrf_latencies: list[float] = []
    rerank_total_latencies: list[float] = []
    rerank_only_latencies: list[float] = []
    rrf_ranks: list[int | None] = []
    rerank_ranks: list[int | None] = []
    rows_md: list[str] = []

    for idx, case in enumerate(BENCHMARK_CASES, start=1):
        res_rrf = hybrid_search_with_timings(
            case.query,
            limit=top_k,
            candidate_pool=candidate_pool,
            use_rerank=False,
        )
        res_rerank = hybrid_search_with_timings(
            case.query,
            limit=top_k,
            candidate_pool=candidate_pool,
            use_rerank=True,
            reranker=reranker,
        )

        rrf_rank = find_expected_rank(res_rrf.hits, case.expected_source)
        rerank_rank = find_expected_rank(res_rerank.hits, case.expected_source)

        rrf_latencies.append(res_rrf.retrieval_ms)
        rerank_total_latencies.append(res_rerank.retrieval_ms + res_rerank.rerank_ms)
        rerank_only_latencies.append(res_rerank.rerank_ms)
        rrf_ranks.append(rrf_rank)
        rerank_ranks.append(rerank_rank)

        rrf_top1 = res_rrf.hits[0].source if res_rrf.hits else "-"
        rerank_top1 = res_rerank.hits[0].source if res_rerank.hits else "-"
        rows_md.append(
            f"| {idx:02d} | `{case.expected_source}` | "
            f"{rrf_rank or '-'} (`{rrf_top1}`) | {rerank_rank or '-'} (`{rerank_top1}`) | "
            f"{res_rrf.retrieval_ms:.1f} | {res_rerank.rerank_ms:.1f} |"
        )

    rrf_hit4, rrf_mrr4 = compute_hit_and_mrr(rrf_ranks, k=top_k)
    rerank_hit4, rerank_mrr4 = compute_hit_and_mrr(rerank_ranks, k=top_k)

    summary = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": settings.rerank_model,
        "cases": len(BENCHMARK_CASES),
        "candidate_pool": candidate_pool,
        "top_k": top_k,
        "warmup_ms": round(warmup_ms, 2),
        "rrf_only": {
            "p50_ms": round(compute_percentile(rrf_latencies, 50), 2),
            "p95_ms": round(compute_percentile(rrf_latencies, 95), 2),
            "mean_ms": round(sum(rrf_latencies) / len(rrf_latencies), 2),
            "hit_at_4": round(rrf_hit4, 4),
            "mrr_at_4": round(rrf_mrr4, 4),
        },
        "rrf_cross_encoder": {
            "p50_ms": round(compute_percentile(rerank_total_latencies, 50), 2),
            "p95_ms": round(compute_percentile(rerank_total_latencies, 95), 2),
            "mean_ms": round(sum(rerank_total_latencies) / len(rerank_total_latencies), 2),
            "rerank_step_p50_ms": round(compute_percentile(rerank_only_latencies, 50), 2),
            "rerank_step_p95_ms": round(compute_percentile(rerank_only_latencies, 95), 2),
            "hit_at_4": round(rerank_hit4, 4),
            "mrr_at_4": round(rerank_mrr4, 4),
        },
    }

    report_lines = [
        "# Benchmark de Reranking Local (`RRF` vs `RRF top-20 + CrossEncoder`)",
        "",
        f"- **Data (UTC):** {summary['generated_at']}",
        f"- **Modelo CrossEncoder:** `{settings.rerank_model}`",
        f"- **Warm-up inicial (carga do modelo):** {summary['warmup_ms']} ms",
        f"- **Configuração:** `candidate_pool={candidate_pool}`, `top_k={top_k}`, `cases={len(BENCHMARK_CASES)}`",
        "",
        "## Resumo Comparativo",
        "",
        "| Modo | p50 (ms) | p95 (ms) | Média (ms) | Hit@4 | MRR@4 |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| `rrf_only` | {summary['rrf_only']['p50_ms']:.2f} | "
            f"{summary['rrf_only']['p95_ms']:.2f} | {summary['rrf_only']['mean_ms']:.2f} | "
            f"{summary['rrf_only']['hit_at_4']:.4f} | {summary['rrf_only']['mrr_at_4']:.4f} |"
        ),
        (
            f"| `rrf_cross_encoder` | {summary['rrf_cross_encoder']['p50_ms']:.2f} | "
            f"{summary['rrf_cross_encoder']['p95_ms']:.2f} | "
            f"{summary['rrf_cross_encoder']['mean_ms']:.2f} | "
            f"{summary['rrf_cross_encoder']['hit_at_4']:.4f} | "
            f"{summary['rrf_cross_encoder']['mrr_at_4']:.4f} |"
        ),
        "",
        (
            f"- **Custo isolado da etapa CrossEncoder:** "
            f"p50 = `{summary['rrf_cross_encoder']['rerank_step_p50_ms']:.2f} ms`, "
            f"p95 = `{summary['rrf_cross_encoder']['rerank_step_p95_ms']:.2f} ms`."
        ),
        "",
        "## Detalhamento por Query (12 Documentos)",
        "",
        "| # | Esperado | Rank RRF (Top-1) | Rank CrossEncoder (Top-1) | RRF (ms) | Rerank (ms) |",
        "|---|---|---|---|---:|---:|",
        *rows_md,
        "",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(report_lines), encoding="utf-8")
    return summary


def main() -> None:
    summary = run_benchmark()
    print("Benchmark concluído:", summary)


if __name__ == "__main__":
    main()
