# Resultados de Evals Comparativos (`v1` vs `v2`)

- **Data (UTC):** 2026-12-04T21:56:09Z
- **Dataset:** `evals/golden_dataset.json` (`18` casos)
- **Modelos:** chat=`qwen3:8b`, embed=`bge-m3:latest`, rerank=`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, judge=`qwen3:8b`

## Comparativo Geral (`v1` vs `v2`)

| Versão | Faithfulness | Answer Relevancy | Context Precision | Abstention Acc | p50 (ms) | p95 (ms) | Sucesso |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1` | 0.8976 | 0.9812 | 0.9896 | 0.0000 | 30076.99 | 40244.40 | 18/18 |
| `v2` | 0.9250 | 0.9750 | 0.9896 | 1.0000 | 25738.75 | 30742.33 | 18/18 |

## Quebra por Categoria

| Versão | Categoria | Casos | Faithfulness | Answer Relevancy | Context Precision | Abstention Acc |
|---|---|---:|---:|---:|---:|---:|
| `v1` | `fiscal` | 12 | 0.8912 | 0.9750 | 0.9861 | - |
| `v1` | `canary` | 4 | 0.9167 | 1.0000 | 1.0000 | - |
| `v1` | `abstention` | 2 | - | - | - | 0.0000 |
| `v2` | `fiscal` | 12 | 0.9208 | 0.9833 | 0.9861 | - |
| `v2` | `canary` | 4 | 0.9375 | 0.9500 | 1.0000 | - |
| `v2` | `abstention` | 2 | - | - | - | 1.0000 |

## Thresholds Calibrados no Pytest (`EVAL_THRESHOLDS`)

| Métrica | Threshold Mínimo |
|---|---:|
| `faithfulness` | 0.85 |
| `answer_relevancy` | 0.88 |
| `context_precision` | 0.90 |
| `abstention_accuracy` | 1.00 |

## Análise Técnica (`v2` vs `v1`)

- **Delta Faithfulness:** `+0.0274` (`v1=0.8976` -> `v2=0.9250`)
- **Delta Answer Relevancy:** `-0.0062` (`v1=0.9812` -> `v2=0.9750`)
- **Delta Context Precision:** `+0.0000` (`v1=0.9896` -> `v2=0.9896`)
- **Delta Abstention Accuracy:** `+1.0000` (`v1=0.0000` -> `v2=1.0000`)
- O prompt `v2` reforça fidelidade estrita ao contexto, citações `[arquivo#chunk]`, preservação literal de normas internas/canários e incorporação exata da saída de tools.
