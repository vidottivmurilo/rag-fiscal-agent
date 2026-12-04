# Benchmark de Reranking Local (`RRF` vs `RRF top-20 + CrossEncoder`)

- **Data (UTC):** 2026-12-04T20:21:13Z
- **Modelo CrossEncoder:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
- **Warm-up inicial (carga do modelo):** 104175.47 ms
- **Configuração:** `candidate_pool=20`, `top_k=4`, `cases=12`

## Resumo Comparativo

| Modo | p50 (ms) | p95 (ms) | Média (ms) | Hit@4 | MRR@4 |
|---|---:|---:|---:|---:|---:|
| `rrf_only` | 2230.57 | 2246.55 | 2227.24 | 1.0000 | 1.0000 |
| `rrf_cross_encoder` | 3438.67 | 3527.12 | 3426.83 | 1.0000 | 1.0000 |

- **Custo isolado da etapa CrossEncoder:** p50 = `1198.32 ms`, p95 = `1271.36 ms`.

## Detalhamento por Query (12 Documentos)

| # | Esperado | Rank RRF (Top-1) | Rank CrossEncoder (Top-1) | RRF (ms) | Rerank (ms) |
|---|---|---|---|---:|---:|
| 01 | `01_cfop_venda_mercadorias.md` | 1 (`01_cfop_venda_mercadorias.md`) | 1 (`01_cfop_venda_mercadorias.md`) | 2187.3 | 1280.8 |
| 02 | `02_simples_nacional_csosn.md` | 1 (`02_simples_nacional_csosn.md`) | 1 (`02_simples_nacional_csosn.md`) | 2253.2 | 1191.4 |
| 03 | `03_nfe_cancelamento_cce.md` | 1 (`03_nfe_cancelamento_cce.md`) | 1 (`03_nfe_cancelamento_cce.md`) | 2234.1 | 1210.0 |
| 04 | `04_retencao_iss_lc116.md` | 1 (`04_retencao_iss_lc116.md`) | 1 (`04_retencao_iss_lc116.md`) | 2217.9 | 1161.7 |
| 05 | `05_retencao_irrf_csrf.md` | 1 (`05_retencao_irrf_csrf.md`) | 1 (`05_retencao_irrf_csrf.md`) | 2220.5 | 1187.4 |
| 06 | `06_pis_cofins_regimes.md` | 1 (`06_pis_cofins_regimes.md`) | 1 (`06_pis_cofins_regimes.md`) | 2241.1 | 1200.1 |
| 07 | `07_efd_reinf_dctfweb.md` | 1 (`07_efd_reinf_dctfweb.md`) | 1 (`07_efd_reinf_dctfweb.md`) | 2222.1 | 964.2 |
| 08 | `08_ncm_cest_classificacao.md` | 1 (`08_ncm_cest_classificacao.md`) | 1 (`08_ncm_cest_classificacao.md`) | 2227.5 | 1240.1 |
| 09 | `09_reforma_tributaria_ibs_cbs.md` | 1 (`09_reforma_tributaria_ibs_cbs.md`) | 1 (`09_reforma_tributaria_ibs_cbs.md`) | 2233.8 | 1263.7 |
| 10 | `10_conciliacao_pix_dimp.md` | 1 (`10_conciliacao_pix_dimp.md`) | 1 (`10_conciliacao_pix_dimp.md`) | 2233.7 | 1178.1 |
| 11 | `11_politica_interna_empresa_ficticia.md` | 1 (`11_politica_interna_empresa_ficticia.md`) | 1 (`11_politica_interna_empresa_ficticia.md`) | 2233.7 | 1196.6 |
| 12 | `12_manual_pino_coquilho_guindaste_zulaine.md` | 1 (`12_manual_pino_coquilho_guindaste_zulaine.md`) | 1 (`12_manual_pino_coquilho_guindaste_zulaine.md`) | 2221.9 | 1209.8 |
