# rag-fiscal-agent

Assistente inteligente baseado em **RAG Híbrido**, **LangGraph**, **Tool Calling / MCP**, **Reranking CrossEncoder** e **Arquitetura Orientada a Eventos** para consulta a normas fiscais, tributárias, financeiras e procedimentos operacionais internos — rodando **100% localmente e sem custo de API**.

> Projeto de engenharia de IA aplicada em produção (Dias 1 a 12): ingestão assíncrona via LocalStack (`S3` + `SQS` + `DLQ` + `Secrets Manager`), busca híbrida (`pgvector` HNSW + `tsvector` GIN + `RRF`), reranking local (`CrossEncoder`), grafo `LangGraph` com re-query condicional e `@tool`/`MCP`, prompts versionados (`v1`/`v2`), Evals automatizados com `DeepEval` + Ollama local e observabilidade LLMOps com `Langfuse` self-hosted.

---

## Destaques de Arquitetura

- **Ingestão Assíncrona Orientada a Eventos:** upload via `POST /documents` (`multipart/form-data`, validação `.md`/`.txt` UTF-8 <= 5 MiB, sanitização de path traversal e ordem estrita **S3 antes de SQS**), processado por worker `asyncio` (`rag_fiscal.worker`) com checagem prévia de `content_hash` SHA-256 (economizando chamadas de embedding em reentregas), retry controlado por `ApproximateReceiveCount` e encaminhamento para **DLQ**.
- **Busca Híbrida + Reranking CrossEncoder:** combina similaridade vetorial (`bge-m3:latest`, 1024 dims, índice **HNSW**) e busca lexical em português (`tsvector` + `ts_rank_cd`, índice **GIN**) via **Reciprocal Rank Fusion (`RRF`)**, puxando os **top-20** candidatos para reordenação neural com `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (carregamento lazy).
- **Orquestração Agêntica (`LangGraph`) + `@tool` / MCP:** fluxo `guardrail → retrieve → grade_context → [requery | tool_call | generate | refuse]`, bloqueio de *prompt injection*, re-query condicional limitado (`MAX_REQUERIES=1`), tools determinísticas (`calcular_retencoes_pj` e `consultar_codigo_tributario`) expostas via `@tool` e servidor `FastMCP` (`rag_fiscal.mcp_server`), e prompts versionados (`prompts/v1/` vs `prompts/v2/`).
- **Avaliação Automatizada (DeepEval + Ollama):** golden dataset de **18 casos** (12 fiscais, 4 canários — *Grupo Pato Dourado* e *Guindaste Zulaine* — e 2 de *abstention*) avaliados localmente com `qwen3:8b` como *LLM-as-judge* (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Abstention Accuracy`) e thresholds travados no `pytest`.
- **Observabilidade LLMOps (`Langfuse` self-hosted):** traces por execução (`rag-query`), spans individuais por nó do `LangGraph` (incluindo sub-spans `hybrid-retrieval` e `cross-encoder-rerank`), geração com contagem de tokens (`prompt_eval_count` / `eval_count`) e modo estritamente *fail-safe* quando desabilitado ou offline.

---

## Arquitetura

```text
[1. Ingestão Orientada a Eventos (LocalStack S3 + SQS/DLQ + Worker)]
POST /documents (FastAPI)
   ├── valida extensão (.md/.txt), UTF-8, tamanho <= 5 MiB e sanitiza filename
   ├── S3 PutObject (documents/<sha256[:12]>_<source>)
   └── SQS SendMessage (DocumentIngestEvent JSON)
           │
           ▼
Worker asyncio (python -m rag_fiscal.worker)
   ├── lê evento SQS (ApproximateReceiveCount) + baixa objeto do S3
   ├── se content_hash já existe em documents -> ack idempotente (sem chamar Ollama)
   ├── chunker + Ollama (bge-m3:latest) -> PostgreSQL (pgvector HNSW + tsvector GIN)
   └── ack (delete_message) só após commit; falhas -> retry ou DLQ estruturada

[2. Consulta Agêntica, Tools/MCP e Observabilidade (LangGraph + Langfuse)]
POST /query (FastAPI)
   └──► LangGraph (StateGraph + RagTraceManager fail-safe)
           ├── guardrail      (bloqueia prompt injection / perguntas inválidas)
           ├── retrieve       (hybrid_search_with_timings: top-20 RRF -> CrossEncoder)
           ├── grade_context  (verifica evidência mínima antes de gerar)
           ├── requery        (expansão condicional se contexto fraco, até MAX_REQUERIES=1)
           ├── tool_call      (@tool / MCP: calcular_retencoes_pj | consultar_codigo_tributario)
           └── generate/refuse (prompts/v2 com citações [arquivo#chunk] -> Ollama qwen3:8b)
                   │
                   ▼
             Langfuse UI (:3000) — spans por nó, latências e tokens (input/output)

[3. Evals Automatizados (DeepEval + Ollama local)]
evals/golden_dataset.json (18 casos) ──► rag_fiscal.evals / pytest -m evals
   └──► OllamaDeepEvalLLM (qwen3:8b, think=false, temperature=0.0, seed=42)
           └──► evals/results.json + docs/evals-results.md + EVAL_THRESHOLDS no pytest
```

---

## Stack Técnica (100% Local e Gratuita)

| Camada | Tecnologia | Porta / Endereço |
|---|---|---|
| **Linguagem & API** | Python 3.11 (`uv`), FastAPI, Uvicorn, Pydantic Settings | `:8000` (`http://localhost:8000/docs`) |
| **Orquestração & Tools** | LangGraph (`StateGraph`), `langchain-core` (`@tool`), `mcp` (`MCPServer`) | Stdio MCP (`rag_fiscal.mcp_server`) |
| **LLMs & Embeddings** | Ollama (`bge-m3:latest` 1024d · `qwen3:8b`) | `:11434` (`OLLAMA_BASE_URL`) |
| **Reranking Local** | `sentence-transformers` (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) | In-process (lazy load) |
| **Banco & Busca** | PostgreSQL 16 + `pgvector` (HNSW + GIN `tsvector` em português) | `:5433` (`rag-fiscal-postgres`) |
| **Nuvem AWS Local** | LocalStack 3.8 (`S3`, `SQS + DLQ`, `Secrets Manager`) | `:4566` (`rag-fiscal-localstack`) |
| **Observabilidade LLMOps** | Langfuse v2 + `postgres:16-alpine` (rede interna Docker) | `:3000` (`http://localhost:3000`) |
| **Evals & Qualidade** | `DeepEval` (`>=2.0.0`), `pytest`, `ruff`, `httpx` | CLI & `pytest -m evals` |

---

## Estrutura do Projeto

```text
rag-fiscal-agent/
├── data/docs/                      # 12 documentos (10 fiscais/tributários + 2 canários)
├── docker/localstack/init-aws.sh   # Bootstrap idempotente S3, SQS+DLQ e Secrets Manager (LF)
├── docs/
│   ├── rerank-benchmark.md         # Benchmark real RRF vs RRF top-20 + CrossEncoder
│   └── evals-results.md            # Comparativo real v1 vs v2 e thresholds calibrados
├── evals/
│   ├── golden_dataset.json         # 18 casos (12 fiscais, 4 canários, 2 abstention)
│   └── results.json                # Resultados detalhados da corrida DeepEval v1 vs v2
├── prompts/
│   ├── v1/{system,user}.md         # Prompt baseline
│   └── v2/{system,user}.md         # Prompt v2 (fidelidade estrita, citações e tools)
├── sql/init.sql                    # Extensão vector, tabelas e índices HNSW + GIN
├── src/rag_fiscal/
│   ├── api.py                      # FastAPI: GET /health, POST /documents, POST /query
│   ├── aws_clients.py              # Clientes boto3, ensure_localstack_resources() e Secrets Manager
│   ├── benchmark_rerank.py         # Benchmark p50/p95/Hit@4/MRR@4 de reranking
│   ├── chunker.py                  # Chunking com overlap preservando fronteiras de texto
│   ├── config.py                   # Settings consolidadas via .env (pydantic-settings)
│   ├── db.py                       # Conexão psycopg + pgvector, upsert idempotente e buscas
│   ├── evals.py                    # Runner comparativo DeepEval (v1 vs v2)
│   ├── evals_judge.py              # Adaptador OllamaDeepEvalLLM e helpers de abstention
│   ├── graph.py                    # StateGraph com re-query, tool_call e tracing por nó
│   ├── ingest.py                   # ingest_document_text() compartilhada + CLI em lote
│   ├── mcp_server.py               # Servidor MCP expondo as tools fiscais
│   ├── observability.py            # RagTraceManager / NullTraceManager (fail-safe Langfuse)
│   ├── ollama_client.py            # /api/embed e /api/chat (com captura de tokens)
│   ├── prompts.py                  # Loader de prompts versionados (prompts/v1, prompts/v2)
│   ├── reranker.py                 # CrossEncoderReranker (lazy) e rerank_hits()
│   ├── retrieval.py                # RRF + hybrid_search_with_timings()
│   ├── search.py                   # CLI rápida de busca híbrida
│   ├── tools.py                    # @tool calcular_retencoes_pj e consultar_codigo_tributario
│   └── worker.py                   # Worker asyncio SQS/S3/DLQ com retry e commit antes do ack
├── tests/                          # 46 testes unitários offline + suíte @pytest.mark.evals
├── docker-compose.yml              # Postgres (:5433), LocalStack (:4566) e Langfuse (:3000)
└── pyproject.toml                  # Dependências, marcadores pytest e regras ruff
```

---

## Como Rodar Localmente

### 1. Pré-requisitos e Infraestrutura

```powershell
# Clonar e configurar variáveis de ambiente
git clone https://github.com/vidottivmurilo/rag-fiscal-agent.git
cd rag-fiscal-agent
copy .env.example .env

# Garantir modelos no Ollama local
ollama pull bge-m3:latest
ollama pull qwen3:8b

# Subir PostgreSQL + pgvector (:5433), LocalStack (:4566) e Langfuse (:3000)
docker compose up -d --wait

# Instalar dependências Python 3.11 via uv
uv sync
```

### 2. Testes e Lint

```powershell
# Suíte unitária rápida e offline (46 testes; marcador `evals` desabilitado por padrão)
uv run pytest -v

# Linter
uv run ruff check src tests

# Suíte de Evals live com Ollama local (requer Postgres populado + Ollama ativo)
uv run pytest -m evals -v
```

### 3. Ingestão (CLI em lote ou Fluxo Assíncrono via S3 + SQS)

```powershell
# Opção A: Ingestão direta dos 12 documentos em data/docs/
uv run python -m rag_fiscal.ingest

# Opção B: Fluxo assíncrono via API + LocalStack S3/SQS + Worker
uv run uvicorn rag_fiscal.api:app --reload
# Em outro terminal: envie um .md/.txt via POST /documents e execute o worker:
uv run python -m rag_fiscal.worker --once
```

Exemplo de upload via `curl` (`POST /documents`):

```powershell
curl.exe -X POST http://localhost:8000/documents -F "file=@data/docs/01_cfop_venda_mercadorias.md"
```

### 4. Consultas, Tools/MCP, Benchmarks e Langfuse UI

```powershell
# Busca híbrida + CrossEncoder no terminal
uv run python -m rag_fiscal.search "Qual a diferença entre CFOP 5102 e 5405?"

# Consulta completa via FastAPI (Swagger em http://localhost:8000/docs)
curl.exe -X POST http://localhost:8000/query `
  -H "Content-Type: application/json" `
  -d "{\"question\": \"Calcule as retenções PJ para consultoria de R$ 10.000,00.\", \"top_k\": 4, \"prompt_version\": \"v2\"}"

# Servidor MCP standalone (stdio)
uv run python -m rag_fiscal.mcp_server

# Executar benchmarks reais (geram docs/rerank-benchmark.md, evals/results.json e docs/evals-results.md)
uv run python -m rag_fiscal.benchmark_rerank
uv run python -m rag_fiscal.evals --versions v1 v2
```

Para visualizar traces no **Langfuse UI**, defina no `.env`:

```env
LANGFUSE_ENABLED=true
LANGFUSE_HOST=http://localhost:3000
LANGFUSE_PUBLIC_KEY=pk-lf-rag-fiscal-local
LANGFUSE_SECRET_KEY=sk-lf-rag-fiscal-local
```

Acesse `http://localhost:3000` (credenciais locais de dev configuradas no `docker-compose.yml`: `admin@rag-fiscal.local` / `admin-local-123`).

---

## Métricas Reais Medidas

Todos os valores abaixo foram medidos diretamente contra a infraestrutura local (`PostgreSQL 16 + pgvector`, `Ollama bge-m3:latest` + `qwen3:8b` e `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`).

### Reranking Local (`docs/rerank-benchmark.md` — 12 queries, `candidate_pool=20`, `top_k=4`)

> Warm-up inicial (carga do modelo CrossEncoder): `104175.47 ms` (fora da janela de medição).

| Modo | p50 (ms) | p95 (ms) | Média (ms) | Hit@4 | MRR@4 |
|---|---:|---:|---:|---:|---:|
| `rrf_only` | 2230.57 | 2246.55 | 2227.24 | 1.0000 | 1.0000 |
| `rrf_cross_encoder` | 3438.67 | 3527.12 | 3426.83 | 1.0000 | 1.0000 |

- Custo isolado da etapa `CrossEncoder`: **p50 = `1198.32 ms`**, **p95 = `1271.36 ms`**.

### Evals Comparativos `v1` vs `v2` (`docs/evals-results.md` e `evals/results.json` — 18 casos)

| Versão | Faithfulness | Answer Relevancy | Context Precision | Abstention Acc | p50 (ms) | p95 (ms) | Sucesso |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1` | 0.8976 | 0.9812 | 0.9896 | 0.0000 | 30076.99 | 40244.40 | 18/18 |
| `v2` | 0.9250 | 0.9750 | 0.9896 | 1.0000 | 25738.75 | 30742.33 | 18/18 |

- **Thresholds calibrados no `pytest` (`EVAL_THRESHOLDS`):** `faithfulness >= 0.85`, `answer_relevancy >= 0.88`, `context_precision >= 0.90`, `abstention_accuracy >= 1.00`.
- **Ganho da `v2`:** `+0.0274` em `Faithfulness`, `100%` (`1.0000`) de `Abstention Accuracy`, média global superior (`0.9632` vs `0.9561`) e latência `p50` **14,4% menor** (`25738.75 ms` vs `30076.99 ms`).
- **Trade-off da `v2`:** `Answer Relevancy` caiu `-0.0062` (`0.9812` → `0.9750`), ainda acima do threshold de `0.88`; `Context Precision` ficou estável (`+0.0000`, `0.9896`).

---

## Roadmap (Dias 1 a 12)

- [x] **Dia 1:** Setup local com Ollama (`bge-m3` + `qwen3:8b`), PostgreSQL + `pgvector` (HNSW + `tsvector` GIN), chunking com overlap e ingestão idempotente.
- [x] **Dia 2:** LocalStack (`S3`, `SQS + DLQ`, `Secrets Manager`) no Docker Compose + endpoint `POST /documents` no FastAPI.
- [x] **Dia 3:** Worker Python assíncrono consumindo da SQS (com retry e DLQ), baixando do S3 e indexando no `pgvector`.
- [x] **Dia 4:** Busca Híbrida combinando similaridade vetorial (`<=>`) + busca lexical (`ts_rank_cd`) via Reciprocal Rank Fusion (`RRF`).
- [x] **Dia 5:** Reranking local com `CrossEncoder` sobre o top-20 do RRF e benchmark de latência (`p50`/`p95`).
- [x] **Dia 6:** Endpoint `POST /query` no FastAPI com geração via Ollama, citações das fontes e guardrail.
- [x] **Dia 7:** Orquestração em `LangGraph` (`StateGraph`) com guardrail, verificação de suficiência de contexto e rota de recusa.
- [x] **Dia 8:** Integração de tools fiscais via `@tool` / servidor `MCP`, re-query condicional e versionamento de prompts (`v1` vs `v2`).
- [x] **Dia 9:** Golden dataset de 18 casos e suíte de Evals (`DeepEval` com juiz Ollama local no `pytest`).
- [x] **Dia 10:** Benchmark comparativo real de prompts (`v1` vs `v2`), `docs/evals-results.md` e thresholds calibrados no `pytest`.
- [x] **Dia 11:** Observabilidade LLMOps com `Langfuse` self-hosted e traces por nó do `LangGraph`.
- [x] **Dia 12:** Polimento final do `README.md` com arquitetura completa, guia de execução e métricas reais medidas.
