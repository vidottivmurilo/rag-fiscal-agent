# rag-fiscal-agent

Assistente inteligente baseado em **RAG Híbrido**, **LangGraph** e **Arquitetura Orientada a Eventos** para consulta a normas fiscais, tributárias, financeiras e procedimentos operacionais internos — rodando **100% localmente e sem custo de API**.

> Projeto prático desenvolvido para consolidar engenharia de IA aplicada em produção: busca híbrida, orquestração agêntica com guardrails, ingestão assíncrona em nuvem local, reranking, avaliação automatizada (Evals) e observabilidade (LLMOps).

---

## O que já está implementado e funcionando

- **Ingestão idempotente:** chunking com sobreposição preservando fronteiras de texto + hash SHA-256 + embeddings locais via **Ollama (`bge-m3:latest`, 1024 dims)** no **PostgreSQL 16 + `pgvector`**.
- **Busca Híbrida + RRF:** combina **busca vetorial** (`<=>` com índice **HNSW**) e **busca lexical em português** (`tsvector` + `ts_rank_cd` com índice **GIN**) usando **Reciprocal Rank Fusion (`RRF`)**.
- **Orquestração com LangGraph (`StateGraph`):** fluxo `guardrail → retrieve → grade_context → generate / refuse` com bloqueio de *prompt injection*, verificação de suficiência de contexto (evitando alucinações) e geração via **Ollama (`qwen3:8b`)** exigindo citações `[arquivo#chunk]`.
- **API FastAPI:** endpoints `GET /health` e `POST /query` retornando resposta, trilha de execução (`steps`), indicador de suficiência e fontes ranqueadas.
- **Qualidade:** suíte `pytest` (`10 passed`) cobrindo chunking, fusão RRF, grafo LangGraph e API + lint com `ruff`.

---

## Arquitetura

```text
[1. Ingestão Atual (CLI) -> Evolução p/ S3 + SQS/DLQ (LocalStack)]
data/docs/*.md ──► chunker ──► Ollama (bge-m3) ──► PostgreSQL (pgvector HNSW + tsvector GIN)

[2. Consulta & Orquestração Agêntica (Ativo hoje)]
POST /query (FastAPI)
   └──► LangGraph (StateGraph)
           ├── guardrail        (bloqueia entrada inválida / prompt injection)
           ├── retrieve         (Vetorial pgvector + Lexical tsvector + RRF)
           ├── grade_context    (valida evidência mínima antes de gerar)
           └── generate/refuse  (Ollama qwen3:8b com citações [arquivo#chunk] ou recusa segura)
```

---

## Stack Técnica (100% Local)

| Camada | Tecnologia |
|---|---|
| **Linguagem & API** | Python 3.11 (`uv`), FastAPI, Uvicorn, Pydantic Settings |
| **Orquestração** | LangGraph (`StateGraph` com roteamento condicional e guardrails) |
| **LLMs & Embeddings** | Ollama (`bge-m3:latest` para embeddings · `qwen3:8b` para geração) |
| **Banco & Busca** | PostgreSQL 16 + `pgvector` (índice HNSW + índice GIN `tsvector` em português) |
| **Testes & Qualidade** | `pytest`, `httpx`, `ruff` |
| **Próximas etapas** | LocalStack (`S3`, `SQS + DLQ`, `Secrets Manager`), `CrossEncoder`, `MCP`, `DeepEval`/`RAGAS`, `Langfuse` |

---

## Estrutura do Projeto

```text
rag-fiscal-agent/
├── data/docs/              # 12 documentos (normas fiscais/tributárias + canary docs fictícios)
├── sql/init.sql            # Extensão vector, tabelas documents/document_chunks, índices HNSW e GIN
├── src/rag_fiscal/
│   ├── config.py           # Configurações via .env (pydantic-settings)
│   ├── chunker.py          # Chunking com overlap preservando fronteiras de texto
│   ├── ollama_client.py    # Cliente HTTP para /api/embed e /api/chat no Ollama local
│   ├── db.py               # Conexão psycopg + pgvector, upsert idempotente, busca vetorial e lexical
│   ├── retrieval.py        # Fusão híbrida via Reciprocal Rank Fusion (RRF)
│   ├── graph.py            # StateGraph em LangGraph (guardrail, retrieve, grade_context, generate/refuse)
│   ├── api.py              # API FastAPI (GET /health, POST /query)
│   ├── ingest.py           # CLI de ingestão em lote
│   └── search.py           # CLI de busca híbrida para testes rápidos
├── tests/                  # Testes unitários (chunker, RRF, LangGraph e FastAPI)
├── docker-compose.yml      # PostgreSQL 16 + pgvector (porta 5433)
└── pyproject.toml          # Dependências e scripts gerenciados via uv
```

---

## Como Rodar Localmente

```powershell
# 1. Clonar e entrar no projeto
git clone https://github.com/vidottivmurilo/rag-fiscal-agent.git
cd rag-fiscal-agent
copy .env.example .env

# 2. Subir PostgreSQL + pgvector (porta 5433)
docker compose up -d

# 3. Instalar dependências (Python 3.11 via uv)
uv sync

# 4. Rodar testes e lint
uv run pytest -v
uv run ruff check src tests

# 5. Indexar documentos no pgvector (idempotente via SHA-256)
uv run python -m rag_fiscal.ingest

# 6. Testar busca híbrida (Vetorial + Lexical + RRF) no terminal
uv run python -m rag_fiscal.search "Qual a diferença entre CFOP 5102 e 5405 no Simples Nacional?"

# 7. Subir a API FastAPI (Swagger em http://localhost:8000/docs)
uv run uvicorn rag_fiscal.api:app --reload
```

---

## Roadmap

- [x] **Dia 1:** Setup local com Ollama (`bge-m3` + `qwen3:8b`), PostgreSQL + `pgvector` (HNSW + `tsvector` GIN), chunking com overlap e ingestão idempotente.
- [ ] **Dia 2:** LocalStack (S3, SQS + DLQ, Secrets Manager) no Docker Compose + endpoint `POST /documents` no FastAPI.
- [ ] **Dia 3:** Worker Python assíncrono consumindo da SQS (com retry e DLQ), baixando do S3 e indexando no `pgvector`.
- [x] **Dia 4:** Busca Híbrida combinando similaridade vetorial (`<=>`) + busca lexical (`ts_rank_cd`) via Reciprocal Rank Fusion (`RRF`).
- [ ] **Dia 5:** Reranking local com `CrossEncoder` sobre o top-20 do RRF e benchmark de latência (`p50`/`p95`).
- [x] **Dia 6:** Endpoint `POST /query` no FastAPI com geração via Ollama, citações das fontes e guardrail.
- [x] **Dia 7 (core):** Orquestração em `LangGraph` (`StateGraph`) com guardrail, verificação de suficiência de contexto e rota de recusa.
- [ ] **Dia 8:** Integração de tool estruturada via `@tool` / MCP e versionamento de prompts (`v1` vs `v2`).
- [ ] **Dia 9:** Golden dataset e configuração de Evals automatizados (`DeepEval` / `RAGAS` com Ollama local no `pytest`).
- [ ] **Dia 10:** Benchmark comparativo de prompts (`v1` vs `v2`) com métricas reais.
- [ ] **Dia 11:** Observabilidade LLMOps com `Langfuse` self-hosted.
- [ ] **Dia 12:** Polimento final e métricas consolidadas.
