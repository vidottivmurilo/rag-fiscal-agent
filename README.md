# rag-fiscal-agent

Assistente inteligente baseado em **RAG Híbrido**, **Arquitetura Orientada a Eventos** e **Agentes com LangGraph** para consulta a normas fiscais, tributárias, financeiras e procedimentos operacionais internos — rodando **100% localmente e sem custo de API**.

> Projeto prático desenvolvido em ciclos diários (12 dias) para consolidar engenharia de IA aplicada em produção: ingestão assíncrona em nuvem local, busca híbrida, reranking, orquestração agêntica, avaliação automatizada (Evals) e observabilidade (LLMOps).

---

## Arquitetura Alvo

```text
[1. Ingestão Orientada a Eventos]
POST /documents (FastAPI)
   ├──► S3 (LocalStack)  ── armazena documento bruto
   └──► SQS + DLQ (LocalStack)
           └──► Worker Python assíncrono
                   ├── lê arquivo do S3
                   ├── chunking com overlap
                   ├── gera embeddings locais (Ollama: bge-m3)
                   └── grava no PostgreSQL (pgvector HNSW + tsvector GIN)

[2. Consulta & Orquestração Agêntica]
POST /query (FastAPI)
   └──► LangGraph (StateGraph)
           ├── Guardrail de entrada
           ├── Busca Híbrida: Vetorial (<=>) + Lexical (BM25/tsvector) + Fusão RRF
           ├── Reranking local (CrossEncoder)
           ├── Avaliação de suficiência de contexto (re-query se necessário)
           ├── Tool Calling / MCP
           └── Geração com citações (Ollama: qwen3:8b)

[3. Qualidade & Observabilidade]
├── Evals automatizados no pytest (DeepEval / RAGAS com Ollama local)
└── Tracing distribuído por nó (Langfuse self-hosted via Docker Compose)
```

---

## Stack Técnica (100% Local)

| Camada | Tecnologia |
|---|---|
| **Linguagem & API** | Python 3.11 (`uv`), FastAPI, Uvicorn, Pydantic Settings |
| **LLMs & Embeddings** | Ollama (`bge-m3:latest` 1024 dims para embeddings · `qwen3:8b` para geração/evals) |
| **Banco & Busca** | PostgreSQL 16 + `pgvector` (índice HNSW + índice GIN `tsvector` em português) |
| **Cloud AWS Local** | LocalStack + `boto3` (S3, SQS + DLQ, Secrets Manager) — *em construção* |
| **Orquestração & Rerank** | LangGraph (`StateGraph`), MCP, `CrossEncoder` (`sentence-transformers`) — *em construção* |
| **Testes, Evals & LLMOps** | `pytest`, `ruff`, DeepEval / RAGAS, Langfuse self-hosted |

---

## Estrutura Atual

```text
rag-fiscal-agent/
├── data/docs/              # Documentos fiscais/financeiros + canary docs fictícios para auditoria de RAG
├── sql/init.sql            # Extensão vector, tabelas documents/document_chunks, índices HNSW e GIN
├── src/rag_fiscal/
│   ├── config.py           # Configurações via .env (pydantic-settings)
│   ├── chunker.py          # Chunking com overlap preservando fronteiras de texto
│   ├── ollama_client.py    # Cliente HTTP para /api/embed no Ollama local
│   ├── db.py               # Conexão psycopg + pgvector, upsert idempotente (SHA-256) e busca vetorial
│   ├── ingest.py           # Pipeline CLI de ingestão em lote
│   └── search.py           # CLI de busca semântica para testes rápidos
├── tests/test_chunker.py   # Testes unitários do chunker
├── docker-compose.yml      # PostgreSQL 16 + pgvector (porta 5433)
└── pyproject.toml          # Dependências e scripts gerenciados via uv
```

---

## Como Rodar Localmente (Estado Atual — Dia 1)

### Pré-requisitos
- Docker Desktop rodando
- [Ollama](https://ollama.com/) ativo na porta `11434` com o modelo de embedding baixado (`ollama pull bge-m3:latest`)
- [uv](https://docs.astral.sh/uv/) instalado

### Passo a passo

```powershell
# 1. Clonar e entrar no projeto
git clone https://github.com/vidottivmurilo/rag-fiscal-agent.git
cd rag-fiscal-agent

# 2. Criar .env a partir do exemplo
copy .env.example .env

# 3. Subir PostgreSQL + pgvector (porta 5433)
docker compose up -d

# 4. Criar virtualenv Python 3.11 e instalar dependências
uv sync

# 5. Rodar testes unitários e lint
uv run pytest
uv run ruff check src tests

# 6. Indexar documentos de data/docs/ no pgvector (idempotente via SHA-256)
uv run python -m rag_fiscal.ingest

# 7. Testar busca semântica
uv run python -m rag_fiscal.search "Qual a diferença entre CFOP 5102 e 5405 no Simples Nacional?"
```

---

## Roadmap de Construção (12 Dias)

- [x] **Dia 1:** Setup local com Ollama (`bge-m3` + `qwen3:8b`), PostgreSQL + `pgvector` (HNSW + `tsvector` GIN), chunking com overlap, ingestão idempotente e busca vetorial.
- [ ] **Dia 2:** LocalStack (S3, SQS + DLQ, Secrets Manager) no Docker Compose + endpoint `POST /documents` no FastAPI.
- [ ] **Dia 3:** Worker Python assíncrono consumindo da SQS (com retry e DLQ), baixando do S3 e indexando no `pgvector`.
- [ ] **Dia 4:** Busca Híbrida combinando similaridade vetorial (`<=>`) + busca lexical (`ts_rank_cd` / BM25) via Reciprocal Rank Fusion (`RRF`).
- [ ] **Dia 5:** Reranking local com `CrossEncoder` sobre o top-20 do RRF e benchmark de latência (`p50`/`p95`).
- [ ] **Dia 6:** Endpoint `POST /query` com geração via Ollama, citações das fontes e guardrail de recusa sem suporte no contexto.
- [ ] **Dia 7:** Orquestração em `LangGraph` (`StateGraph`) com guardrail, verificação de contexto e re-query condicional.
- [ ] **Dia 8:** Integração de tool estruturada via `@tool` / MCP e versionamento de prompts (`v1` vs `v2`).
- [ ] **Dia 9:** Golden dataset e configuração de Evals automatizados (`DeepEval` / `RAGAS` com Ollama local no `pytest`).
- [ ] **Dia 10:** Benchmark comparativo de prompts (`v1` vs `v2`) com métricas reais (`Faithfulness`, `Answer Relevancy`, `Context Precision`).
- [ ] **Dia 11:** Observabilidade LLMOps com `Langfuse` self-hosted rastreando cada nó do grafo.
- [ ] **Dia 12:** Polimento final, métricas consolidadas e documentação de arquitetura.
