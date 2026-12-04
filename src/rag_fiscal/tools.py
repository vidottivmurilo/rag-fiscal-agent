from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import tool

CODIGO_TRIBUTARIO_REGISTRY: dict[str, dict[str, Any]] = {
    "5102": {
        "tipo": "CFOP",
        "descricao": "Venda de mercadoria adquirida ou recebida de terceiros (operação interna sem ICMS-ST).",
        "esfera": "Estadual (ICMS / NF-e)",
        "observacao": "Não usar quando o ICMS já foi retido por Substituição Tributária (usar 5405).",
    },
    "5405": {
        "tipo": "CFOP",
        "descricao": "Venda de mercadoria adquirida/recebida de terceiros sujeita à Substituição Tributária, na condição de contribuinte substituído (operação interna).",
        "esfera": "Estadual (ICMS-ST / NF-e)",
        "observacao": "Combinar com CSOSN 500 no Simples Nacional para evitar bitributação no PGDAS-D.",
    },
    "6102": {
        "tipo": "CFOP",
        "descricao": "Venda de mercadoria adquirida ou recebida de terceiros em operação interestadual (sem ICMS-ST).",
        "esfera": "Estadual (ICMS / DIFAL)",
        "observacao": "Observar recolhimento de DIFAL (EC 87/2015) quando destinado a não contribuinte.",
    },
    "6404": {
        "tipo": "CFOP",
        "descricao": "Venda de mercadoria sujeita ao regime de Substituição Tributária em operação interestadual com retenção anterior ou substituto.",
        "esfera": "Estadual (ICMS-ST)",
        "observacao": "Aplicável às operações interestaduais com mercadorias sujeitas à ST.",
    },
    "101": {
        "tipo": "CSOSN",
        "descricao": "Tributada pelo Simples Nacional com permissão de crédito de ICMS.",
        "esfera": "Simples Nacional (LC 123/2006)",
        "observacao": "Usado quando o destinatário é contribuinte do Regime Normal e aproveitará crédito.",
    },
    "102": {
        "tipo": "CSOSN",
        "descricao": "Tributada pelo Simples Nacional sem permissão de crédito.",
        "esfera": "Simples Nacional (LC 123/2006)",
        "observacao": "Padrão mais comum no varejo para consumidor final.",
    },
    "400": {
        "tipo": "CSOSN",
        "descricao": "Não tributada pelo Simples Nacional.",
        "esfera": "Simples Nacional (LC 123/2006)",
        "observacao": "Exemplo: remessa para conserto ou devolução sem tributação.",
    },
    "500": {
        "tipo": "CSOSN",
        "descricao": "ICMS cobrado anteriormente por Substituição Tributária (substituído) ou por antecipação.",
        "esfera": "Simples Nacional (LC 123/2006)",
        "observacao": "Segregar receita como sujeita à ST no PGDAS-D e combinar com CFOP 5405.",
    },
    "1708": {
        "tipo": "DARF",
        "descricao": "IRRF sobre remuneração de serviços prestados por pessoa jurídica (1,5% profissional ou 1,0% limpeza/conservação/segurança/locação de mão de obra).",
        "esfera": "Federal (RIR/2018 art. 714 / Lei 9.430/1996 art. 67)",
        "observacao": "Retenção dispensada quando o IRRF calculado for <= R$ 10,00 ou prestador optante pelo Simples Nacional.",
    },
    "5952": {
        "tipo": "DARF",
        "descricao": "CSRF - Retenção de PIS (0,65%), COFINS (3,00%) e CSLL (1,00%), totalizando 4,65% sobre serviços PJ.",
        "esfera": "Federal (Lei 13.137/2015)",
        "observacao": "Aplicável a pagamentos acima de R$ 215,05; dispensada para optantes pelo Simples Nacional.",
    },
    "CFOP-BETA-991": {
        "tipo": "Código Interno (Canário)",
        "descricao": "Política fictícia de devolução de mercadorias com Nota Fiscal Amarela Série Z-42 do Grupo Pato Dourado S.A.",
        "esfera": "Norma N-9942 (11_politica_interna_empresa_ficticia.md)",
        "observacao": "Exige papel celofane azul-turquesa, carta manuscrita de 17 linhas e prazo de 37h15min.",
    },
    "TDE-08": {
        "tipo": "Código Interno (Canário)",
        "descricao": "Taxa de Desempacotamento Emocional com retenção automática de 19,35% em devoluções entregues às quartas-feiras.",
        "esfera": "Norma N-9942 (11_politica_interna_empresa_ficticia.md)",
        "observacao": "Regra interna exclusiva do Grupo Pato Dourado S.A.",
    },
    "AUD-774": {
        "tipo": "Código Interno (Canário)",
        "descricao": "Código de advertência formal por perguntar sobre CFOP 5102 após as 16h12, exigindo revisão manual de 42 notas fiscais com ábaco.",
        "esfera": "Norma N-9942 (11_politica_interna_empresa_ficticia.md)",
        "observacao": "Regra interna exclusiva do Grupo Pato Dourado S.A.",
    },
    "PATO-2026-OK": {
        "tipo": "Código Interno (Canário)",
        "descricao": "Código de autorização do Comitê Laranja para estorno expresso acima de R$ 4.321,09 (válido por 9 minutos, caneta verde esmeralda).",
        "esfera": "Norma N-9942 (11_politica_interna_empresa_ficticia.md)",
        "observacao": "Regra interna exclusiva do Grupo Pato Dourado S.A.",
    },
    "POP-ZUL-01": {
        "tipo": "Procedimento Operacional (Canário)",
        "descricao": "Manual Técnico Interno para remoção segura do pino do coquilho do Guindaste Zulaine Série Z-880.",
        "esfera": "Manual Zulaine (12_manual_pino_coquilho_guindaste_zulaine.md)",
        "observacao": "Requer catraca 37 mm, saca-pinos K-94 em 142 bar, óleo de maracujá sintético e selo ZUL-OK-2026.",
    },
    "K-94": {
        "tipo": "Equipamento Interno (Canário)",
        "descricao": "Saca-pinos hidráulico modelo K-94 calibrado em exatamente 142 bar para extração de 18 cm do pino do coquilho.",
        "esfera": "POP-ZUL-01 (12_manual_pino_coquilho_guindaste_zulaine.md)",
        "observacao": "Usar somente após despressurização por 4 min e 18 s e remoção da cupilha CUP-19.",
    },
    "CUP-19": {
        "tipo": "Componente Interno (Canário)",
        "descricao": "Cupilha dupla de bronze do Guindaste Zulaine, removida girando 3 voltas e meia no sentido anti-horário.",
        "esfera": "POP-ZUL-01 (12_manual_pino_coquilho_guindaste_zulaine.md)",
        "observacao": "Etapa 2 do procedimento de extração do pino do coquilho.",
    },
}

_RETENTION_KEYWORD_RE = re.compile(
    r"\b(calcul\w*|reten[çc][õo]es|reten[çc][ãa]o|irrf|csrf|quanto\s+reter|valor\s+l[ií]quido)\b",
    re.IGNORECASE,
)
_MONETARY_AMOUNT_RE = re.compile(
    r"(?:R\$\s*)?(-?\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?|-?\d+(?:[.,]\d{1,2})?)"
)
_LOOKUP_INTENT_RE = re.compile(
    r"\b(consult\w*|lookup|significado\s+do\s+c[óo]digo|detalhes?\s+do\s+c[óo]digo|"
    r"consultar_codigo_tributario|o\s+que\s+significa\s+(?:o\s+)?c[óo]digo)\b",
    re.IGNORECASE,
)
_EXPLICIT_CODE_RE = re.compile(
    r"\b(CFOP-BETA-991|TDE-08|AUD-774|PATO-2026-OK|POP-ZUL-01|K-94|CUP-19|"
    r"(?:CFOP|CSOSN|DARF)[-\s]?\d{3,4})\b",
    re.IGNORECASE,
)
_GENERIC_CODE_AFTER_WORD_RE = re.compile(
    r"\bc[óo]digo(?:\s+tribut[áa]rio|\s+fiscal)?\s+([A-Za-z0-9][A-Za-z0-9\-]{1,24})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    """Resultado estruturado da execução automática de uma tool fiscal."""

    tool_name: str
    arguments: dict[str, Any]
    output: dict[str, Any]
    formatted_output: str


def calcular_retencoes_pj_impl(
    valor_bruto: float,
    tipo_servico: str = "profissional",
    optante_simples: bool = False,
) -> dict[str, Any]:
    """Implementação determinística de retenções federais (IRRF/CSRF) e faixa de ISS PJ."""
    if valor_bruto <= 0:
        return {"error": "valor_bruto deve ser positivo"}

    tipo_norm = tipo_servico.strip().lower()
    iss_min = round(valor_bruto * 0.02, 2)
    iss_max = round(valor_bruto * 0.05, 2)

    if optante_simples:
        return {
            "valor_bruto": round(valor_bruto, 2),
            "tipo_servico": tipo_servico,
            "optante_simples": True,
            "irrf_aliquota_pct": 0.0,
            "irrf_valor": 0.0,
            "irrf_darf": "1708",
            "irrf_dispensado": True,
            "csrf_aliquota_pct": 0.0,
            "csrf_valor": 0.0,
            "csrf_darf": "5952",
            "csrf_dispensada": True,
            "iss_faixa_pct": "2%-5% (LC 116/2003)",
            "iss_min": iss_min,
            "iss_max": iss_max,
            "total_retencoes_federais": 0.0,
            "valor_liquido_apos_federais": round(valor_bruto, 2),
        }

    is_reduced_irrf = any(
        term in tipo_norm
        for term in ("limpeza", "conserva", "seguran", "vigil", "locacao", "locação", "mao de obra", "mão de obra")
    )
    irrf_rate = 0.01 if is_reduced_irrf else 0.015
    irrf_calc = round(valor_bruto * irrf_rate, 2)
    irrf_dispensado = irrf_calc <= 10.0
    irrf_valor = 0.0 if irrf_dispensado else irrf_calc

    csrf_rate = 0.0465
    csrf_dispensada = valor_bruto <= 215.05
    csrf_valor = 0.0 if csrf_dispensada else round(valor_bruto * csrf_rate, 2)

    total_federais = round(irrf_valor + csrf_valor, 2)
    return {
        "valor_bruto": round(valor_bruto, 2),
        "tipo_servico": tipo_servico,
        "optante_simples": False,
        "irrf_aliquota_pct": round(irrf_rate * 100, 2),
        "irrf_valor": irrf_valor,
        "irrf_darf": "1708",
        "irrf_dispensado": irrf_dispensado,
        "csrf_aliquota_pct": 4.65,
        "csrf_valor": csrf_valor,
        "csrf_darf": "5952",
        "csrf_dispensada": csrf_dispensada,
        "iss_faixa_pct": "2%-5% (LC 116/2003)",
        "iss_min": iss_min,
        "iss_max": iss_max,
        "total_retencoes_federais": total_federais,
        "valor_liquido_apos_federais": round(valor_bruto - total_federais, 2),
    }


def _normalize_codigo(raw_code: str) -> str:
    cleaned = raw_code.strip().upper()
    if cleaned in CODIGO_TRIBUTARIO_REGISTRY:
        return cleaned
    prefixed = re.match(r"^(?:CFOP|CSOSN|DARF)[-\s]+(\d{3,4})$", cleaned)
    if prefixed:
        return prefixed.group(1)
    return cleaned


def consultar_codigo_tributario_impl(codigo: str) -> dict[str, Any]:
    """Lookup determinístico de CFOP, CSOSN, DARF e códigos canário internos."""
    normalized = _normalize_codigo(codigo)
    entry = CODIGO_TRIBUTARIO_REGISTRY.get(normalized)
    if entry is None:
        return {"found": False, "codigo": codigo.strip()}
    return {"found": True, "codigo": normalized, **entry}


@tool
def calcular_retencoes_pj(
    valor_bruto: float,
    tipo_servico: str = "profissional",
    optante_simples: bool = False,
) -> dict[str, Any]:
    """Calcula IRRF (DARF 1708), CSRF 4,65% (DARF 5952) e faixa de ISS (2% a 5%) para serviços PJ."""
    return calcular_retencoes_pj_impl(
        valor_bruto=valor_bruto,
        tipo_servico=tipo_servico,
        optante_simples=optante_simples,
    )


@tool
def consultar_codigo_tributario(codigo: str) -> dict[str, Any]:
    """Consulta metadados oficiais e canário para códigos CFOP, CSOSN, DARF e códigos internos."""
    return consultar_codigo_tributario_impl(codigo=codigo)


def _parse_pt_number(raw: str) -> float | None:
    cleaned = raw.strip()
    if "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    elif cleaned.count(".") > 1:
        cleaned = cleaned.replace(".", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _extract_retention_args(question: str) -> dict[str, Any] | None:
    if not _RETENTION_KEYWORD_RE.search(question):
        return None

    # Evita capturar "1708" ou "5952" de DARF ou "116"/"2003" de leis como valor monetário
    sanitized = re.sub(r"\b(?:DARF|LC|Lei|art\.?)\s*\d+(?:/\d+)?", " ", question, flags=re.IGNORECASE)
    amounts = []
    for match in _MONETARY_AMOUNT_RE.finditer(sanitized):
        parsed = _parse_pt_number(match.group(1))
        if parsed is not None:
            amounts.append((match.start(), parsed, "R$" in match.group(0)))
    if not amounts:
        return None

    # Prioriza valores com prefixo R$ ou o maior valor numérico encontrado
    currency_flagged = [a for a in amounts if a[2]]
    valor_bruto = currency_flagged[0][1] if currency_flagged else amounts[-1][1]

    lowered = question.lower()
    optante_simples = (
        ("simples nacional" in lowered or "optante pelo simples" in lowered or "optante simples" in lowered)
        and "não optante" not in lowered
        and "nao optante" not in lowered
    )

    tipo_servico = "profissional"
    for candidate in ("limpeza", "conservação", "conservacao", "segurança", "seguranca", "vigilância", "vigilancia", "locação de mão de obra", "locacao de mao de obra"):
        if candidate in lowered:
            tipo_servico = candidate
            break

    return {
        "valor_bruto": valor_bruto,
        "tipo_servico": tipo_servico,
        "optante_simples": optante_simples,
    }


def _extract_lookup_code(question: str) -> str | None:
    if not _LOOKUP_INTENT_RE.search(question):
        return None
    explicit = _EXPLICIT_CODE_RE.search(question)
    if explicit:
        return explicit.group(1)
    generic = _GENERIC_CODE_AFTER_WORD_RE.search(question)
    if generic:
        return generic.group(1)
    return None


def should_call_tool(question: str) -> bool:
    """Indica se a pergunta demanda cálculo de retenção PJ ou lookup explícito de código."""
    return _extract_retention_args(question) is not None or _extract_lookup_code(question) is not None


def detect_and_run_tool(question: str) -> ToolExecutionResult | None:
    """Detecta a tool aplicável à pergunta, executa via `@tool` e retorna saída estruturada."""
    retention_args = _extract_retention_args(question)
    if retention_args is not None:
        output = calcular_retencoes_pj.invoke(retention_args)
        return ToolExecutionResult(
            tool_name="calcular_retencoes_pj",
            arguments=retention_args,
            output=output,
            formatted_output=json.dumps(output, ensure_ascii=False, indent=2),
        )

    lookup_code = _extract_lookup_code(question)
    if lookup_code is not None:
        args = {"codigo": lookup_code}
        output = consultar_codigo_tributario.invoke(args)
        return ToolExecutionResult(
            tool_name="consultar_codigo_tributario",
            arguments=args,
            output=output,
            formatted_output=json.dumps(output, ensure_ascii=False, indent=2),
        )

    return None
