from __future__ import annotations

from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError:
    from mcp.server.mcpserver import MCPServer as FastMCP

from rag_fiscal.tools import (
    calcular_retencoes_pj_impl,
    consultar_codigo_tributario_impl,
)

mcp = FastMCP("rag-fiscal-tools")


@mcp.tool()
def calcular_retencoes_pj(
    valor_bruto: float,
    tipo_servico: str = "profissional",
    optante_simples: bool = False,
) -> dict[str, Any]:
    """Calcula IRRF (DARF 1708), CSRF 4,65% (DARF 5952) e faixa de ISS (LC 116/2003)."""
    return calcular_retencoes_pj_impl(
        valor_bruto=valor_bruto,
        tipo_servico=tipo_servico,
        optante_simples=optante_simples,
    )


@mcp.tool()
def consultar_codigo_tributario(codigo: str) -> dict[str, Any]:
    """Consulta códigos CFOP, CSOSN, DARF e códigos internos do corpus fiscal."""
    return consultar_codigo_tributario_impl(codigo=codigo)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
