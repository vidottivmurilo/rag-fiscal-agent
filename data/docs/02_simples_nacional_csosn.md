# Simples Nacional - CSOSN e Segregação de Receitas no PGDAS-D

Empresas optantes pelo Simples Nacional (Lei Complementar 123/2006) utilizam o Código de Situação da Operação no Simples Nacional (CSOSN) no lugar do CST tradicional de ICMS nas NF-e.

## Principais códigos CSOSN
- **CSOSN 101**: Tributada pelo Simples Nacional com permissão de crédito de ICMS (usado quando o destinatário é contribuinte do Regime Normal e aproveitará o crédito).
- **CSOSN 102**: Tributada pelo Simples Nacional sem permissão de crédito. Padrão mais comum no varejo para consumidor final.
- **CSOSN 400**: Não tributada pelo Simples Nacional (ex.: remessa para conserto, devolução sem tributação).
- **CSOSN 500**: ICMS cobrado anteriormente por Substituição Tributária (substituído) ou por antecipação. Deve ser combinado com CFOP 5405 para evitar pagamento duplicado de ICMS dentro da guia DAS.

## Segregação no PGDAS-D
Na apuração mensal do PGDAS-D (vencimento no dia 20 do mês subsequente), receitas com CSOSN 500 devem ser segregadas como "Sujeitas à Substituição Tributária de ICMS", zerando a parcela do ICMS dentro da alíquota efetiva do Anexo I.
