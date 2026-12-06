# 0005 — Amostragem de avaliação e cluster bootstrap

Status: aceito (2026-12-06)

## Contexto

A versão anterior avaliou 500 amostras (das quais 498 válidas), com uma seed e
sem intervalo de confiança. Diferenças de 2 a 3 pontos percentuais entre
modelos não eram distinguíveis de ruído. Além disso, 1.000 palavras sorteadas
independentemente incluiriam dezenas de recortes da mesma página, com o mesmo
escritor.

## Decisão

- Avaliação principal: 1.000 palavras, 1.000 linhas e 400 parágrafos (2.400
  amostras), sorteadas **por página**, estratificadas, `seed=42`.
- Ablações (pré-processamento e resolução): subamostra estratificada de 800.
- Custo end-to-end: as 199 páginas de teste.
- Apêndice: test set completo (88.776 amostras) para Paddle-rec e TrOCR, que são
  baratos.
- IC 95% por **cluster bootstrap na página**; comparações por bootstrap pareado.

## Consequências

- O IC fica mais largo do que um bootstrap ingênuo, e isso é correto.
- Afirmações de superioridade exigem IC ou teste pareado.
- O apêndice demonstra que a subamostra é representativa sem pagar o custo de
  rodar os VLMs no test set completo.

## Alternativas descartadas

- Manter 500 amostras: não sustenta comparação entre modelos próximos.
- Test set completo para todos: 32 h de GPU só para o Qwen 8B zero-shot.
