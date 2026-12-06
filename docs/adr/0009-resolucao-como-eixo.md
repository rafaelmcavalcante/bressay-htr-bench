# 0009 — Resolução como eixo de inferência

Status: aceito (2026-12-06)

## Contexto

A documentação oficial de treino do Qwen3-VL afirma que a resolução de entrada
(`max_pixels`/`min_pixels`) é crítica para o desempenho e precisa ser ajustada
por tarefa. No setup anterior os valores padrão do processador foram usados sem
verificação. A resolução move acurácia e latência na mesma direção, o que a
torna o eixo de trade-off mais informativo do trabalho.

## Decisão

Avaliar três níveis de `max_pixels` (0,25×, 1× e 4× da área padrão) **apenas na
inferência**, nos modelos Qwen 4B FT e 8B FT. Não há retreino em resolução
maior nesta rodada.

## Consequências

- Rende a figura central de trade-off acurácia × custo.
- O nível de resolução usado nos demais experimentos é declarado em cada
  manifest.
- Retreinar na melhor resolução fica como trabalho futuro.

## Alternativas descartadas

- Ignorar o parâmetro: deixa o modelo possivelmente subalimentado e o custo
  sem controle.
- Retreinar em cada resolução: 6 treinos extras, inviável em uma semana.
