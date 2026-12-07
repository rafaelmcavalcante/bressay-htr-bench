# 0009 — Resolução como eixo de inferência

Status: aceito (2026-12-06)

## Contexto

A documentação oficial de treino do Qwen3-VL afirma que a resolução de entrada
(`max_pixels`/`min_pixels`) é crítica para o desempenho e precisa ser ajustada
por tarefa. No setup anterior os valores padrão do processador foram usados sem
verificação. A resolução move acurácia e latência na mesma direção, o que a
torna o eixo de trade-off mais informativo do trabalho.

## Decisão

Avaliar três níveis de resolução (0,25×, 1× e 4× da **área nativa de cada
imagem**) **apenas na inferência**, nos modelos Qwen 4B FT e 8B FT. O alvo de
área é limitado ao piso global de 1.024 px e ao teto de 16.777.216 px. Não há
retreino em resolução maior nesta rodada.

## Revisão

A decisão original escalava a área a partir do `max_pixels` padrão de 16 MP.
A verificação com o processador real mostrou que esses níveis fixos eram
inertes no BRESSAY: as imagens têm entre ~9 mil e ~0,32 M px e o processador
não faz upscale acima do tamanho nativo. Por isso os níveis passaram a
multiplicar a área nativa de cada imagem, com piso de 1.024 px e teto de
16.777.216 px, e a imagem é redimensionada antes de chegar ao processador.
A base da verificação foram as contagens de tokens do processador real nos
níveis baixo/médio/alto: linha 5/15/30, parágrafo 16/68/306 e página
81/306/1224.


## Consequências

- Rende a figura central de trade-off acurácia × custo.
- O nível de resolução usado nos demais experimentos é declarado em cada
  manifest.
- Retreinar na melhor resolução fica como trabalho futuro.

## Alternativas descartadas

- Ignorar o parâmetro: deixa o modelo possivelmente subalimentado e o custo
  sem controle.
- Retreinar em cada resolução: 6 treinos extras, inviável em uma semana.
