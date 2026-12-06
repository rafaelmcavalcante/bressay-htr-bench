# 0001 — Eixo de custo-benefício

Status: aceito (2026-12-06)

## Contexto

A versão anterior comparava acurácia (EM, CER, WER) e relatava latência e
throughput como apêndice. O resultado era um ranking sem contribuição
metodológica: "o VLM ganha", esperado para um modelo 200× maior.

## Decisão

A pergunta central passa a ser custo-benefício: qual abordagem entrega mais
acurácia por unidade de custo (tempo, energia, US$ por 1.000 páginas, treino
amortizado), antes e depois de adaptação ao domínio. Métricas de acurácia
continuam reportadas separadamente e por nível; o custo é tratado como métrica
de primeira classe, não como nota de rodapé.

## Consequências

- O protocolo de custo precisa ser medido com o mesmo rigor da acurácia.
- Modelos de portes diferentes (4B e 8B) passam a ser necessários para existir
  curva, não só um ponto.
- Resultados inesperados (modelo pequeno adaptado vencendo o grande em
  custo-benefício) são resultados, não erros.

## Alternativas descartadas

- Ranking de acurácia pura: não sustenta uma contribuição.
- Só eficiência computacional (latência/VRAM): não responde "vale a pena
  adaptar?".
