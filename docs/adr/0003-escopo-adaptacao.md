# 0003 — Escopo da adaptação ao domínio

Status: aceito (2026-12-06)

## Contexto

Na versão anterior apenas o Qwen foi fine-tunado, o que dá vantagem ao modelo
que já havia vencido. Adaptar só o vencedor impede qualquer conclusão sobre o
efeito da adaptação por família.

## Decisão

Adaptar as três famílias: recognizer do PaddleOCR, TrOCR e Qwen (8B e 4B). No
Paddle, apenas o recognizer é treinado; o detector permanece zero-shot.

## Consequências

- A comparação "adaptado vs adaptado" passa a ser possível.
- O detector não é treinado porque o BRESSAY não fornece polígonos: seria
  necessário anotar manualmente 647 páginas de treino. Além disso, nos recortes
  de palavra e linha o detector deve ser contornado, não treinado.
- O detector entra apenas no experimento de página inteira.

## Alternativas descartadas

- Adaptar só o Qwen: mantém o viés da versão anterior.
- Anotar polígonos para treinar o detector: custo incompatível com o prazo e
  sem ganho esperado em páginas limpas e de alto contraste.

## Revisão (2026-12-14)

O fine-tuning do TrOCR saiu do escopo (ADR 0018). Adaptam-se PaddleOCR e Qwen;
o TrOCR permanece apenas como baseline zero-shot, e o Treino controlado passa a
ser descrito para as famílias adaptadas.
