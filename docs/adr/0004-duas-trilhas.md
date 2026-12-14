# 0004 — Duas trilhas de experimento

Status: aceito (2026-12-06)

## Contexto

As arquiteturas consomem granularidades diferentes: TrOCR e o recognizer do
Paddle só recebem recortes de linha; o Qwen recebe também parágrafo. Dar o mesmo
conjunto de parágrafos a todos compara arquitetura e dados ao mesmo tempo.

## Decisão

Duas trilhas explícitas:

- **Controlada**: as três famílias treinadas nos mesmos 30.000 recortes de linha,
  avaliadas nas mesmas 1.000 linhas. Sustenta afirmações do tipo "X é melhor que
  Y".
- **Melhor-esforço**: cada família com o máximo de dados que aceita, incluindo
  dados mistos para o Qwen. Sustenta a conclusão de custo-benefício.

O Qwen 8B faz as duas trilhas; o 4B, apenas a controlada, por orçamento de GPU.

## Consequências

- Toda tabela indica a trilha a que pertence.
- O nível parágrafo só aparece na trilha melhor-esforço (Qwen, Paddle-pipeline,
  TrOCR com segmentação) ou marcado como fora de distribuição.

## Alternativas descartadas

- Só melhor-esforço: confunde arquitetura com volume e tipo de dado.
- Só controlada: perde o uso real de cada família e enfraquece a curva de custo.

## Revisão (2026-12-14)

O fine-tuning do TrOCR saiu do escopo (ADR 0018): as trilhas adaptadas cobrem
PaddleOCR e Qwen, com o TrOCR apenas como baseline zero-shot. A trilha
controlada usa os 19.561 recortes de linha limpos do split `training`.
