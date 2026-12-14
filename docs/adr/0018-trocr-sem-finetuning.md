# 0018 — TrOCR permanece apenas zero-shot

Status: aceito (2026-12-14)

## Contexto

O ADR 0003 previa adaptar as três famílias: PaddleOCR, TrOCR e Qwen. O
fine-tuning do TrOCR (#14) nunca teve backend real executado; apenas o scaffold
de config, notebook e testes do harness foi criado. O orçamento de GPU e o foco
da análise de custo-benefício tornam a execução do #14 dispensável.

## Decisão

- O fine-tuning do TrOCR sai do escopo; o #14 é fechado como não planejado.
- O TrOCR permanece no trabalho apenas como baseline zero-shot v2, sem
  checkpoint ajustado.
- As famílias adaptadas passam a ser PaddleOCR (recognizer) e Qwen (4B e 8B).
- O `configs/treino/trocr.yaml` e o `notebooks/fine_tune_trocr.py` ficam como
  scaffold dormente, documentado como fora de escopo.

## Consequências

- A comparação "adaptado vs adaptado" cobre duas famílias; o TrOCR aparece nas
  tabelas zero-shot e como referência sem par adaptado.
- O #40 avalia só o Paddle adaptado em parágrafo; o #18 tem 9 células de
  pré-processamento (3 variantes × 3 checkpoints adaptados) e 6 de resolução.
- O #19 pode manter o TrOCR zero-shot no apêndice; o #20 não tem curva de
  treino do TrOCR.
- O artigo deve registrar a ausência de adaptação do TrOCR nas ameaças à
  validade.

## Alternativas descartadas

- Manter o fine-tuning do TrOCR: consome orçamento sem ser necessário para a
  pergunta de custo-benefício.
- Remover o TrOCR também do zero-shot: descarta uma baseline barata já
  executada no v2.
