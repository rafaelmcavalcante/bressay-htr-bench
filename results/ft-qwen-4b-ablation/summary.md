# Qwen3-VL 4B LoRA — ablação de visão (#15)

Dois checkpoints treinados com os mesmos 19.561 recortes de linha do split
`training`, seed 42, 2 épocas, batch 1 × grad accum 8 e o mesmo prompt mask. A
única diferença é o tratamento da visão:

- `freeze_vit`: ViT congelado, LoRA apenas no LLM;
- `lora_llm`: LoRA no LLM e ViT treinado por completo com `vit_lr = 1e-6`.

A avaliação usa as mesmas 1.000 linhas do zero-shot
(`results/zero-shot/samples.jsonl`), prompt `faithful`, resolução `default`.

## Treino

| run | épocas | época escolhida | val_cer | val_acc | GPU-h |
|---|---|---|---|---|---|
| `ft-qwen-4b-controlada-freeze_vit` | 2 | 2 | 0,2398 | 8,98% | 3,20 |
| `ft-qwen-4b-controlada-lora_llm` | 2 | 2 | 0,2423 | 8,98% | 3,88 |

A seleção usa acurácia de validação com CER como desempate. No `lora_llm`, a
época 1 teve o menor CER de validação (0,2309), mas a época 2 teve acurácia
maior (8,98% vs 8,20%) e foi a escolhida.

O `freeze_vit` foi retomado com `--resume` entre sessões do molab; a época 1
usou o cosseno de 1 época e a época 2 o cosseno de 2 épocas, reconstruído e
avançado até os passos concluídos. O `lora_llm` usou o mesmo esquema.

## Avaliação (1.000 linhas, split `test`)

| run | CER (IC95) | EM | EM@80 | WER | US$/1.000 páginas | J/imagem | p50 |
|---|---|---|---|---|---|---|---|
| `freeze_vit` | **0,2390** (0,2138–0,2652) | 8,91% | **65,37%** | 0,4085 | **138,50** | 83,07 | 0,510 s |
| `lora_llm` | 0,2441 (0,2179–0,2707) | 8,61% | 64,76% | 0,4102 | 148,04 | 86,43 | 0,546 s |
| zero-shot Qwen 4B (v2) | 0,516 (0,463–0,571) | 2,1% | 38,2% | — | 145,39 | 105,58 | 0,536 s |

## Decisão

`freeze_vit` é ~0,005 de CER melhor (~2% relativo) e ~7% mais barato; os
intervalos de confiança se sobrepõem. Não há evidência de que treinar o ViT
compense o custo extra, então **`freeze_vit` segue para o 8B**.

O fine-tuning reduz o CER de 0,516 para 0,239 (≈54% relativo) e sobe o EM@80 de
38,2% para 65,4% em relação ao zero-shot do mesmo modelo.

## Artefatos

- treino: `results/ft-qwen-4b-controlada-freeze_vit/` e
  `results/ft-qwen-4b-controlada-lora_llm/` (`manifest.json`,
  `history.jsonl`, `run.log`, `run.exit`, `checkpoint/best/best.json`);
- avaliação: `results/ft-qwen-4b-controlada-<vision>-eval-lines/`
  (`manifest.json`, `predictions.parquet`, `run.log`);
- métricas: `results/ft-qwen-4b-controlada-<vision>-eval-metrics/manifest.json`;
- pesos públicos:
  <https://huggingface.co/ramorca/qwen3-vl-4b-bressay-freeze_vit> e
  <https://huggingface.co/ramorca/qwen3-vl-4b-bressay-lora_llm>;
- checkpoints intermédios e persistência entre sessões:
  <https://huggingface.co/ramorca/qwen3-vl-4b-bressay-checkpoints> (privado).

## Reprodução

```bash
# treino (o run é retomável; use --force para começar do zero)
uv run htrbench train --config configs/treino/qwen_4b_lora.yaml \
  --index data/bressay-index.jsonl --root data/bressay \
  --output results/ft-qwen-4b-controlada-freeze_vit --device gpu \
  --vision freeze_vit --run-id ft-qwen-4b-controlada-freeze_vit \
  --weights-url https://huggingface.co/ramorca/qwen3-vl-4b-bressay-freeze_vit

# avaliação nas 1.000 linhas
uv run htrbench benchmark --model qwen --level lines --device gpu \
  --index data/bressay-index.jsonl --root data/bressay \
  --sample-file results/zero-shot/samples.jsonl \
  --checkpoint results/ft-qwen-4b-controlada-freeze_vit/export \
  --output results/ft-qwen-4b-controlada-freeze_vit-eval-lines \
  --cost-config configs/custo.yaml --prompt faithful --resolution default

# métricas agregadas
uv run htrbench metrics \
  --predictions results/ft-qwen-4b-controlada-freeze_vit-eval-lines/predictions.parquet \
  --output results/ft-qwen-4b-controlada-freeze_vit-eval-metrics
```
