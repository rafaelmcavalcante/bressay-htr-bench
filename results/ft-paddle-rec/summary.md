# Fine-tuning PaddleOCR — run `ft-paddle-rec`

Run da trilha controlada do #13: `PP-OCRv6_medium_rec` sobre os 19.561
recortes de linha limpos do split `training` do BRESSAY. O histórico completo
está em [`history.jsonl`](history.jsonl); a figura abaixo é gerada a partir
dele.

![Perda, CER e learning rate por época](history.png)

- 16 épocas (early stopping com paciência 5; 30 planejadas).
- Melhor época: **11**, com `val_cer=0,7956` e `val_accuracy=0,78%`.
- Época final: `train_loss=4,0947`, `val_loss=5,2350`, `val_cer=0,8000`.
- GPU-horas acumuladas: **0,0889** (`gpu_hours=0,0901` no manifest).
- `run.exit=0`; export em `export/` (publicado no
  [HF Hub](https://huggingface.co/ramorca/pp-ocrv6-medium-rec-bressay)).

## Histórico por época

| época | train_loss | val_loss | val_accuracy | val_cer | lr | s | GPU-h acum. |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.2893 | 6.9962 | 0.00% | 0.9146 | 0.0001000 | 24.8 | 0.0069 |
| 2 | 5.4450 | 5.3737 | 0.00% | 0.9095 | 0.0000997 | 17.7 | 0.0127 |
| 3 | 5.0541 | 5.2011 | 0.39% | 0.8965 | 0.0000989 | 17.8 | 0.0179 |
| 4 | 4.8088 | 5.2644 | 0.78% | 0.8729 | 0.0000976 | 17.8 | 0.0235 |
| 5 | 4.6580 | 5.2577 | 0.39% | 0.8996 | 0.0000957 | 17.4 | 0.0286 |
| 6 | 4.4625 | 5.5155 | 0.78% | 0.8420 | 0.0000933 | 17.6 | 0.0338 |
| 7 | 4.4946 | 5.5985 | 0.78% | 0.8198 | 0.0000905 | 17.8 | 0.0390 |
| 8 | 4.3370 | 5.4024 | 0.39% | 0.8283 | 0.0000872 | 17.6 | 0.0448 |
| 9 | 4.4078 | 5.4606 | 0.78% | 0.8051 | 0.0000835 | 18.0 | 0.0501 |
| 10 | 4.2654 | 5.6249 | 0.78% | 0.8071 | 0.0000794 | 17.6 | 0.0558 |
| 11 | 4.1933 | 5.7919 | 0.78% | **0.7956** | 0.0000750 | 18.0 | 0.0611 |
| 12 | 4.2241 | 5.2816 | 0.39% | 0.8240 | 0.0000703 | 17.8 | 0.0663 |
| 13 | 4.1206 | 5.3814 | 0.78% | 0.8177 | 0.0000655 | 17.6 | 0.0722 |
| 14 | 4.2247 | 5.5257 | 0.78% | 0.8242 | 0.0000604 | 17.6 | 0.0774 |
| 15 | 4.1443 | 5.3888 | 0.39% | 0.8344 | 0.0000552 | 17.8 | 0.0826 |
| 16 | 4.0947 | 5.2350 | 0.39% | 0.8000 | 0.0000500 | 17.7 | 0.0889 |

## Avaliação (1.000 linhas, engine `paddle`)

| run | CER | IC95 | EM | EM@80 | WER |
|---|---|---:|---:|---:|---:|
| fine-tuned | **0,801** | 0,788–0,813 | 0,4% | 2,8% | 0,978 |
| zero-shot | 0,984 | 0,976–0,990 | 0% | 0,9% | 0,996 |

Artefatos de avaliação em `results/ft-paddle-eval-lines/`,
`results/ft-paddle-eval-lines-bench/` e `results/ft-paddle-compare/`.
O manifest completo do treino está em [`manifest.json`](manifest.json).
