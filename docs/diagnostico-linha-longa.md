# Diagnóstico do colapso de linha longa do PaddleOCR

Status: concluído em 2026-12-08 (issue #48). Evidência:
`results/paddle-long-lines/report.json` e `results/paddle-long-lines/report.md`.

## Pergunta

O colapso de linha longa do recognizer do Paddle — linhas de 120–160
caracteres com predição mediana de poucos caracteres — é causado pela largura
fixa de 320 px? Uma largura maior deve entrar no protocolo?

## Método

- 50 linhas do split `test`, com referência de pelo menos 120 caracteres,
  sorteadas com `seed=42` (o split tem 408 linhas nessa faixa).
- Faixas de comprimento da referência: 120–139 (41 amostras), 140–159 (8) e
  160+ (1).
- Larguras comparadas: `320`, `640`, `1280` e `dynamic`. A largura dinâmica é
  `48 × largura/altura` da imagem, arredondada para o próximo múltiplo de 32 e
  limitada a 320–1280.
- A imagem é redimensionada para altura 48 e para a largura alvo, com padding
  à direita quando a largura natural é menor (mesma semântica do
  `RecResizeImg` do Paddle).
- Engine `transformers`, checkpoint `PP-OCRv6_medium_rec`, CPU (sem GPU
  disponível), ambiente isolado do Paddle. Nenhum run v1 foi alterado.
- Commit da evidência: `90cc308`.

Reprodução:

```bash
.venv-paddle/bin/python -m htrbench paddle-long-lines \
  --index data/bressay-index.jsonl \
  --root data/bressay \
  --output results/paddle-long-lines \
  --samples 50 \
  --device cpu
```

## Resultados

CER mediana e razão `len(predito)/len(referência)` mediana, por faixa:

| Largura | Faixa | n | CER mediana | Razão mediana |
| --- | --- | ---: | ---: | ---: |
| 320 | 120–139 | 41 | 1.000 | 0.000 |
| 320 | 140–159 | 8 | 1.000 | 0.000 |
| 320 | 160+ | 1 | 1.000 | 0.000 |
| 640 | 120–139 | 41 | 1.000 | 0.000 |
| 640 | 140–159 | 8 | 1.000 | 0.000 |
| 640 | 160+ | 1 | 1.000 | 0.006 |
| 1280 | 120–139 | 41 | 0.976 | 0.031 |
| 1280 | 140–159 | 8 | 0.860 | 0.133 |
| 1280 | 160+ | 1 | 0.953 | 0.040 |
| dynamic | 120–139 | 41 | 0.992 | 0.016 |
| dynamic | 140–159 | 8 | 0.980 | 0.021 |
| dynamic | 160+ | 1 | 0.993 | 0.006 |

Agregado das 50 linhas:

| Largura | CER mediana | CER média | Razão mediana | Predições não vazias | CER ≤ 0,8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 320 | 1.000 | 1.000 | 0.000 | 9 | 0 |
| 640 | 1.000 | 1.000 | 0.000 | 15 | 0 |
| 1280 | 0.965 | 0.882 | 0.038 | 43 | 10 |
| dynamic | 0.991 | 0.958 | 0.016 | 43 | 3 |

## Leitura

- `320` e `640` reproduzem o colapso: CER mediana 1,0 e razão mediana 0,0. Na
  prática, o recognizer devolve strings vazias ou um punhado de caracteres.
- `1280` é a melhor largura testada: 43 das 50 linhas geram alguma predição e
  10 têm CER ≤ 0,8. Ainda assim, a mediana é CER 0,965 e razão 0,038 — a
  predição típica tem ~4% do comprimento da referência, longe de ser
  utilizável.
- A largura dinâmica fica próxima de `1280`, mas pior (CER mediana 0,991):
  quando a largura natural é menor que 1280, o modelo precisa do padding para
  manter o alvo; a largura derivada da imagem não compensa.
- A causa não é só a largura: os recortes de linha do BRESSAY têm 17–25 px de
  altura e chegam ao recognizer com baixa resolução. Mesmo em 1280 o sinal não
  se recupera. Aumentar a largura sem aumentar a resolução efetiva não resolve.

## Decisão

**Não adotar a largura maior no protocolo.** O protocolo continua com
`input_shape = [3, 48, 320]` (manifest e `configs/treino/paddle_rec.yaml`
alinhados) e a limitação de linha longa fica registrada. `1280` melhora os
números, mas não o suficiente para justificar mudar a resolução de treino,
retreinar (#13/#39) e quebrar a comparabilidade dos runs v1. A largura deve ser
revisitada junto do fine-tuning, quando houver um checkpoint treinado na
largura nova.

O `benchmark` agora grava o `input_shape` usado no manifest (topo e `config`),
e um teste de consistência falha se a receita de treino divergir do padrão de
inferência.

## Legenda da tabela (texto para o artigo)

> Tabela — Desempenho do recognizer do PaddleOCR por largura de entrada em
> linhas longas (≥ 120 caracteres). Linhas acima de 120 caracteres são uma
> **limitação conhecida** do reconhecedor zero-shot: mesmo a maior largura
> testada (1280) mantém CER mediana de 0,965 e razão predição/referência de
> 0,038. Os valores dessa faixa não sustentam afirmações de acurácia e são
> reportados apenas como diagnóstico; os totais do artigo excluem esse bucket.

## Evidência

- `results/paddle-long-lines/report.json` — 50 entradas auditáveis por largura,
  com referência, predição, CER, razão e `input_shape`.
- `results/paddle-long-lines/report.md` — tabela gerada pelo harness.
- `.scratch/verify/48/` — log da execução, versões do ambiente e hardware.

## Follow-ups

- #13/#39: reavaliar `48×1280` no fine-tuning do recognizer, com receita e
  manifesto próprios.
- #40: o pipeline de parágrafo não herda esse limite de largura; confirmar que
  a segmentação em linhas curtas evita o bucket de 120+ caracteres.
