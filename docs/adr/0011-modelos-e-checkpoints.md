# 0011 — Modelos e checkpoints

Status: aceito (2026-12-06)

## Contexto

É preciso fixar os checkpoints para que a curva de custo tenha pontos
comparáveis e o texto não mude de modelo entre tabelas.

## Decisão

| Família | Checkpoint | Papel |
|---|---|---|
| Pipeline | `PP-OCRv6_medium_rec` (+ det zero-shot) | ponto barato, treinável |
| Linha | `microsoft/trocr-large-handwritten` | ponto clássico pequeno |
| VLM | `Qwen/Qwen3-VL-8B-Instruct` | teto de acurácia |
| VLM | `Qwen/Qwen3-VL-4B-Instruct` | ponto de custo intermediário |

Não serão incluídos: PP-OCRv6 tiny/small (sem ganho informativo na curva),
`trocr-base-handwritten` (ponto redundante), modelos 30B/235B (custo fora de
alcance).

## Consequências

- Quatro pontos de modelo, oito configurações (zero-shot + adaptado).
- O 4B existe para desenhar a curva, não para buscar acurácia máxima.
- Trocar um checkpoint depois invalida as comparações já feitas.

## Alternativas descartadas

- Um único VLM: sem curva, a tese de custo-benefício fica sem evidência.
- Incluir toda a família PP-OCRv6: mais runs, mesma conclusão.
