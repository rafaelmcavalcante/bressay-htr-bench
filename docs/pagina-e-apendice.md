# Página inteira e apêndice do test set completo

Status: publicado (2026-12-14). Runs do #19 na RTX PRO 6000 Blackwell 96 GB
(molab), checkpoint adaptado do Paddle-rec exportado pelo #13
(`results/ft-paddle-rec/export`, sha256 `9b6e125f…`) e TrOCR **zero-shot**
(`microsoft/trocr-large-handwritten`, sem `weights`/`adaptation`).

O protocolo de normalização é o do [ADR 0016](adr/0016-normalizacao-bressay-e-ilegiveis.md):
referências que ficam vazias depois da limpeza saem da métrica principal e entram
em `discarded`; cada célula também é reportada no estrato `no_illegible`, que
remove as amostras cujo gabarito bruto contém `@@?@@`.

## Página inteira (199 páginas)

As 199 páginas do split `test` (`results/page-samples.jsonl`) foram transcritas
end-to-end pelo pipeline completo do PaddleOCR (detector + recognizer adaptado,
`mode=pipeline`, `engine=paddle`, sem recortes fornecidos) em
`results/page-paddle-adapted/`. O manifest registra `weights` e `adaptation`
coerentes com o treino do #13; o benchmark rejeita qualquer imagem que seja um
recorte pronto (`data/words/…`, `data/lines/…` ou `data/paragraphs/…`).

As métricas ficam em `results/page-paddle-adapted-metrics/` (nível `pages`,
de-hifenização de parágrafo do ADR 0016):

| estrato | avaliadas | EM | EM@80% (IC 95%) | CER (IC 95%) | WER | Levenshtein | Similaridade |
|---|---:|---:|---|---:|---:|---:|---:|
| `all` | 199 | 0,00% | 87,44% (82,41–91,96) | **0,1643** (0,1538–0,1748) | 0,5471 | 434,39 | 0,8697 |
| `no_illegible` | 164 | 0,00% | 93,29% (89,02–96,95) | 0,1511 (0,1412–0,1617) | 0,5258 | 396,03 | 0,8803 |

Amostras descartadas por referência vazia: **0** de 199.

Custo por página medido end-to-end em `results/page-paddle-adapted/manifest.json`
(um único processamento detector + recognizer por página, fator 1,0 imagem/página,
ignorando o `crops_per_page: 446` de linha):

| métrica por página | valor |
|---|---:|
| latência p50 | 0,6181 s |
| latência p95 | 0,9379 s |
| energia | 67,59 J |
| US$ (preço de referência US$ 2,19/GPU-h) | 0,000376 |
| US$ por 1.000 páginas | 0,3760 |

## Apêndice: test set completo (88.776 amostras)

O arquivo `results/test-set.jsonl` contém exatamente as 88.776 amostras do split
`test`: 82.026 palavras, 5.916 linhas e 834 parágrafos (199 páginas distintas).
Os seis runs ficam em `results/appendix-paddleocr-{words,lines,paragraphs}/`
(Paddle-rec adaptado, com `weights`/`adaptation` do #13) e
`results/appendix-trocr-{words,lines,paragraphs}/` (TrOCR **zero-shot** no
checkpoint explícito `microsoft/trocr-large-handwritten`, sem
`weights`/`adaptation`). Palavras e linhas usam o modelo isolado; parágrafos
usam o pipeline detector + modelo (Paddle adaptado ou TrOCR).

O agregado em `results/appendix/` (`manifest.json` e `summary.csv`, gerado por
`htrbench appendix aggregate`) registra os dois checkpoints, o modo de cada
célula e as métricas com IC 95% por cluster bootstrap na página:

| modelo | nível | modo | avaliadas | descartadas | EM | EM@80% | CER (IC 95%) | WER |
|---|---|---|---:|---:|---:|---:|---|---:|
| Paddle-rec adaptado | palavras | isolated | 81.346 | 680 | 4,56% | 20,67% | **0,7266** (0,7061–0,7461) | 0,9991 |
| Paddle-rec adaptado | linhas | isolated | 5.915 | 1 | 0,42% | 3,09% | **0,8021** (0,7936–0,8108) | 0,9755 |
| Paddle-rec adaptado | parágrafos | pipeline | 834 | 0 | 0,36% | 85,49% | **0,1657** (0,1545–0,1771) | 0,5524 |
| TrOCR zero-shot | palavras | isolated | 81.346 | 680 | 4,93% | 14,38% | **1,1011** (1,0634–1,1372) | 1,5814 |
| TrOCR zero-shot | linhas | isolated | 5.915 | 1 | 0,02% | 0,30% | **0,8772** (0,8624–0,8922) | 1,0102 |
| TrOCR zero-shot | parágrafos | pipeline | 834 | 0 | 0,00% | 0,36% | **0,8127** (0,8013–0,8247) | 0,9864 |

O estrato `no_illegible` repete a tabela para 81.346 palavras, 5.863 linhas e
789 parágrafos; `results/appendix/summary.csv` traz as duas linhas por
modelo/nível e os seis métricas com IC.

### Subamostra de 2.400 × test set completo

`results/appendix/manifest.json` compara, para cada modelo × nível × métrica
(36 células), a estimativa da subamostra principal de 2.400 amostras
(`results/zero-shot/samples.jsonl`, subconjunto do test set) com a estimativa do
test set completo e o IC 95% do conjunto completo. Em **32 de 36** células a
estimativa da subamostra cai dentro do IC do test set completo. As 4 exceções
são diferenças pequenas e de métricas sensíveis a cauda/empates:

| modelo | nível | métrica | completo (IC 95%) | subamostra | diferença |
|---|---|---|---:|---:|---:|
| Paddle-rec adaptado | palavras | WER | 0,9991 (0,9881–1,0097) | 0,9879 | −0,0112 |
| Paddle-rec adaptado | linhas | WER | 0,9755 (0,9731–0,9782) | 0,9785 | +0,0029 |
| TrOCR zero-shot | linhas | EM@80% | 0,0030 (0,0017–0,0046) | 0,0010 | −0,0020 |
| TrOCR zero-shot | linhas | WER | 1,0102 (1,0065–1,0141) | 1,0158 | +0,0056 |

A conclusão é que a subamostra de 2.400 representa o test set completo dentro da
variabilidade de cluster bootstrap; as pequenas divergências de WER/EM@80% em
linhas refletem a cauda estreita do IC em 5.915 linhas e a contagem de erros de
edição em amostras raras, não uma regra de pontuação diferente. O campo
`subsample_discussion` do manifest registra a comparação.

### Custo end-to-end × custo derivado por recorte

`cost_comparison` no manifest compara o custo por página do experimento
end-to-end (uma execução detector + recognizer sobre a página inteira) com o
custo derivado do reconhecedor adaptado nos recortes do dataset, multiplicado
pela contagem média de recortes por página (`contagem do nível / 199 páginas`):

| origem | recortes/página | s/recorte (p50) | s/página | US$/página | razão vs end-to-end |
|---|---:|---:|---:|---:|---:|
| end-to-end (página inteira) | 1 | 0,6181 | 0,6181 | 0,000376 | 1,00× |
| derivado — parágrafos (pipeline) | 4,19 | 0,1528 | 0,6403 | 0,000389 | 1,04× |
| derivado — palavras (rec. isolado) | 412,19 | 0,0048 | 1,9845 | 0,001207 | 3,21× |
| derivado — linhas (rec. isolado) | 29,73 | 0,0048 | 0,1438 | 0,000087 | 0,23× |

A divergência é explicada no manifest e decorre de três fatores: (1) no
end-to-end o **detector** roda uma vez por página inteira e o recognizer só
recebe as linhas segmentadas, enquanto no derivado de parágrafos o detector é
pago uma vez por parágrafo e no derivado de palavra/linha ele nem entra (por isso
o derivado de linhas é ~4× mais barato e ignora o custo de detecção/segmentação);
(2) os recortes do dataset têm padding e segmentação próprios, diferentes da
segmentação do detector na página; (3) no derivado de palavras cada recorte de
palavra paga o overhead fixo do recognizer 412 vezes por página. O caminho
end-to-end fica próximo do derivado de parágrafos (1,04×) e é mais barato que o
derivado de palavras, coerente com o protocolo de custo do ADR 0007.

## Reprodutibilidade

- Amostras: `results/page-samples.jsonl` (199 páginas) e `results/test-set.jsonl`
  (88.776 amostras), derivados do índice do dataset (`seed=42`).
- Runs: `results/page-paddle-adapted/`, `results/page-paddle-adapted-metrics/`,
  `results/appendix-paddleocr-*/` e `results/appendix-trocr-*/`, todos com
  `manifest.json`, `predictions.parquet` e `run.log`.
- Agregado: `results/appendix/manifest.json` e `results/appendix/summary.csv`
  produzidos por `htrbench appendix aggregate` (ver
  `src/htrbench/appendix.py`).
- Testes de auditoria: `tests/test_appendix_artifacts.py` roda em `make check` e
  falha se uma amostra/página faltar, se o TrOCR aparecer com checkpoint adaptado
  ou `weights`/`adaptation`, ou se o manifest não registrar os checkpoints e a
  explicação de custo.
