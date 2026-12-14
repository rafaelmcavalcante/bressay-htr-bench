# 0017 — Mistura de níveis e seleção macro-CER no melhor-esforço do Qwen

Status: aceito (2026-12-13)

## Contexto

A trilha melhor-esforço (ADR 0004) do Qwen 8B treina com o máximo de dados que a
arquitetura aceita. Até o #16, o backend `qwen` só consumia recortes de linha: a
validação era de 256 linhas, a seleção do checkpoint usava a acurácia/CER planas
e o custo por página usava uma única contagem de recortes. Isso deixava de fora a
granularidade de parágrafo, que é justamente onde o VLM tem vantagem, e fazia
uma melhora em um nível mascarar uma piora em outro.

O split `training` do BRESSAY limpa tem 35.439 palavras, 19.561 linhas e apenas
2.735 parágrafos (2.733 após a remoção de labels vazios). Uma mistura de
**60.000** linhas não fecha sem repetir parágrafos; repetir em silêncio tornaria
a comparação com o controlada irreproduzível.

## Decisão

- **Mistura fixa de 60.000 linhas**, declarada em
  `configs/treino/qwen_8b_melhor_esforco.yaml`:

  | nível | linhas | share | únicos | repetição |
  |---|---:|---:|---:|---:|
  | palavras | 35.439 | 59,1% | 35.439 | 1× |
  | linhas | 19.561 | 32,6% | 19.561 | 1× |
  | parágrafos | 5.000 | 8,3% | 2.733 | 1,83× |
  | **total** | **60.000** | **100%** | | |

  O sampler faz **um sorteio** com seed 42 (seed por nível = seed + índice do
  nível), round-robin por página. A época só embaralha as 60.000 linhas; não há
  reamostragem por época.
- **Cópias explícitas, nunca rebalanceamento.** Se um nível tem menos amostras
  únicas que o pedido, o sampler repete até `max_repeat` cópias, gravadas na
  linha do manifesto (campo `copy`). Se ainda faltar, falha nomeando nível,
  pedido e únicos. Os 2.733 parágrafos limpos geram 2.267 cópias explícitas
  (`copy=2`), o que dá o fator efetivo de 1,83×.
- **Exclusão por página.** O sampler exclui páginas de qualquer split diferente
  de `training` e as páginas/ids de `--eval-samples`, não só `sample_id`.
- **Dehyphenation só em parágrafo.** `clean_label(..., paragraph=True)` remove o
  hífen seguido de quebra de linha antes da limpeza de artefatos. Palavra e
  linha mantêm o hífen no texto (a métrica é que decide o dehyphenation).
- **Validação mista e seleção macro-CER.** A validação é 256 palavras + 256
  linhas + 128 parágrafos. A geração usa os caps por nível (`MAX_NEW_TOKENS`:
  16/72/504) e o trainer calcula, por nível, perda, CER e acurácia. O checkpoint
  é escolhido por **`cer_macro`** (média com peso igual por nível, menor é
  melhor); empate é desempatado pela maior `accuracy_macro`. `history.jsonl`,
  `best.json` e o manifest registram `val_by_level`, `selection` e
  `selection_metric`.
- **Custo por nível no `crops_per_page`.** A avaliação de cada nível roda com
  `--crops-per-page` explícito: **412.2** palavras, **29.7** linhas e **4.19**
  parágrafos por página no test set. `configs/custo.yaml` mantém **446** como
  default legado; a tabela principal usa a contagem do nível e a coluna legada
  446 aparece só para a linha, com nota, porque 446 é o total de recortes por
  página (todos os níveis), não a contagem de linhas.
- **Sessão de 12 h com retomada.** O run melhor-esforço pode passar de uma
  sessão do molab. O checkpoint (`checkpoint/latest`, `optimizer.pt` e
  `latest.json`) é enviado ao repo privado a cada `save_steps`, e o run é
  retomado com `--resume` no meio da época, pelo `batch_in_epoch`, sem recomeçar
  a época e reconstruindo o scheduler para o orçamento total.

## Consequências

- O número de linha do melhor-esforço é comparável ao do controlada: as mesmas
  19.561 linhas entram uma vez, então a exposição de linha em 2 épocas (39.122)
  é idêntica. A diferença fica nas palavras e nos parágrafos.
- O custo do treino sobe para ~10,2 GPU-h centrais (faixa 9,5–13), medido no
  smoke de calibração; se passar de 13 GPU-h, reduz-se palavra, nunca linha ou
  parágrafo.
- O model card do export declara a mistura, a repetição de parágrafos e a
  validação por nível, preservando o prompt fiel `faithful`.
- A seleção macro-CER pode escolher uma época pior em um nível isolado; é
  intencional: a decisão olha os três níveis com o mesmo peso.

## Alternativas descartadas

- **Reamostrar por época ou rebalancear o nível curto:** quebra a
  reprodutibilidade do manifesto e mistura repetição de dados com escolha do
  sampler.
- **Selecionar pela acurácia/CER planas:** uma época que melhora palavras e piora
  parágrafos pode vencer por volume, escondendo a regressão que o experimento
  quer medir.
- **Usar 446 para todos os níveis:** 446 é o total de recortes por página; usá-lo
  como se fosse a contagem de parágrafos superestima o custo em ~100×.
- **Treinar 2 épocas numa única sessão:** o orçamento de GPU e a sessão de 12 h
  do molab não cabem juntos; a retomada é o caminho documentado.
