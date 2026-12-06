# 0008 — Pré-processamento como fator experimental

Status: aceito (2026-12-06)

## Contexto

O BRESSAY é composto de redações em papel pautado: as linhas horizontais
atravessam a escrita. Binarização, correção de inclinação e remoção de pauta
são candidatos óbvios, mas aplicá-los a todos os modelos ao mesmo tempo, sem
controle, transforma um ganho de acurácia em confundidor.

## Decisão

Fatorial com três variantes fixas: **sem**, **básico** (cinza + CLAHE + deskew
por Hough) e **completo** (básico + remoção de pauta + Sauvola), aplicadas
igualmente a todos os modelos. O resultado principal usa o mesmo input para
todos; uma seção secundária reporta o melhor pré-processamento por família.

## Consequências

- O custo do pré-processamento é medido e entra no protocolo de custo.
- A ablação roda na subamostra de 800, não nas 2.400.
- A hipótese de que a remoção de pauta ajuda o recognizer CTC mais do que o VLM
  fica testável.

## Alternativas descartadas

- Só no pipeline clássico: impede concluir que o VLM é robusto a ruído de papel.
- Pré-processamento escolhido a priori, sem ablação: nenhum número novo.
