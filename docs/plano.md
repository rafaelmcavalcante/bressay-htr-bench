# Plano de pesquisa e execução — HTR no BRESSAY

Status: aprovado em 2026-12-06. Versão de revisão do artigo: 2026-12-11. Prazo final: fevereiro de 2027.
Registro das decisões: `docs/adr/`. Glossário: `CONTEXT.md`.

## 1. Pergunta e contribuição

Comparar abordagens de HTR offline em português brasileiro no BRESSAY quanto a
**custo-benefício** — acurácia por unidade de custo (tempo, energia, US$ por
1.000 páginas, incluindo treino amortizado) — antes e depois de **adaptação ao
domínio**, sob um protocolo controlado.

Contribuições esperadas:

1. Comparação controlada das famílias adaptadas (pipeline clássico det+rec e VLM)
   com a mesma supervisão, e do encoder-decoder de linha como baseline zero-shot,
   nas mesmas imagens de avaliação.
2. Efeito da adaptação ao domínio por família adaptada (PaddleOCR e Qwen), com
   intervalos de confiança; o TrOCR entra como baseline zero-shot.
3. Curva de trade-off acurácia × custo, incluindo custo de treino e energia.
4. Efeito do pré-processamento e da resolução de imagem como fatores experimentais.

## 2. Decisões (resumo)

| # | Decisão | ADR |
|---|---|---|
| 1 | Eixo de custo-benefício, não leaderboard puro | 0001 |
| 2 | Artigo IEEE, até 20 páginas, sem monografia | 0002 |
| 3 | Adaptação de Qwen e Paddle-rec; TrOCR apenas zero-shot; só o recognizer do Paddle | 0003, 0018 |
| 4 | Duas trilhas: controlada e melhor-esforço | 0004 |
| 5 | 2.400 amostras estratificadas por página; cluster bootstrap | 0005 |
| 6 | Métricas renomeadas: EM e EM@80% | 0006 |
| 7 | Custo por página com energia e US$; treino amortizado | 0007 |
| 8 | Pré-processamento em 3 variantes, mesmo input como principal | 0008 |
| 9 | Resolução (`max_pixels`) como eixo de inferência | 0009 |
| 10 | Granularidade respeitada por arquitetura, N/A explícito | 0010 |
| 11 | Modelos e checkpoints fixados | 0011 |
| 12 | uv + CLI, marimo para análise, molab como GPU efêmera | 0012 |
| 13 | Repositório, artefatos e licença do dataset | 0013 |

## 3. Dados

BRESSAY (Neto et al., ICDAR 2024). Uso não comercial e ensino; citação obrigatória.
Divisão de páginas: 647 treino / 154 validação / 199 teste.

`make data` baixa da fonte oficial e valida o SHA-256 registrado em
`configs/dataset.yaml`. Nenhuma cópia pública do dataset é redistribuída.

Amostras de avaliação (sorteio por página, `seed=42`, estratificado):

| Uso | Palavras | Linhas | Parágrafos | Páginas |
|---|---|---|---|---|
| Avaliação principal | 1.000 | 1.000 | 400 | — |
| Ablação (pré-processamento, resolução) | 333 | 333 | 134 | — |
| Custo end-to-end | — | — | — | 199 |
| Apêndice (test set completo) | 82.026 | 5.916 | 834 | 199 |

## 4. Modelos

| Família | Modelo | Entrada nativa | Adaptação |
|---|---|---|---|
| Pipeline clássico | PP-OCRv6_medium_rec (+ det zero-shot para página) | palavra/linha | fine-tuning do recognizer |
| Encoder-decoder de linha | `microsoft/trocr-large-handwritten` | linha | zero-shot (sem adaptação) |
| VLM | `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen3-VL-4B-Instruct` | palavra/linha/parágrafo | LoRA |

Treino controlado: os mesmos 19.561 recortes de linha limpos do split `training`
para as famílias adaptadas (Paddle-rec e Qwen). O TrOCR fica fora da adaptação
(ADR 0018) e permanece apenas como baseline zero-shot.
Melhor-esforço: cada família adaptada com o máximo de dados que a arquitetura
aceita (Qwen com dados mistos; Qwen 8B apenas, por orçamento de GPU).

A receita de fine-tuning do Paddle-rec, com valores e fontes, está em
[`treino.md`](treino.md); o scaffold do TrOCR fica registrado como fora de
escopo em [`treino.md`](treino.md) e no ADR 0018. Os configs versionados ficam
em `configs/treino/`.

## 5. Experimentos

| Run | Treino | Avaliação | GPU-h (est.) |
|---|---|---|---|
| zero-shot ×4 | — | 2.400 | 2–3 |
| Paddle-rec FT | 19,6 k linhas | 2.400 | 1–2 |
| Qwen 4B FT (controlada) | 19,6 k linhas | 2.400 | 1–2 |
| Qwen 4B FT + LoRA na visão | 19,6 k linhas | 800 | 1–2 |
| Qwen 8B FT (controlada) | 19,6 k linhas | 2.400 | 3–4 (medido 3,28) |
| Qwen 8B FT (melhor-esforço) | 60 k misto | 2.400 | 9–11 |
| Pré-processamento (3 × 3 checkpoints adaptados) | — | 800 | 2–3 |
| Resolução (3 níveis × 2 modelos) | — | 800 | 2–3 |
| Página inteira (Paddle det+rec) | — | 199 | 0,5 |
| Apêndice test set completo (Paddle-rec adaptado, TrOCR zero-shot) | — | 88.776 | 1–2 |

Orçamento total estimado: 23–30 h de GPU (o melhor-esforço do 8B subiu de 6–8
para 9–11 GPU-h após a medição do controlada; o fine-tuning do TrOCR saiu do
escopo pelo ADR 0018).

A medição do 8B controlada foi **3,28 GPU-h** para 19.561 linhas × 2 épocas. O
melhor-esforço tem ~3× os passos, então a estimativa é 9–11 GPU-h e o run pode
precisar de retomada. O split `training` tem apenas **2.735 parágrafos** (2.733
após a limpeza de labels; contra 19.565 linhas e 270.302 palavras); a mistura
de 60k precisa declarar as proporções e a política de oversampling no config.

O config [`configs/treino/qwen_8b_melhor_esforco.yaml`](../configs/treino/qwen_8b_melhor_esforco.yaml)
fixa a mistura melhor-esforço em 60.000 linhas (35.439 palavras, 19.561 linhas e
5.000 parágrafos a partir de 2.735 no índice (2.733 após a limpeza), repetição
explícita `max_repeat: 2`),
com validação de 256/256/128 e seleção do checkpoint por CER macro (peso igual
por nível).

Receita de treino (LoRA, alinhada à documentação oficial do ms-swift/Qwen):
`r=16`, `alpha=32`, `all-linear`, `lr=1e-4`, cosine, warmup 5%, 2 épocas com
early stopping pela validação, `freeze_vit=True` como padrão; ablação de visão via
`lora_llm` (ViT com `vit_lr` próprio). Três variantes de prompt no treino e uma
quarta não vista na avaliação.

## 6. Métricas

Acurácia: EM (exact match), EM@80%, CER, WER, distância de Levenshtein,
similaridade — por nível e por modelo, com IC 95% por cluster bootstrap na página
e bootstrap pareado para comparações.

Custo: latência p50/p95, throughput, VRAM e RAM de pico, energia (J/imagem),
custo por 1.000 páginas (preço de referência em `configs/custo.yaml`, com fonte e
data), custo de treino (GPU-h × preço) e custo total amortizado em N páginas.

## 7. Critérios de aceite

1. `make bench CONFIG=x` reproduz qualquer linha de tabela a partir de um commit.
2. Todo número do artigo rastreia para `results/<run_id>/manifest.json`
   (commit, seed, config, hardware, duração).
3. Toda afirmação comparativa tem IC ou bootstrap pareado.
4. Nenhum modelo avaliado fora da granularidade em que foi treinado (célula N/A).
5. Figuras e tabelas geradas por script.
6. Artigo ≤ 20 páginas em IEEEtran, com seção de ameaças à validade.

## 8. Cronograma

| Dia | Trabalho |
|---|---|
| dom/seg | esqueleto do repo + harness (dados, splits, métricas, bootstrap, custo, transformações); re-run barato (Paddle rec-only, TrOCR corrigido) |
| seg | disparar Paddle-rec FT; ablação de visão no 4B |
| ter | Qwen 4B controlada (2 seeds) |
| qua | Qwen 8B controlada; Qwen 8B melhor-esforço |
| qua/qui | matriz de avaliação, pré-processamento, resolução, energia; tabelas e figuras |
| qui/sex | artigo, conferência de números, limpeza do repo, tag `v0.1` |

Plano B: se o 8B não terminar até quarta, cancela-se o melhor-esforço do 8B e o
nível parágrafo fica marcado como fora de distribuição.

## 9. Fora de escopo

Full fine-tuning de LLM (Qwen); fine-tuning do TrOCR (mantido apenas zero-shot,
ADR 0018); modelos 30B/235B; dataset de receitas médicas (fica em `legacy/`);
novos métodos de pré-processamento além das três variantes; extração estruturada
de campos; página inteira com o Qwen.

## 10. Decomposição prevista em issues

Dependências em ordem: harness bloqueia treinos; treinos bloqueiam avaliação;
avaliação bloqueia o texto.

1. Esqueleto do pacote `htrbench`, CLI e configs (uv, lint, testes).
2. Carga do BRESSAY, `make data` com checksum, splits por página.
3. Amostragem de avaliação (2.400 / 800 / 199) com seed e estratificação.
4. Métricas (EM, EM@80%, CER, WER, Levenshtein, similaridade) e cluster bootstrap.
5. Medidor de custo (p50/p95, VRAM, RAM, energia) e preço de referência.
6. Pré-processamento (sem / básico / completo) com testes.
7. Harness de inferência por modelo (Paddle rec-only e det+rec, TrOCR, Qwen).
8. Correções do TrOCR (`use_cache`, resize com padding, `max_new_tokens`, geração).
9. Fine-tuning do Paddle-rec.
10. Fine-tuning do TrOCR — fora de escopo (ADR 0018).
11. Qwen 4B LoRA (controlada) e ablação de visão.
12. Qwen 8B LoRA (controlada e melhor-esforço).
13. Matriz de avaliação, ablação de pré-processamento e de resolução.
14. Página inteira (199 páginas) e apêndice do test set completo.
15. Geração de tabelas e figuras a partir dos parquet.
16. Reescrita do artigo IEEE.
17. Manifests de reprodutibilidade e `make bench`.
