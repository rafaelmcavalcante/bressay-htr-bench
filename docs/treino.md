# Receita de fine-tuning — PaddleOCR

Status: aprovada em 2026-12-07. Cobre o recognizer do PaddleOCR (#13). O
fine-tuning do TrOCR (#14) saiu do escopo (ADR 0018): o TrOCR permanece apenas
como baseline zero-shot. A receita LoRA do Qwen fica em
[`treino-qwen.md`](treino-qwen.md) (#15).

Este documento é a referência operacional; os valores consumidos pelo harness
ficam em `configs/treino/paddle_rec.yaml`. Quando os dois divergirem, o config
versionado vence — e a divergência é um bug.

## Dados

- **Trilha controlada:** todos os recortes de linha do split `training`, com
  `seed=42`. O BRESSAY tem **19.565** recortes de linha em `training` (19.561
  após a limpeza de labels); o total do dataset inteiro é ≈30k, mas `validation`
  e `test` nunca entram no treino. O harness de treino (#39) grava o manifesto
  com `sample_id`, página, split e seed.
- **Sem vazamento:** nenhum `sample_id` do treino pode aparecer em
  `validation`, `test` ou nas 1.000 linhas da avaliação principal.
- **Validação:** o split `validation` seleciona o melhor checkpoint e alimenta
  o early stopping. O `test` não é usado para escolher hiperparâmetros.
- **Limpeza de labels:** remover os artefatos de anotação do BRESSAY
  (`##...##`, `$$...$$`, `--...--`, `@@???@@`) com a mesma regra do
  `normalize_text`, preservando caixa e pontuação. O treino não deve aprender a
  emitir `##` ou `--(corpo docente)--`. A transformação fica registrada no
  manifesto.
- **Paridade com a inferência:** o treino usa a mesma preparação de imagem do
  run de avaliação. No Paddle, resize 48×320. Se houver variante de
  pré-processamento, ela é a mesma nos dois lados.

## PaddleOCR — recognizer

| Item | Valor | Fonte / motivo |
|---|---|---|
| Checkpoint base | `PP-OCRv6_medium_rec` | ADR 0011 |
| Config de origem | `configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml` | PaddleOCR oficial |
| Otimizador | Adam, `beta1=0.9`, `beta2=0.999` | Config oficial |
| Learning rate | `1e-4`, cosine, warmup 1 época | Reduzido de `5e-4` (from scratch) para fine-tuning |
| Épocas | 30 | Orçamento de 1–2 GPU-h; early stopping |
| Batch | 64 | Config oficial (`first_bs`) |
| Entrada | 48×320, 3 canais | Config oficial |
| Regularização | L2 `3e-5` | Config oficial |
| `max_text_length` | máximo observado nos recortes de treino + margem (167 + 8 = 175) | **Não usar 25**: o config oficial usa 25, mas as linhas do BRESSAY são longas, e o `BaseRecLabelEncode` descarta labels acima do limite |
| Augmentation | `RecConAug` + `RecAug` do config oficial | Mantém a receita oficial |
| Avaliação | 1×/época | Ajusta `eval_batch_step` ao tamanho do dataset |
| Seleção | melhor acurácia de validação; empate desempatado pelo menor CER | Acurácia exata é ~0 no começo em linhas longas; o CER evita escolher um checkpoint pior |
| Early stopping | paciência 5 avaliações sem melhora de acurácia/CER | Evita overfit em 30 épocas sem parar enquanto o CER ainda cai |
| Export | `tools/export_model.py` → `model_dir` | Formato de inferência consumido pelo harness |

O `max_text_length` também precisa ser consistente em `Global`,
`RecConAug`, `MultiLabelEncode` e `NRTRHead`. O positional encoding do NRTR é
sinusoidal, então aumentar o limite não exige inicializar pesos novos.

## TrOCR — fora de escopo

**Fora de escopo (ADR 0018).** O TrOCR não será fine-tunado nesta rodada; permanece
apenas como baseline zero-shot. A tabela abaixo descreve o scaffold preservado em
`configs/treino/trocr.yaml` e `notebooks/fine_tune_trocr.py`, não um experimento
planejado.

| Item | Valor | Fonte / motivo |
|---|---|---|
| Checkpoint base | `microsoft/trocr-large-handwritten` | ADR 0011 |
| Otimizador | AdamW | Receita de referência (NielsRogge/HF) |
| Learning rate | `5e-5` | Receita de referência |
| Épocas | 10 | Receita de referência; early stopping |
| Batch | 16 (ou 8 + grad accum) | Cabe na GPU; ajustar ao pico de VRAM |
| Precisão | bf16 | Custo/estabilidade |
| Imagem | letterbox 384, padding branco | Mesma preparação da inferência |
| `max_target_length` | p100 dos tokens dos 30k + margem (≈128–160) | Evita truncar linhas longas |
| Scheduler | cosine ou linear, warmup 5% | Receita de referência |
| Seleção | melhor CER de validação | Métrica alinhada ao benchmark |
| Early stopping | paciência 2 avaliações | Fine-tuning curto |
| Geração | greedy, `num_beams=1`, `max_length` no p100 dos tokens | **Não usar 20**: o `max_length=20` do `generation_config.json` é um default genérico do HF, não um limite do TrOCR |
| Export | `save_pretrained` | Caminho local consumido pelo harness |

O decoding é fixo entre zero-shot e fine-tuned. Se o zero-shot for reavaliado
com outro `max_length` ou beam search, o run fine-tuned precisa usar a mesma
config, senão a comparação confunde adaptação com decoding.

### Gate do piloto

Antes dos 30k, rodar 1–2 mil linhas por 1 época, com a mesma receita. Se o CER
de validação não cair de forma clara, parar e registrar o resultado negativo.
O gate não é um critério de aceite do #14; é uma decisão de orçamento.

## Manifest e reprodutibilidade

Todo run de treino grava:

- `checkpoint` (ID base, ex.: `PP-OCRv6_medium_rec`);
- `weights` (caminho + hash do checkpoint ajustado);
- `adaptation` (método, config, seed, run de origem);
- GPU-horas, hiperparâmetros, perda final de treino e validação;
- hash do config e hash do manifesto de dados;
- commit, hardware e duração.

O `evaluate.py` aceita o run adaptado pelo par `checkpoint` + `weights`; um run
com `weights` que não corresponde ao checkpoint é rejeitado. O contrato é
implementado no harness de treino (#39).

## Execução do fine-tuning do PaddleOCR (#13)

O backend real fica em `src/htrbench/paddle_training.py` e é selecionado por
`htrbench train` quando o config tem `model: paddleocr` e `--smoke` está
desligado. Ele usa o loop oficial do PaddleOCR (`tools/train.py` não é chamado
como subprocesso: o modelo, o loss multi-head, o otimizador e o export vêm dos
módulos do repositório clonado em `~/.cache/htrbench/PaddleOCR`, no commit
registrado em `configs/treino/paddle_rec.yaml`).

O que o backend faz, em ordem:

1. Escreve `train.txt`/`val.txt` no formato do PaddleOCR a partir do manifesto
   do #39, com caminho absoluto e `\t`; copia o dicionário `ppocrv6_dict.txt`;
2. Recusa label acima de `max_text_length` e caractere fora do dicionário, em
   vez de deixar o `BaseRecLabelEncode` descartar a amostra;
3. Carrega `PP-OCRv6_medium_rec_pretrained.pdparams` e treina com a receita da
   tabela acima (Adam, cosine, `lr=1e-4`, warmup 1, 30 épocas, batch 64, L2
   `3e-5`, 48×320);
4. Avalia a validação a cada época e grava `history.jsonl` com `val_cer`
   calculado por `htrbench.metrics.score` — o mesmo código da avaliação;
5. Guarda `checkpoint/latest` (retomada) e `checkpoint/best` (melhor acurácia,
   com CER como desempate) e para após 5 avaliações sem melhora;
6. Exporta o melhor checkpoint para `export/` no formato de inferência
   (`inference.json`, `inference.pdiparams`, `inference.yml`), que é o
   `model_dir` consumido por `htrbench benchmark --model paddleocr
   --model-dir`.

### Comandos

```bash
# setup do ambiente isolado (inclui o loop de treino e o repo do PaddleOCR)
make paddle-env   # cria/atualiza o .venv-paddle e o repo do PaddleOCR
# smoke real: 1 época, 20 passos, falha se dados/modelo/export quebrarem
uv run htrbench train --config configs/treino/paddle_rec.yaml \
  --index data/bressay-index.jsonl --root data/bressay \
  --output results/ft-paddle-smoke --device gpu --epochs 1 --max-steps 20
# run completo
uv run htrbench train --config configs/treino/paddle_rec.yaml \
  --index data/bressay-index.jsonl --root data/bressay \
  --output results/ft-paddle-rec --device gpu --run-id ft-paddle-rec
```

O `max_text_length` não é fixo no YAML: o harness usa
`max(labels do split de treino) + max_text_length_margin` (8). Com máximo 167,
o limite é 175; se o config declarar um valor menor, o treino falha antes de
começar.

### Avaliação e publicação

Depois do treino, avalie as mesmas 1.000 linhas do zero-shot com a mesma
preparação e decoding:

```bash
uv run htrbench benchmark --model paddleocr --level lines \
  --sample-file results/zero-shot/samples.jsonl \
  --model-dir results/ft-paddle-rec/export --device gpu \
  --output results/ft-paddle-rec-eval
```

O `manifest.json` do treino já registra `checkpoint`, `weights` (caminho +
sha256 + URL), `adaptation`, GPU-horas, hiperparâmetros, seed, perdas finais,
hash do config e hash do manifesto de dados. O export do run de referência
está publicado em
<https://huggingface.co/ramorca/pp-ocrv6-medium-rec-bressay> (modelo + tarball
`export.tar.gz`, sha256 `36dc041a…`). O `evaluate.py` aceita o run adaptado
pelo par `checkpoint` + `weights`; o agregado do #13 tem
`experiment=mixed` e `paddleocr.adapted=true`.

Resultado do run de referência (1.000 linhas, engine `paddle`):

| run | CER | EM | EM@80 | WER |
|---|---|---|---|---|
| fine-tuned | **0,801** (IC95 0,788–0,813) | 0,4% | 2,8% | 0,978 |
| zero-shot | 0,984 (IC95 0,976–0,990) | 0% | 0,9% | 0,996 |

O run treinou 16 épocas (early stopping; melhor época 11, CER de validação
0,796) porque o split `training` tem 19.561 recortes de linha limpos, não 30k.
Os artefatos coletados ficam em `results/ft-paddle-rec/`, e a comparação em
`results/ft-paddle-compare/`. A curva de perda e a tabela por época estão em
[`results/ft-paddle-rec/summary.md`](../results/ft-paddle-rec/summary.md):

![Perda, CER e learning rate por época](../results/ft-paddle-rec/history.png)

### Avaliação em parágrafo (#40)

O checkpoint exportado é consumido pelo pipeline completo (detector +
recognizer, `mode=pipeline`) no recorte de parágrafo, com o mesmo engine
`paddle` da avaliação de linhas e a normalização de parágrafo do ADR 0016. O
manifest registra `checkpoint=PP-OCRv6_medium_rec`, `weights.sha256=9b6e125f…`
(igual ao manifesto de treino), `mode=pipeline`, seed 42, config, hardware e
`level=paragraphs`.

| conjunto | avaliadas | EM | EM@80% | CER (IC95) | WER | Levenshtein | Similaridade |
|---|---:|---:|---:|---|---:|---:|---:|
| 400 parágrafos principais | 400 | 0,5% | 86,75% | **0,1621** (0,1510–0,1728) | 0,5485 | 103,02 | 0,8708 |
| 400, sem ilegível | 379 | 0,53% | 88,13% | 0,1579 (0,1474–0,1685) | 0,5415 | 100,68 | 0,8742 |
| 134 parágrafos da ablação | 134 | 0,75% | 85,82% | 0,1621 (0,1489–0,1764) | 0,5426 | 103,59 | 0,8717 |

Artefatos: `results/ft-paddle-eval-paragraphs/` (benchmark),
`results/ft-paddle-eval-paragraphs-metrics/` e
`results/ft-paddle-eval-paragraphs-ablation{,-metrics}/` para os 134
parágrafos do #18 (`results/zero-shot/ablation.jsonl`). O agregado em
`results/ft-paddle-compare-paragraphs/` aceita o run adaptado no `evaluate.py`
(`experiment=mixed`, `paddleocr.adapted=true`, estratos `all`/`no_illegible` e
sensibilidade crua). As comparações pareadas de EM ficam em
`results/ft-paddle-compare-paragraphs-*/`:

| baseline (parágrafo) | EM baseline | ΔEM (baseline − adaptado) | IC95 | p |
|---|---:|---:|---|---:|
| Qwen 8B melhor-esforço adaptado | 1,75% | +0,0125 | 0,0000–0,0250 | 0,058 |
| zero-shot PaddleOCR | 0,00% | −0,0050 | −0,0125–0,0000 | 0,293 |
| zero-shot Qwen 8B | 1,00% | +0,0050 | −0,0050–0,0150 | 0,451 |
| zero-shot Qwen 4B | 0,75% | +0,0025 | −0,0050–0,0125 | 0,783 |

### Como acompanhar

O notebook `notebooks/fine_tune_paddle.py` tem três botões: **Preparar
ambiente**, **Smoke real** e **Treinar**. A célula **Status** é somente leitura,
roda nos dois modos e lê o `history.jsonl` para mostrar:

- estado, exit code, tempo decorrido, GPU-horas e caminho dos pesos;
- gráficos de perda de treino/validação, CER de validação, learning rate e
  GPU-horas acumulada;
- tabela completa por época;
- utilização/memória/temperatura da GPU no momento e o final do `run.log`.

Nenhum número é calculado no notebook: ele só plota o que o CLI gravou. O
run completo também é retomável (`--resume`) a partir de
`checkpoint/latest`.

Os botões são para uso humano: `marimo pair execute` não aciona
`mo.ui.run_button`. Quando o run é conduzido pelo agente, ele chama o CLI
`htrbench train` pelo kernel pareado e usa a célula **Status** para acompanhar.
A coleta precisa do seletor do notebook:

```bash
uv run htrbench collect --url "$MOLAB_URL" \
  --notebook "$(cat ~/.config/htrbench/molab-notebook)" \
  --token-file ~/.config/htrbench/molab-token --run-id ft-paddle-rec
```

O notebook é validado no marimo com `make notebook-check`; o alvo faz parte de
`make check`.

## Referências

- PaddleOCR, `PP-OCRv6_medium_rec.yml`:
  <https://github.com/PaddlePaddle/PaddleOCR/blob/main/configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml>
- PaddleOCR, tutorial de reconhecimento de texto (treino, avaliação, export):
  <https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html>
- NielsRogge, fine-tuning do TrOCR no IAM com PyTorch nativo (scaffold fora de
  escopo, ADR 0018):
  <https://github.com/NielsRogge/Transformers-Tutorials/blob/master/TrOCR/Fine_tune_TrOCR_on_IAM_Handwriting_Database_using_native_PyTorch.ipynb>
- Hugging Face, `VisionEncoderDecoderModel` e `Seq2SeqTrainer`.

## Notas

- “Full fine-tuning” fora de escopo no plano significa full fine-tuning de
  **LLM**; o Paddle-rec é fine-tuned por completo por natureza e o TrOCR não é
  adaptado nesta rodada (ADR 0018).
- O detector do Paddle não é treinado: o BRESSAY não traz polígonos e, nos
  recortes de linha, o detector não é usado (ADR 0003).
- A ablação de pré-processamento é tratada na issue de benchmark com
  pré-processamento (#41) e consome estes checkpoints ajustados no #18.

## Extensão do #17 (melhor-esforço)

O contrato atual de `history.jsonl` é por época e agregado. O treino do #17 usa
60 mil amostras mistas (palavras, linhas e parágrafos) e precisa de perda de
treino/validação por nível. A extensão deve manter os campos atuais e
acrescentar `train_loss_by_level`/`val_loss_by_level` (e a contagem/proporção
por nível no manifest). A seleção do checkpoint e o early stopping passam a usar
uma métrica por nível (ex.: CER macro), definida no ticket do #17 antes da
implementação; o sampler misto também precisa garantir que nenhum `sample_id`
de `validation`/`test` entre no treino.
