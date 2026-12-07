# Receita de fine-tuning — PaddleOCR e TrOCR

Status: aprovada em 2026-12-07. Cobre o recognizer do PaddleOCR (#13) e o TrOCR
(#14). A receita LoRA do Qwen continua no [`plano.md`](plano.md), seção 5.

Este documento é a referência operacional; os valores consumidos pelo harness
ficam em `configs/treino/paddle_rec.yaml` e `configs/treino/trocr.yaml`. Quando
os dois divergirem, o config versionado vence — e a divergência é um bug.

## Dados

- **Trilha controlada:** 30.000 recortes de linha do split `training`, com
  `seed=42`. O harness de treino (#39) grava o manifesto com `sample_id`,
  página, split e seed.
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
  run de avaliação. No TrOCR, letterbox 384 com padding branco; no Paddle,
  resize 48×320. Se houver variante de pré-processamento, ela é a mesma nos
  dois lados.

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
| `max_text_length` | máximo observado nos 30k + margem (≈200) | **Não usar 25**: o config oficial usa 25, mas as linhas do BRESSAY têm média 88 e máximo 178 caracteres, e o `BaseRecLabelEncode` descarta labels acima do limite |
| Augmentation | `RecConAug` + `RecAug` do config oficial | Mantém a receita oficial |
| Avaliação | 1×/época | Ajusta `eval_batch_step` ao tamanho do dataset |
| Seleção | melhor acurácia de validação | Checkpoint salvo pelo PaddleOCR |
| Early stopping | paciência 5 avaliações | Evita overfit em 30 épocas |
| Export | `tools/export_model.py` → `model_dir` | Formato de inferência consumido pelo harness |

O `max_text_length` também precisa ser consistente em `Global`,
`RecConAug`, `MultiLabelEncode` e `NRTRHead`. O positional encoding do NRTR é
sinusoidal, então aumentar o limite não exige inicializar pesos novos.

## TrOCR — fine-tuning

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

- `checkpoint` (ID base, ex.: `microsoft/trocr-large-handwritten`);
- `weights` (caminho + hash do checkpoint ajustado);
- `adaptation` (método, config, seed, run de origem);
- GPU-horas, hiperparâmetros, perda final de treino e validação;
- hash do config e hash do manifesto de dados;
- commit, hardware e duração.

O `evaluate.py` aceita o run adaptado pelo par `checkpoint` + `weights`; um run
com `weights` que não corresponde ao checkpoint é rejeitado. O contrato é
implementado no harness de treino (#39).

## Referências

- PaddleOCR, `PP-OCRv6_medium_rec.yml`:
  <https://github.com/PaddlePaddle/PaddleOCR/blob/main/configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml>
- PaddleOCR, tutorial de reconhecimento de texto (treino, avaliação, export):
  <https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html>
- NielsRogge, fine-tuning do TrOCR no IAM com PyTorch nativo:
  <https://github.com/NielsRogge/Transformers-Tutorials/blob/master/TrOCR/Fine_tune_TrOCR_on_IAM_Handwriting_Database_using_native_PyTorch.ipynb>
- Hugging Face, `VisionEncoderDecoderModel` e `Seq2SeqTrainer`.

## Notas

- “Full fine-tuning” fora de escopo no plano significa full fine-tuning de
  **LLM**; Paddle-rec e TrOCR são fine-tuned por completo por natureza.
- O detector do Paddle não é treinado: o BRESSAY não traz polígonos e, nos
  recortes de linha, o detector não é usado (ADR 0003).
- A ablação de pré-processamento é tratada na issue de benchmark com
  pré-processamento (#41) e consome estes checkpoints ajustados no #18.
