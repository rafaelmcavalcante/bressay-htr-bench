# Receita de fine-tuning — Qwen3-VL 4B com LoRA e ablação de visão

Status: aprovada em 2026-12-13 (issue #15). Cobre o backend `qwen` do harness
de treino (#39): LoRA no LLM do `Qwen/Qwen3-VL-4B-Instruct`, com o ViT
congelado (`freeze_vit`) ou treinado por completo (`lora_llm`).

O config versionado [`configs/treino/qwen_4b_lora.yaml`](../configs/treino/qwen_4b_lora.yaml)
é a fonte da verdade: ele **vence** sobre a prosa deste documento. Se os dois
divergirem, a divergência é um bug no documento, nunca no config.

## Receita LoRA

Fontes da receita: a documentação de LoRA do [ms-swift](https://github.com/modelscope/ms-swift)
(defaults de ViT congelado, LoRA LR `1e-4`, scheduler cosine, warmup `0.05`), o
README oficial de fine-tuning do [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)
e a documentação de LoRA do [PEFT](https://huggingface.co/docs/peft)
(`target_modules`, `merge_and_unload`).

| Hiperparâmetro | valor | fonte | motivo |
|---|---|---|---|
| r (posto do LoRA) | 16 | plano §5 + ms-swift (default 8, elevado para 16) | Cabe com folga na RTX Pro 6000 e mantém o adaptador pequeno; o plano fixou 16 para a trilha controlada |
| alpha | 32 | plano §5 + ms-swift (default 32) | `alpha = 2r`, escala efetiva `alpha/r = 2` |
| módulos-alvo | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj | PEFT + README Qwen3-VL | Cobre atenção e MLP do LLM; o ViT nunca entra na lista de `target_modules` |
| lr | 1e-4 | ms-swift | LR de LoRA recomendado; com posto 16 não precisa do LR de full fine-tuning |
| scheduler | cosine | ms-swift | Padrão do ms-swift para fine-tuning curto |
| warmup | 5% (0.05) | ms-swift | Evita um primeiro passo grande sobre um adaptador recém-inicializado |
| épocas | 2 | orçamento de 12 h | 19.561 linhas, batch 1 e grad accum 8; early stopping com paciência 1 por acurácia de validação (desempate por CER) |
| freeze_vit | true (`freeze_vit`); false em `lora_llm` | ms-swift + CONTEXT | `freeze_vit` é o default do ms-swift; `lora_llm` treina o ViT por completo (`vit_lr` separado) |
| resolução | default (min 1.024 / max 16.777.216 px) | README Qwen3-VL | Área nativa preservada, a mesma da inferência zero-shot; limites do processador |
| batch | 1 com grad accum 8 (efetivo 8) | orçamento da GPU | Cabe na GPU com gradient checkpointing; mantém o passo efetivo do ms-swift |

Detalhes que não estão na tabela e também vêm do config:

- `lora_dropout: 0.05`, `weight_decay: 0.0`, `max_gradient_norm: 1.0`;
- `precision: bf16`, `gradient_checkpointing: true`; o runtime desliga
  `use_cache` no treino e o reativa na validação (não é uma chave do config);
- `vit_learning_rate: 1e-6` no modo `lora_llm` (o ViT é treinado por completo,
  não com LoRA);
- `prompts: [faithful, simple, strict]` no treino, com `eval_prompt: faithful`;
  a validação usa sempre o mesmo prompt `faithful` do zero-shot;
- `max_new_tokens: 72` (o mesmo teto do benchmark de linhas);
- `max_text_length: 512`; labels acima disso são recusados, nunca truncados;
- `early_stopping_patience: 1` avaliação sem melhora de CER.

## Máscara de prompt

O loss só supervisiona a transcrição; os tokens do prompt recebem `-100`. A
máscara é construída em duas passadas do `apply_chat_template`:

1. conversa do usuário com `add_generation_prompt=True` → prefixo do prompt;
2. conversa do usuário + assistente com `add_generation_prompt=False` → sequência
   completa.

`compute_labels(prompt_ids, full_ids)` exige que o prefixo seja exatamente o
início da sequência completa e devolve `[-100] * len(prompt) + resposta`. O chat
template real do Qwen3-VL não emite `{% generation %}`, então
`return_assistant_tokens_mask` não é usado: a máscara é o prefixo, e uma
regressão que perca essa máscara falha os testes.

## Protocolo de execução (molab)

Dois runs controlados, um por modo de visão, na GPU RTX Pro 6000 do molab
(sessões de **12 h**):

- mesmo seed (`42`), mesmos passos (ou `max_steps` idêntico no smoke) e os
  mesmos dados (`samples: 19561`, validação de 256 linhas) nos dois runs;
- run id `ft-qwen-4b-controlada-freeze_vit` e
  `ft-qwen-4b-controlada-lora_llm`;
- os pesos exportados (`save_pretrained`, já com `merge_and_unload`) vão para
  `https://huggingface.co/ramorca/qwen3-vl-4b-bressay-freeze_vit` e
  `https://huggingface.co/ramorca/qwen3-vl-4b-bressay-lora_llm` (HF; tarball do
  `export/` também no Drive, se o HF falhar);
- `manifest.json`, `history.jsonl`, `run.log` e `run.exit` são coletados com
  `htrbench collect` e versionados em `results/<run_id>/`;
- cada época é salva em `checkpoint/latest` e enviada para um repo privado do
  HF. A sessão pode ser dividida: o run é retomado com `--resume`. No run do 4B,
  a época 1 rodou com o cosseno de 1 época; ao retomar para a época 2, o
  scheduler foi reconstruído para o orçamento total de 2 épocas e avançado até
  os passos concluídos, sem restaurar o `scheduler.pt` antigo; o
  `scheduler.pt` não é mais gravado, e o passo concluído é a fonte da verdade.
  Os dois runs usam o mesmo esquema de retomada.

### Sessões longas e retomada (8B)

O protocolo acima retoma por época, o que basta para o 4B (cada época levou
~1,6–1,9 h). No 8B (#16/#17) o orçamento é maior e a sessão de 12 h pode
terminar no meio de uma época; por isso o checkpoint passa a ser a cada
`save_steps` (200 passos no #16), não só no fim da época.

O contrato de retomada para o 8B:

- `checkpoint/latest` guarda o adapter, `optimizer.pt` e `latest.json` com
  `epoch`, `global_step`, `batch_in_epoch`, `config_sha256` e
  `data_manifest_sha256`;
- o checkpoint é enviado ao repo privado do HF logo após ser gravado, porque a
  VM pode cair antes do fim da época;
- `--resume` valida os hashes de config e dados, retoma o iterator no
  `batch_in_epoch` e avança o scheduler para `global_step`; o scheduler é
  reconstruído para o orçamento total, como no 4B;
- o teste de retomada do #16 falha se o estado errado for reutilizado;
- a avaliação e a publicação rodam em sessão separada, a partir do export no
  HF, para não competir com o treino.

Esse mecanismo intra-época ainda não está implementado no backend do 4B, que
salva por época; ele é escopo do #16.

Smoke real (1 época, poucos passos) antes dos runs de 12 h:

```bash
uv run htrbench train --config configs/treino/qwen_4b_lora.yaml \
  --index data/bressay-index.jsonl --root data/bressay \
  --output results/ft-qwen-4b-smoke --device gpu --epochs 1 --max-steps 4 \
  --vision freeze_vit
```

O `--smoke` do harness continua sendo o treino *data-only* (sem modelo); o smoke
real é `--epochs 1 --max-steps 4`.

## Decisão da ablação

Os dois runs usaram os mesmos 19.561 recortes de linha do split `training`, seed
42 e 2 épocas. A avaliação final foi nas mesmas 1.000 linhas do zero-shot
(`results/zero-shot/samples.jsonl`), com o mesmo prompt `faithful` e decoding.

| run | época escolhida (val_acc / val_cer) | CER 1.000 linhas (IC95) | EM | EM@80 | WER | GPU-h treino | US$/1.000 páginas |
|---|---|---|---|---|---|---|---|
| `freeze_vit` | 2 (8,98% / 0,2398) | **0,2390** (0,2138–0,2652) | 8,91% | 65,37% | 0,4085 | 3,20 | **138,50** |
| `lora_llm` | 2 (8,98% / 0,2423) | 0,2441 (0,2179–0,2707) | 8,61% | 64,76% | 0,4102 | 3,88 | 148,04 |
| zero-shot Qwen 4B | — | 0,516 (0,463–0,571) | 2,1% | 38,2% | — | — | 145,39 |

A seleção do checkpoint usa a acurácia de validação e desempata pelo CER. No
`lora_llm`, a época 1 teve o menor CER de validação (0,2309), mas a época 2 teve
acurácia maior (8,98% vs 8,20%) e foi a escolhida.

O `freeze_vit` fica ~0,005 de CER melhor (≈2% relativo) e ~7% mais barato; os
intervalos de confiança se sobrepõem, então não há evidência de que treinar o
ViT compense o custo extra. **Decisão: `freeze_vit` segue para o 8B.** O run de
8B reusa a receita — LoRA, prompt mask e decoding — mudando apenas
`base_checkpoint` para `Qwen/Qwen3-VL-8B-Instruct`.

Comparado ao zero-shot Qwen 4B nas mesmas 1.000 linhas, o `freeze_vit` reduz o
CER de 0,516 para 0,239 (≈54% relativo) e sobe o EM@80 de 38,2% para 65,4%.

Artefatos: `results/ft-qwen-4b-controlada-freeze_vit/`,
`results/ft-qwen-4b-controlada-freeze_vit-eval-lines/` e
`results/ft-qwen-4b-controlada-freeze_vit-eval-metrics/` (idem para
`lora_llm`). Pesos:
<https://huggingface.co/ramorca/qwen3-vl-4b-bressay-freeze_vit> e
<https://huggingface.co/ramorca/qwen3-vl-4b-bressay-lora_llm>.

## Referências

- ms-swift, documentação de LoRA e fine-tuning de VLMs:
  <https://github.com/modelscope/ms-swift>
- Qwen3-VL, README oficial de fine-tuning:
  <https://github.com/QwenLM/Qwen3-VL>
- PEFT, LoRA (`target_modules`, `merge_and_unload`):
  <https://huggingface.co/docs/peft>
- Receita operacional do harness e dos outros modelos:
  [`docs/treino.md`](treino.md)
