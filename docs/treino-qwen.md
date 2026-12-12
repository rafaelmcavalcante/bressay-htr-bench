# Receita de fine-tuning — Qwen3-VL 4B com LoRA e ablação de visão

Status: proposta em 2026-12-12 (issue #15). Cobre o backend `qwen` do harness de
treino (#39): LoRA no LLM do `Qwen/Qwen3-VL-4B-Instruct`, com o ViT congelado
(`freeze_vit`) ou treinado por completo (`lora_llm`).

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
| épocas | 2 | orçamento de 12 h | 19.561 linhas, batch 1 e grad accum 8; early stopping com paciência 1 |
| freeze_vit | true (`freeze_vit`); false em `lora_llm` | ms-swift + CONTEXT | `freeze_vit` é o default do ms-swift; `lora_llm` treina o ViT por completo (`vit_lr` separado) |
| resolução | default (min 1.024 / max 16.777.216 px) | README Qwen3-VL | Área nativa preservada, a mesma da inferência zero-shot; limites do processador |
| batch | 1 com grad accum 8 (efetivo 8) | orçamento da GPU | Cabe na GPU com gradient checkpointing; mantém o passo efetivo do ms-swift |

Detalhes que não estão na tabela e também vêm do config:

- `lora_dropout: 0.05`, `weight_decay: 0.0`, `max_gradient_norm: 1.0`;
- `precision: bf16`, `gradient_checkpointing: true`, `use_cache: false`;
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
  `htrbench collect` e versionados em `results/<run_id>/`.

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

A decisão entre `freeze_vit` e `lora_llm` usa o CER de validação e o custo em
GPU-horas dos dois runs, comparados na mesma amostra de avaliação do zero-shot.
O config vencedor é o que vai para o 8B (o run de 8B reusa a receita — LoRA,
prompt mask e decoding — mudando apenas `base_checkpoint` para
`Qwen/Qwen3-VL-8B-Instruct`). O número medido é preenchido aqui depois dos runs:
o vencedor foi **`<freeze_vit|lora_llm>`** com CER de validação **`<valor>`**
(IC95 `<intervalo>`), contra **`<valor>`** do outro modo.

## Referências

- ms-swift, documentação de LoRA e fine-tuning de VLMs:
  <https://github.com/modelscope/ms-swift>
- Qwen3-VL, README oficial de fine-tuning:
  <https://github.com/QwenLM/Qwen3-VL>
- PEFT, LoRA (`target_modules`, `merge_and_unload`):
  <https://huggingface.co/docs/peft>
- Receita operacional do harness e dos outros modelos:
  [`docs/treino.md`](treino.md)
