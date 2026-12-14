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

### Configuração do 8B (#16)

O run do 8B reusa a receita do 4B e troca só o checkpoint base:
[`configs/treino/qwen_8b_lora.yaml`](../configs/treino/qwen_8b_lora.yaml)
define `base_checkpoint: Qwen/Qwen3-VL-8B-Instruct`, a mesma receita LoRA do 4B
(r=16/alpha=32, `freeze_vit`, 2 épocas, 19.561 linhas, validação de 256, prompt
`faithful`) e dois campos novos:

- `save_steps: 200`: grava `checkpoint/latest` a cada 200 passos de otimizador,
  inclusive no meio de uma época;
- `checkpoint_repo: ramorca/qwen3-vl-8b-bressay-controlada-checkpoints`: repo
  **privado** do HF, criado pelo upload se ainda não existir. O processo precisa
  de um `HF_TOKEN` com permissão de escrita no painel **Secrets** do molab.

O run id é `ft-qwen-8b-controlada-freeze_vit`, na mesma trilha controlada dos
demais. O `qwen_4b_lora.yaml` não muda: `save_steps` e `checkpoint_repo` são
opcionais e ausentes no 4B.

### Trilha melhor-esforço (#17)

O config [`configs/treino/qwen_8b_melhor_esforco.yaml`](../configs/treino/qwen_8b_melhor_esforco.yaml)
declara a mistura de **60.000** linhas do split `training`, com a mesma receita
LoRA do controlada (mesmo config exceto `save_steps` e `checkpoint_repo`):

| nível | linhas | únicos | repetição |
|---|---:|---:|---:|
| palavras | 35.439 | 35.439 | 1× |
| linhas | 19.561 | 19.561 | 1× |
| parágrafos | 5.000 | 2.733 | 1,83× |

- `max_repeat: 2`: os 2.267 parágrafos repetidos entram como cópias explícitas
  (`copy: 2`) no manifesto, não como reamostragem por época. O índice tem 2.735
  parágrafos; a limpeza de labels remove 2 e deixa 2.733 únicos;
- validação de **256 palavras + 256 linhas + 128 parágrafos**, gerada com os caps
  `MAX_NEW_TOKENS` de 16/72/504 por nível;
- seleção do checkpoint por **CER macro** (`cer_macro`, média com peso igual por
  nível, menor é melhor); empate decidido pela `accuracy_macro`. O
  `history.jsonl`, o `best.json` e o manifest registram `val_by_level`,
  `selection` e `selection_metric`;
- `max_text_length: 2048`; labels acima disso são recusados, nunca truncados;
- `--level paragraphs` no `htrbench metrics` aplica o dehyphenation de
  parágrafo no conjunto principal e no `--compare`.

O custo por nível usa a contagem de recortes por página do próprio nível no test
set: **412.2** palavras, **29.7** linhas e **4.19** parágrafos. A convenção
legada de **446** recortes por página aparece apenas na coluna de linha, com
nota: 446 é o total de recortes por página, não a contagem de linhas.

O run id é `ft-qwen-8b-melhor-esforco-freeze_vit`, com checkpoint privado em
`ramorca/qwen3-vl-8b-bressay-melhor-esforco-checkpoints`. O orçamento é de
~10,2 GPU-h centrais (faixa 9,5–13); a sessão de 12 h do molab pode terminar no
meio da época e o run é retomado com `--resume` a partir de
`checkpoint/latest/latest.json`, sem recomeçar a época.

### Sessões longas e retomada (8B)

No 8B o orçamento é maior e a sessão de 12 h pode terminar no meio da época. O
`checkpoint/latest/latest.json` registra `epoch`, `global_step`,
`batch_in_epoch`, `epoch_complete`, os hashes de config e dados e a GPU-h
acumulada (`gpu_hours_cumulative`).

O contrato de retomada para o 8B:

- o checkpoint (adapter, `optimizer.pt` e `latest.json`) é enviado ao repo
  privado do HF logo após ser gravado, porque a VM pode cair antes do fim da
  época;
- `--resume` valida os hashes de config e dados e retoma no meio da época: o
  iterator continua exatamente em `batch_in_epoch`, sem recomeçar a época, e o
  scheduler é reconstruído para o orçamento total e avançado até `global_step`,
  sem restaurar o `scheduler.pt` antigo;
- ao terminar a época retomada, o `history.jsonl` ganha a linha dela; o
  manifest registra `resumed_from_epoch`, `resumed_from_step` e
  `resumed_from_batch`;
- o teste de retomada do #16 falha se o estado errado (o começo da época) for
  reutilizado.

### Avaliação nas 1.000 linhas

A avaliação do 8B roda em sessão separada, a partir do export publicado, para
não competir com o treino:

```bash
uv run htrbench benchmark --model qwen \
  --checkpoint ramorca/qwen3-vl-8b-bressay-controlada-freeze_vit \
  --sample-file results/zero-shot/samples.jsonl --level lines \
  --output results/ft-qwen-8b-controlada-freeze_vit-eval-lines --device gpu
```

O `--checkpoint` aceita o repo do Hugging Face com o export publicado (ou o
caminho local do `export/`). O resultado reporta EM, EM@80%, CER e WER nas
mesmas 1.000 linhas do zero-shot, além do custo (GPU-h e US$/1.000 páginas).

### Publicação

O export grava um `README.md` (o model card) declarando os dados (BRESSAY, sha256
e contagem), a receita LoRA (r/alpha/dropout, módulos, lr, scheduler, épocas),
a visão, a resolução e o prompt de avaliação `faithful`. Os pesos vão para o HF
(`ramorca/qwen3-vl-8b-bressay-controlada-freeze_vit`, tarball do `export/`
também no Drive se o HF falhar) e a URL é registrada em `weights.url` no
manifest.

### Resultados do 8B (#16)

Run `ft-qwen-8b-controlada-freeze_vit`, 19.561 linhas, 2 épocas, seed 42,
checkpoint a cada 200 passos. O melhor checkpoint foi a época 2:

| época | train_loss | val_loss | val_ACC | val_CER |
|---|---|---|---|---|
| 1 | 0,9179 | 0,6174 | 11,33% | 0,2277 |
| 2 | **0,6205** | **0,6002** | **13,28%** | **0,2127** |

O treino consumiu **3,28 GPU-h**. A avaliação nas mesmas 1.000 linhas do
zero-shot (999 avaliadas, 1 referência vazia descartada), com o prompt
`faithful` e decoding fixo, deu:

| run | CER 1.000 linhas (IC95) | EM | EM@80 | WER | GPU-h treino | US$/1.000 páginas |
|---|---|---|---|---|---|---|
| Qwen 8B `freeze_vit` | **0,2143** (0,1870–0,2419) | **13,91%** | **71,17%** | **0,3581** | 3,28 | **136,60** |
| Qwen 4B `freeze_vit` | 0,2390 (0,2138–0,2652) | 8,91% | 65,37% | 0,4085 | 3,20 | 138,50 |

O 8B reduz o CER em ~10,3% relativo e sobe o EM em ~5 pontos percentuais em
relação ao 4B, com custo por página praticamente igual. Latência média de
0,507 s/linha (p95 0,700 s), throughput de 1,97 linha/s e 108,9 J/linha.

O `US$/1.000 páginas` é preço de GPU-hora (`configs/custo.yaml`), não de
energia: o 8B gastou ~31% mais energia por linha (108,9 vs 83,1 J) e puxou mais
potência (189,7 vs 142,9 W), mas teve latência praticamente igual (0,507 vs
0,512 s/linha); por isso o dólar empata. A energia é um eixo separado e mostra
o custo real do 8B.

A comparação acima usa a mesma GPU de referência (RTX Pro 6000, 96 GB) para os
dois modelos. Para implantação, o eixo relevante é a **menor GPU que roda cada
modelo**: no benchmark, o pico de VRAM na avaliação foi de **9,9 GB** no 4B e
**18,7 GB** no 8B — classes de 12–16 GB e 24 GB. O custo em uma GPU menor não
foi medido; só o pico de VRAM está no manifest. Ver a emenda do ADR 0007.

Pesos: <https://huggingface.co/ramorca/qwen3-vl-8b-bressay-controlada-freeze_vit>
(README com dados, receita e prompt). Checkpoints privados:
`ramorca/qwen3-vl-8b-bressay-controlada-checkpoints` (`global_step` final 4892).
Artefatos: `results/ft-qwen-8b-controlada-freeze_vit/`,
`results/ft-qwen-8b-controlada-freeze_vit-eval-lines/` e
`results/ft-qwen-8b-controlada-freeze_vit-eval-metrics/`.

Esse mecanismo intra-época foi implementado para o 8B no #16; o run do 4B
permanece salvo por época.

Smoke real (1 época, poucos passos) antes dos runs de 12 h:

```bash
uv run htrbench train --config configs/treino/qwen_4b_lora.yaml \
  --index data/bressay-index.jsonl --root data/bressay \
  --output results/ft-qwen-4b-smoke --device gpu --epochs 1 --max-steps 4 \
  --vision freeze_vit
```

No 8B, o mesmo smoke usa o config e o run id do 8B:

```bash
uv run htrbench train --config configs/treino/qwen_8b_lora.yaml \
  --index data/bressay-index.jsonl --root data/bressay \
  --output results/ft-qwen-8b-smoke --device gpu --epochs 1 --max-steps 4 \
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

## Resultados do melhor-esforço 8B (#17)

Run `ft-qwen-8b-melhor-esforco-freeze_vit`, 60.000 linhas mistas (35.439
palavras, 19.561 linhas e 5.000 parágrafos a partir de 2.733 únicos), seed 42,
2 épocas, 15.000 passos de otimizador, checkpoint a cada 200 passos.

| época | train_loss | val_loss | val_ACC | val_CER | CER macro |
|---|---|---|---|---|---|
| 1 | 0,9516 | 0,6402 | 18,24% | 0,2981 | 0,2852 |
| 2 | **0,6254** | **0,6080** | **24,69%** | **0,2699** | **0,2574** |

O checkpoint escolhido foi o da época 2, por CER macro (0,2574 contra 0,2852).
A validação por nível da época 2 foi: palavras CER 0,3753 / ACC 47,3%; linhas
CER 0,2021 / ACC 13,7%; parágrafos CER 0,1948 / ACC 1,6%. O treino consumiu
**10,486 GPU-h** (15.000 passos, ~2,33 s/passo) e o manifesto registra
`val_by_level`, `selection=cer_macro` e `gpu_hours`.

Pesos: <https://huggingface.co/ramorca/qwen3-vl-8b-bressay-melhor-esforco-freeze_vit>
(17,5 GB, README com dados, receita, prompt e avaliação). Checkpoints privados:
`ramorca/qwen3-vl-8b-bressay-melhor-esforco-checkpoints`. Artefatos de treino:
`results/ft-qwen-8b-melhor-esforco-freeze_vit/`.

A avaliação final usou 1.000 palavras, 1.000 linhas e 400 parágrafos do split
`test` (`results/zero-shot/samples.jsonl`), com o mesmo prompt `faithful` e
decoding fixo; 5 palavras e 1 linha com referência vazia foram descartadas,
restando 995, 999 e 400 amostras avaliadas.

| nível | avaliadas | CER (IC95) | EM | EM@80 | WER | US$/1.000 páginas |
|---|---:|---|---:|---:|---:|---:|
| palavras | 995 | **0,409** (0,375–0,443) | 46,13% | 51,66% | 0,5417 | 18,90 |
| linhas | 999 | **0,2238** (0,1958–0,2529) | 13,61% | 68,37% | 0,3718 | 9,52 |
| parágrafos | 400 | **0,1875** (0,1618–0,2135) | 1,75% | 70,25% | 0,3149 | 8,62 |

Comparado ao zero-shot Qwen 8B nas mesmas amostras (CER 3,944 / 0,353 / 0,358;
EM@80 18,6% / 49,9% / 53,7%), o run reduz o CER e aumenta o EM@80 nos três
níveis. Na linha, a comparação pareada com a controlada `freeze_vit`
(`results/ft-qwen-8b-controlada-freeze_vit-eval-lines`) dá EM +0,0030 (IC95
-0,0120 a 0,0180, p=0,772, n=999): indistinguível, com CER e EM@80 próximos
(0,2238 vs 0,2143; 68,37% vs 71,17%). O custo de treino subiu de 3,28 para
10,486 GPU-h e o custo de avaliação por página é US$ 18,90 / 9,52 / 8,62, com
412,2 / 29,7 / 4,19 recortes por página. A latência média por recorte foi
0,078 s / 0,530 s / 3,392 s (p95 0,123 / 0,737 / 5,089 s).

O valor de US$ 136,60 da controlada na coluna de linha do #16 usa o default
legado de 446 recortes/página de `configs/custo.yaml`; a tabela acima usa o
protocolo por nível (29,7 recortes/página), então o custo não é comparável
diretamente.

Artefatos de avaliação:
`results/ft-qwen-8b-melhor-esforco-freeze_vit-eval-words/` e
`-eval-words-metrics/`, `...-eval-lines/` e `-eval-lines-metrics/` (com
`--compare` da controlada), `...-eval-paragraphs/` e `-eval-paragraphs-metrics/`.

## Referências

- ms-swift, documentação de LoRA e fine-tuning de VLMs:
  <https://github.com/modelscope/ms-swift>
- Qwen3-VL, README oficial de fine-tuning:
  <https://github.com/QwenLM/Qwen3-VL>
- PEFT, LoRA (`target_modules`, `merge_and_unload`):
  <https://huggingface.co/docs/peft>
- Receita operacional do harness e dos outros modelos:
  [`docs/treino.md`](treino.md)
