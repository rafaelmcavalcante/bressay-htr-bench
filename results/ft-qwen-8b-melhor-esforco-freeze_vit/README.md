# Qwen3-VL LoRA — BRESSAY (freeze_vit)

## Dados

- Dataset: BRESSAY (palavras, linhas e parágrafos do split `training`)
- Amostras de treino: 60.000 (60000) (sha256 `4ac027081419d914bd875b270728ab3fa5d48e19bfdb4c75ec8664d0919a0e4d`)
- Validação: 256 palavras + 256 linhas + 128 parágrafos do split `validation` (640 recortes)
- Checkpoint base: `Qwen/Qwen3-VL-8B-Instruct`

| nível | amostras | únicos | repetição |
|---|---:|---:|---:|
| palavras | 35.439 | 35.439 | 1,00× |
| linhas | 19.561 | 19.561 | 1,00× |
| parágrafos | 5.000 | 2.733 | 1,83× |

As 5.000 linhas de parágrafo saem de **2.733** parágrafos únicos (1,83× efetivo); as cópias são explícitas no manifesto, uma por linha, sem reamostragem por época.

## Receita LoRA

- LoRA: r=16, alpha=32, dropout=0.05
- target_modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- learning rate: 0.0001
- scheduler: cosine (warmup 0.05)
- épocas: 2
- visão: freeze_vit (freeze_vit=True)
- resolução: default (min 1024 / max 16777216 px)

## Prompts

- treino: faithful, simple, strict
- avaliação: faithful — Transcreva fielmente o texto manuscrito nesta imagem. É uma redação em português brasileiro (pode ser uma palavra, uma frase ou um parágrafo). Retorne apenas o texto transcrito, sem explicações.

## Métricas

- melhor época: 2
- val accuracy: 0.20833333333333334
- val CER: 0.25741394345811863

## Avaliação

1.000 palavras, 1.000 linhas e 400 parágrafos do split `test` (mesmas amostras
do zero-shot; 5 palavras e 1 linha com referência vazia descartadas), com o
prompt `faithful` e decoding fixo.

| nível | avaliadas | CER (IC95) | EM | EM@80 | WER | US$/1.000 páginas |
|---|---:|---|---:|---:|---:|---:|
| palavras | 995 | 0,409 (0,375–0,443) | 46,13% | 51,66% | 0,5417 | 18,90 |
| linhas | 999 | 0,2238 (0,1958–0,2529) | 13,61% | 68,37% | 0,3718 | 9,52 |
| parágrafos | 400 | 0,1875 (0,1618–0,2135) | 1,75% | 70,25% | 0,3149 | 8,62 |

Custo de avaliação com `--crops-per-page` 412,2 / 29,7 / 4,19 (preço de
GPU-hora de `configs/custo.yaml`). Na linha, a comparação pareada com a
controlada é indistinguível (EM +0,0030, IC95 -0,0120 a 0,0180, p=0,772,
n=999). Treino: 60.000 linhas mistas, 2 épocas, 15.000 passos, 10,486 GPU-h.
