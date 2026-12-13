# Ledger de afirmações numéricas

Toda afirmação numérica do texto deve apontar para uma linha desta tabela.
Quando o #20 gerar tabelas e macros, a coluna `fonte` continua sendo a
auditoria; o número no PDF passa a vir do artefato gerado.

## Fatos de protocolo

| Afirmação | Fonte |
|---|---|
| BRESSAY: 647/154/199 páginas (treino/validação/teste) | `docs/plano.md` §3; `results/zero-shot-v2/manifest.json` |
| Treino: 19.565 linhas (19.561 limpas), 270.302 palavras, 2.735 parágrafos (2.733 limpos) | `docs/plano.md` §5; `docs/adr/0017-mistura-melhor-esforco.md` |
| Teste: 82.026 palavras, 5.916 linhas, 834 parágrafos | `docs/plano.md` §3 |
| Avaliação principal: 1.000/1.000/400; válidas 995/999/400 | `docs/adr/0005-amostragem-cluster-bootstrap.md`; `results/zero-shot-v2/summary.csv` |
| Ablação: 333/333/134; página: 199; apêndice: 82.026/5.916/834 | `docs/plano.md` §3 |
| Bootstrap: 2.000 reamostragens, seed 42, cluster por página | `docs/adr/0005`; `results/zero-shot-v2/manifest.json` |
| Preço de referência: US$ 2,19/GPU-h | `configs/custo.yaml` |
| Recortes por página: 412,2 palavras / 29,7 linhas / 4,19 parágrafos | `docs/adr/0017` |
| Receita Paddle: Adam, lr 1e-4, 30 épocas, batch 64, 48×320, max_text_length 175 | `docs/treino.md`; `configs/treino/paddle_rec.yaml` |
| Receita Qwen: LoRA r=16/alpha=32, lr 1e-4, 2 épocas, freeze_vit | `docs/treino-qwen.md`; `configs/treino/qwen_4b_lora.yaml` |
| GPU-h: Paddle 0,09; Qwen 4B 3,20; Qwen 8B 3,28; melhor-esforço ~10,2 | `results/ft-paddle-rec/manifest.json`; `results/ft-qwen-4b-controlada-freeze_vit/manifest.json`; `results/ft-qwen-8b-controlada-freeze_vit/manifest.json`; `docs/adr/0017` |
| Hardware: NVIDIA RTX PRO 6000 Blackwell 96 GB | `docs/molab.md`; manifests |

## Resultados (preencher na ordem de escrita)

| Afirmação | Fonte | Status |
|---|---|---|
| Zero-shot por modelo/nível (EM, EM@80, CER, WER, IC) | `results/zero-shot-v2/summary.csv` | a escrever 14/12 |
| Pareados zero-shot (36 contrastes) | `results/zero-shot-v2/manifest.json` (`paired`) | a escrever 14/12 |
| Paddle FT em linhas: CER/EM/EM@80/WER | `results/ft-paddle-compare/summary.csv`; `results/ft-paddle-rec/manifest.json` | a escrever 14/12 |
| Qwen 4B FT: CER/EM/EM@80/WER/IC | `results/ft-qwen-4b-controlada-freeze_vit-eval-metrics/manifest.json` | a escrever 14/12 |
| Qwen 8B FT: CER/EM/EM@80/WER/IC | `results/ft-qwen-8b-controlada-freeze_vit-eval-metrics/manifest.json` | a escrever 14/12 |
| Ablação de visão 4B (freeze_vit vs lora_llm) | `results/ft-qwen-4b-ablation/summary.md` | a escrever 14/12 |
| Custo por recorte: US$/1.000 páginas, J/imagem, p50 | `results/ft-qwen-4b-ablation/summary.md`; manifests de avaliação | a escrever 14/12 |
| Pareados adaptado × zero-shot | rodar `htrbench metrics --compare` | a gerar 14/12 |
| Melhor-esforço 8B | `results/ft-qwen-8b-melhor-esforco*` (#17) | condicional |
| Pré-processamento (12 células) | #18/#41 | condicional |
| Resolução (6 células) | #18/#9 | condicional |
| Página inteira e apêndice | #19 | condicional |
