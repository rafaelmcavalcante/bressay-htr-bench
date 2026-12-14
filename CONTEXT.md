# Glossário

Termos usados no código, nos resultados e no artigo. Cada termo tem um único
significado neste projeto.

## Dataset

- **BRESSAY** — Brazilian Essays Dataset for Handwritten Text Recognition
  (ICDAR 2024). Redações manuscritas em português brasileiro, um escritor por
  página. Uso não comercial e ensino.
- **Nível** — granularidade de um recorte: `palavra`, `linha`, `parágrafo` ou
  `página`.
- **Página** — unidade de origem. Todos os recortes de uma página pertencem ao
  mesmo escritor e ao mesmo split; amostragem e bootstrap são feitos por página.

## Acurácia

- **EM (exact match)** — proporção de amostras cuja transcrição normalizada é
  idêntica ao gabarito. Substitui o antigo rótulo "Word Accuracy".
- **EM@80%** — proporção de amostras com similaridade de Levenshtein ≥ 80%.
- **CER** — taxa de erro em caracteres (substituições + inserções + remoções).
- **WER** — taxa de erro em palavras; pode ultrapassar 100% por inserções.
- **Similaridade** — `(len(gabarito) + len(predição) - distância com substituição
  custando 2) / (len(gabarito) + len(predição))`, a razão do python-Levenshtein.
  EM@80% usa similaridade ≥ 0.80.
- **Normalização de parágrafo** — além da limpeza de anotações, junta hífen +
  quebra de linha (`am-\nplamente` → `amplamente`) antes de comparar. Não se
  aplica a palavra/linha.
- **Granularidade N/A** — célula em que o modelo não é avaliado por não ter sido
  treinado para aquele nível. Nunca é preenchida por proxy.

## Estatística

- **Cluster bootstrap** — reamostragem com reposição **de páginas**, não de
  recortes, porque recortes da mesma página são correlacionados. Usado para o
  IC 95%.
- **Bootstrap pareado** — reamostragem das diferenças por amostra entre dois
  modelos, para testar se a diferença é diferente de zero.
- **IC 95%** — intervalo de confiança por percentis do bootstrap.

## Experimentos

- **Zero-shot** — modelo avaliado sem treino no BRESSAY.
- **Adaptado** — modelo após fine-tuning ou LoRA no BRESSAY.
- **Trilha controlada** — as famílias adaptadas (PaddleOCR e Qwen) treinadas
  nos mesmos 19.561 recortes de linha limpos do split `training` e avaliadas
  nas mesmas amostras. É a comparação usada para afirmar que um modelo é melhor
  que outro. O TrOCR fica fora da trilha adaptada (apenas zero-shot).
- **Trilha melhor-esforço** — cada família adaptada com o máximo de dados que sua
  arquitetura aceita. É a base da conclusão de custo-benefício. No Qwen 8B, o
  slug é `melhor-esforco` e a config `qwen_8b_melhor_esforco.yaml` treina 60.000
  linhas (35.439 palavras, 19.561 linhas, 5.000 parágrafos a partir de 2.735 no
  índice, 2.733 após a limpeza).
- **CER macro (`cer_macro`)** — média do CER por nível com peso igual
  (palavras, linhas, parágrafos). É a métrica de seleção do checkpoint na
  trilha melhor-esforço; empate é desempatado pela acurácia macro.
- **Pipeline** — composição detector + reconhecedor (Paddle) ou detector +
  segmentação + TrOCR por linha. Distinto de **modelo isolado**.
- **Modo** — `isolated` quando o modelo recebe o recorte do seu nível;
  `pipeline` quando há detector/segmentação antes do recognizer. Parágrafo do
  Paddle/TrOCR é pipeline; Qwen em parágrafo é isolated.
- **Página inteira** — experimento end-to-end em que a entrada é a página
  completa, sem recortes fornecidos pelo dataset.

## Custo

- **Latência p50/p95** — percentis do tempo por imagem.
- **Throughput** — imagens por segundo.
- **Energia** — joules por imagem, integrando a potência amostrada por
  `nvidia-smi` durante a inferência.
- **Preço de referência** — tarifa de GPU-hora fixada em `configs/custo.yaml`,
  com fonte e data de consulta. O molab é gratuito, então o preço de referência
  é de mercado, não o custo efetivamente pago.
- **Custo por 1.000 páginas** — tempo, energia e US$ necessários para transcrever
  mil páginas, derivados do custo por recorte e da contagem média de recortes por
  página.
- **Custo de treino amortizado** — GPU-h de treino × preço, dividido por N
  páginas processadas no ciclo.

## Artefatos

- **Run** — uma execução de treino ou avaliação, identificada por `run_id`.
- **Manifest** — `results/<run_id>/manifest.json` com commit, seed, config,
  hardware, duração e hashes dos artefatos. Todo número publicado aponta para um.
- **Harness** — o conjunto `htrbench` + `scripts/` que executa dados, inferência,
  métricas e custo. Único caminho para gerar números.

## Pré-processamento

Variantes fixas, aplicadas antes da inferência:

- **sem** — imagem original.
- **básico** — escala de cinza, CLAHE e deskew por Hough.
- **completo** — básico, remoção das linhas de pauta e binarização Sauvola.

## Adaptação

- **LoRA** — adaptadores de baixo posto nas projeções lineares.
- **lora_llm** — LoRA no LLM com o ViT treinado em modo completo (`vit_lr`
  separado). Usado apenas na ablação de visão do 4B.
- **max_pixels / min_pixels** — limites de resolução do processador do Qwen,
  fixados em 16.777.216 / 1.024 px. Os níveis experimentais (0,25×, 1×, 4×)
  escalam a área nativa de cada imagem; `--max-pixels` define um alvo absoluto.
  Eixo experimental de acurácia e custo.
