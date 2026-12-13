# 0007 — Protocolo de custo

Status: aceito (2026-12-06)

## Contexto

Latência média por recorte é fácil de medir e irrelevante para decisão de
implantação: ninguém paga por palavra recortada. Também não havia custo de
treino, energia ou preço, nem distinção entre média e cauda.

## Decisão

Reportar quatro camadas:

1. **Inferência por 1.000 páginas**: tempo (p50 e p95 por imagem), throughput,
   energia (J/imagem, integrando potência amostrada por `nvidia-smi`), VRAM e
   RAM de pico, e US$ a partir de um preço de GPU-hora declarado.
2. **Treino**: GPU-h por modelo e US$ equivalente.
3. **Ciclo completo**: treino amortizado em N páginas somado à inferência.
4. **Hardware**: CPU e GPU, com o hardware identificado em cada manifest.

O preço de referência fica em `configs/custo.yaml`, com fonte e data de
consulta. O molab é gratuito; o preço usado é de mercado e isso é declarado no
texto.

## Consequências

- Cada run grava potência amostrada; a medição de energia depende de GPU NVIDIA.
- Comparações entre hardwares diferentes exigem normalização explícita.
- O custo de treino de um VLM de 8B passa a ser um número no artigo, não uma
  omissão.

## Alternativas descartadas

- Só latência média: esconde a cauda, que é o que dói em produção.
- Preço "zero" porque o molab é gratuito: não generaliza e não permite
  comparação com nuvem comercial.

## Emenda (2026-12-13): GPU de referência, VRAM e GPU mínima

O protocolo mede o custo na mesma GPU de referência para todos os modelos
(RTX Pro 6000, 96 GB, preço de `configs/custo.yaml`). Isso mantém a comparação
controlada, mas não responde "quanto custa implantar o modelo na menor GPU que
o roda".

Medição do #16: o pico de VRAM na avaliação foi **9,9 GB** no 4B e **18,7 GB**
no 8B — classes de 12–16 GB e 24 GB. O 8B tem ~31% mais energia por linha
(108,9 vs 83,1 J) e potência média maior (189,7 vs 142,9 W), mas latência
quase igual (0,507 vs 0,512 s/linha); como o US$ é GPU-hora, o custo na GPU de
referência empata.

Para uma análise de implantação:

1. fixar a configuração de inferência (bf16, batch 1, `max_pixels`, sem
   quantização) e medir o pico de VRAM;
2. escolher a menor classe de GPU que roda essa configuração;
3. medir latência e energia **nessa** GPU e usar o preço dela.

Não usar preço linear por VRAM: a relação $/h × desempenho não é linear e a GPU
menor pode ser mais lenta. Essa análise é um eixo separado do comparativo
controlado; não o substitui.
