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
