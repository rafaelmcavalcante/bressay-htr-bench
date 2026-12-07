# bressay-htr-bench

Benchmark de custo-benefício para reconhecimento de texto manuscrito (HTR) em
português brasileiro no dataset BRESSAY (Neto et al., ICDAR 2024), comparando
pipeline clássico (PaddleOCR), encoder-decoder de linha (TrOCR) e modelos
visão-linguagem (Qwen3-VL 4B e 8B), antes e depois de adaptação ao domínio.

O trabalho mede acurácia (EM, EM@80%, CER, WER) e custo (latência, energia,
VRAM/RAM, US$ por 1.000 páginas, treino amortizado) sob um protocolo controlado,
com intervalo de confiança por cluster bootstrap na página.

## Estado

Plano aprovado; implementação em andamento. O documento de referência é
[`docs/plano.md`](docs/plano.md); as decisões estão em [`docs/adr/`](docs/adr/) e
o vocabulário em [`CONTEXT.md`](CONTEXT.md). As receitas de fine-tuning estão em
[`docs/treino.md`](docs/treino.md), com os configs em `configs/treino/`.

## Desenvolvimento

Requer `uv` e Python 3.11+. O `make check` é o gate local; o CI roda o mesmo
conjunto em cada PR. Testes que exigem GPU usam o marcador `gpu` e ficam fora do
alvo padrão (`make test-all` inclui).

```bash
make install   # cria o ambiente com uv
make check     # lint, formatação, tipos e testes
```

Para rodar na GPU do molab, veja [`docs/molab.md`](docs/molab.md). O molab
sincroniza apenas o arquivo do notebook, então o entry point único
`notebooks/molab.py` clona o repositório, prepara o ambiente e inicia qualquer
subcomando do CLI em segundo plano. Os artefatos voltam com
`htrbench collect` para `results/<run_id>/`.

## Estrutura planejada

```
src/htrbench/       pacote: dados, modelos, métricas, custo, pré-processamento
configs/            YAML por experimento e preço de referência
scripts/            train_*.py, eval.py, cost.py, figures.py
notebooks/          análise exploratória (marimo), sem número publicado
paper/              artigo IEEE e figuras geradas por script
results/<run_id>/   parquet + manifest.json de cada execução
legacy/             trabalho anterior (receitas médicas), apenas histórico
```

## Dataset

O BRESSAY é disponibilizado para **uso não comercial e ensino**. Ao publicar
trabalho baseado nele, cite:

> Neto, A. F. S.; Bezerra, B. L. D.; Araujo, S. S.; Souza, W. M. A. S.; Alves,
> K. F.; Oliveira, M. F.; Lins, S. V. S.; Hazin, H. J. F.; Rocha, P. H. V.;
> Toselli, A. H. BRESSAY: A Brazilian Portuguese Dataset for Offline Handwritten
> Text Recognition. ICDAR, 2024.

## Licença

Código sob MIT (veja `LICENSE`). O dataset mantém seus próprios termos.
