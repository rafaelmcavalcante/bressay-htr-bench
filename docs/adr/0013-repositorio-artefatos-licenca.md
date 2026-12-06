# 0013 — Repositório, artefatos e licença do dataset

Status: aceito (2026-12-06)

## Contexto

O repositório anterior chama-se `ocr-medical-prescription-benchmark`, nome que
descreve o dataset abandonado (receitas médicas) e não o trabalho atual
(BRESSAY, redações manuscritas). Código e texto viviam em pastas separadas, sem
vínculo entre número publicado e commit. O dataset tem 4,3 GB e estava
duplicado em duas pastas locais.

## Decisão

- Repositório novo `bressay-htr-bench`; o antigo é arquivado e mantém o link do
  modelo publicado.
- Texto em `paper/`, dentro do repositório, para que números e prosa versionem
  juntos.
- Dataset fora do git. `make data` baixa da fonte oficial e valida SHA-256. Para
  o molab, espelho **privado** no HF Hub ou Drive.
- Nenhuma redistribuição pública do dataset: os termos permitem apenas uso não
  comercial e ensino, com citação obrigatória.
- Modelos publicados no HF Hub (`ramorca/...-bressay`), um README por run.
- Resultados em `results/<run_id>/` (parquet + manifest) versionados; pesos e
  imagens intermediárias ignorados.
- Código sob MIT.

## Consequências

- O notebook de receitas médicas vai para `legacy/`, apenas como histórico.
- Qualquer número do artigo aponta para um `run_id` rastreável.
- O dataset precisa ser baixado de novo em cada máquina, com checksum.

## Alternativas descartadas

- Reorganizar o repositório antigo: o nome permaneceria errado e o histórico
  misturaria dois trabalhos.
- Dataset público no HF: viola os termos de uso.
