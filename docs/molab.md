# Uso do molab

O molab é hardware efêmero (ADR 0012), não ambiente de desenvolvimento. A
integração com o GitHub sincroniza **um arquivo de notebook**, não o
repositório inteiro. O notebook é o entry point: ele precisa clonar a branch,
instalar as dependências, obter o dataset e os pesos, e só então rodar o CLI.

O arquivo de verificação do Qwen é
[`notebooks/molab_qwen_smoke.py`](../notebooks/molab_qwen_smoke.py). Ele não é
fonte de número publicado; o `manifest.json` gerado pelo CLI é.

## Abrir no molab

```text
https://molab.marimo.io/github/rafaelmcavalcante/bressay-htr-bench/blob/<branch>/notebooks/molab_qwen_smoke.py
```

O molab aceita a URL de um `.py` ou `.ipynb` hospedado no GitHub. Não existe
checkout implícito do repositório no sandbox: o notebook clona a branch para
`/tmp/bressay-htr-bench`.

## Checklist

1. Anexe a GPU RTX Pro 6000 no botão de *specs* do notebook (o default é 4 CPU
   e 32 GB de RAM).
2. Repositório público: o clone funciona direto. Repositório privado: adicione
   um `GH_TOKEN` no painel **Secrets** do molab; o notebook usa
   `https://x-access-token:$GH_TOKEN@github.com/...` e não imprime o token.
3. Dataset: se ele já estiver no sandbox, defina `BRESSAY_INDEX` e
   `BRESSAY_ROOT`. Se você tiver o zip, defina `BRESSAY_ARCHIVE`. Sem nada
   disso, o notebook baixa e indexa a fonte oficial (≈13 GB).
4. Pesos: o notebook roda `hf download <checkpoint>` antes de medir o tempo.
   O checkpoint default é `Qwen/Qwen3-VL-8B-Instruct`; troque `CHECKPOINT` no
   notebook para o 4B se o 8B não couber na sessão.
5. Clique em **1. Preparar ambiente** e espere clone + `uv sync --group ml
   --locked` + downloads.
6. Clique em **2. Rodar smoke**. A célula mede só o comando do CLI, com o
   modelo e o dataset já em cache.

## O que não persiste

- O notebook é o único arquivo sincronizado; `src/`, `configs/`, `Makefile` e
  `uv.lock` vêm do clone feito pelo notebook.
- Dataset e pesos não são versionados. O armazenamento persistente do molab é
  limitado; baixe de novo a cada sessão ou use o HF Hub/Drive.
- A sessão dura até 12 h e é desligada após 90 min ociosa. Copie o
  `manifest.json`, o `smoke.log` e o `predictions.parquet` para fora do sandbox
  (ou para o HF Hub) antes de encerrar.

## Dependências e ambiente

- Sempre use `uv sync --group ml --locked`; o `uv.lock` é a fonte das versões.
- Não instale pacotes manualmente no notebook: o ambiente do molab pode
  divergir do CI e do checkout local.
- O `make data` usa a URL oficial do Google Drive. O adapter de download fica
  em `src/htrbench/dataset.py`; se o `gdown` mudar a API outra vez, o teste
  `TestDriveDownload` em `tests/test_dataset.py` deve falhar antes do smoke.
- O notebook é um entry point de verificação, não um notebook de análise
  (ADR 0012). Números publicados continuam vindo dos artefatos do CLI.
