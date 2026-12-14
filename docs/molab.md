# Uso do molab

O molab é hardware efêmero (ADR 0012), não ambiente de desenvolvimento. A
integração com o GitHub sincroniza **um arquivo de notebook**, não o
repositório inteiro. O entry point único é
[`notebooks/molab.py`](../notebooks/molab.py): ele clona a branch, instala as
dependências, prepara o ambiente isolado do Paddle, obtém dataset e pesos, e
inicia qualquer subcomando do CLI em segundo plano. O `manifest.json` e o
parquet gerados pelo CLI são a fonte dos números publicados; o notebook nunca
calcula métricas.

## O que só o humano faz

1. Abra o notebook no molab:

   ```text
   https://molab.marimo.io/github/rafaelmcavalcante/bressay-htr-bench/blob/<branch>/notebooks/molab.py
   ```

   O molab aceita a URL de um `.py` ou `.ipynb` hospedado no GitHub. Não existe
   checkout implícito do repositório no sandbox.

2. Anexe a GPU **RTX Pro 6000** no botão de *specs* (o default é 4 CPU e 32 GB
   de RAM).

3. Abra **Actions → Pair with an agent** e copie a URL da sessão e o token
   efêmero. Esses dois valores são a credencial do agente; não os cole no chat,
   na issue ou no notebook.

4. Clique em **1. Preparar ambiente** e depois em **2. Rodar**. Esses dois
   controles são `mo.ui.run_button`: o agente não consegue acioná-los pelo
   `marimo pair execute`, que não seta o valor do botão headless. O agente faz
   a descoberta da sessão, o acompanhamento do **Status** e a coleta dos
   artefatos.

O repositório precisa continuar **público** para o clone no sandbox. Se ele
voltar a ser privado, configure `GH_TOKEN` no painel **Secrets** do molab; o
notebook usa o token só no clone e nunca o imprime.

## Credencial

O token de pareamento é efêmero. Guarde-o fora do repositório, no arquivo:

```text
~/.config/htrbench/molab-token
```

com permissão restrita:

```bash
mkdir -p ~/.config/htrbench
umask 077
printf '%s' '<token>' > ~/.config/htrbench/molab-token
chmod 600 ~/.config/htrbench/molab-token
```

`~/.config/htrbench/` fica fora do git. A pasta `.secrets/` também está no
`.gitignore` para quem preferir guardar a credencial dentro do checkout, mas a
localização recomendada é `~/.config/htrbench/`. O token aparece nos comandos
apenas como `--token-file <path>`: o conteúdo nunca é lido, impresso ou
versionado.

## Fluxo do agente

O agente descobre a sessão, acompanha o **Status** e coleta os artefatos. Os
cliques em **1. Preparar ambiente** e **2. Rodar** são do humano: são
`mo.ui.run_button` e não há como setar o valor do botão headless pelo
`marimo pair execute`. O binário `marimo` precisa estar no `PATH` do agente
para os comandos `pair list` e `pair execute`.

Com URL e token em mãos:

```bash
marimo pair list --url <url> --token-file ~/.config/htrbench/molab-token
```

1. Abra o notebook único pela URL da sessão (o `notebook_id` vem do
   `pair list`).
2. Peça ao humano para clicar em **1. Preparar ambiente** com os parâmetros
   default: clone da branch `main`, `uv sync --group ml --locked`, setup do
   ambiente isolado do Paddle (`scripts/setup_paddle_env.sh`, que cria
   `.venv-paddle`), dataset se ausente e download do checkpoint
   `Qwen/Qwen3-VL-8B-Instruct`. O setup mede e reporta separadamente
   `clone_seconds`, `deps_seconds`, `paddle_env_seconds`, `dataset_seconds`,
   `weights_seconds` e o total, em `results/<run_id>/setup.log`.
3. Peça ao humano para clicar em **2. Rodar**. O default é o smoke de 20 linhas
   do Qwen na GPU: `benchmark --model qwen --level lines --samples 20 ...`. O
   processo começa em segundo plano com `start_new_session=True` e devolve o
   controle na hora. Qualquer subcomando do CLI pode ser usado mudando `command`
   e `arguments`; os placeholders `{run_id}` e `{repo}` são substituídos sem
   editar o arquivo. Quando o comando é `benchmark --model paddleocr` ou
   `paddle-parity`, o notebook usa `.venv-paddle/bin/python`; os demais
   (TrOCR, Qwen, `data`, `metrics`, `collect`) usam `.venv/bin/python`.
4. Acompanhe a célula **Status** (atualização automática): estado
   (`not started`/`running`/`finished`/`failed`), tempo decorrido, fim do log e
   erros. O exit code é gravado em `results/<run_id>/run.exit` quando o
   processo termina.
5. Traga os artefatos para o checkout versionado:

   ```bash
   uv run htrbench collect \
     --url <url> \
     --token-file ~/.config/htrbench/molab-token \
     --run-id <run_id>
   ```

   O coletor executa `marimo pair execute` no kernel pareado, recebe
   `manifest.json`, `predictions.parquet`, `run.log` e, quando existir,
   `setup.log` em base64, valida o sha256 de cada um e só então escreve em
   `results/<run_id>/`. Os três primeiros são obrigatórios; `setup.log` é
   opcional. Se qualquer checksum divergir, o comando falha e não deixa arquivo
   parcial.

## Experimento zero-shot v2 (15 runs)

O entry point batch é [`notebooks/zero_shot_v2.py`](../notebooks/zero_shot_v2.py).
Ele usa o mesmo clone/setup do `molab.py`, mas roda o plano do #50 em
sequência, chamando o CLI (não duplica modelos nem calcula métricas). O plano
e os comandos ficam em `src/htrbench/zero_shot_v2.py`.

- Setup uma vez: clone da branch, `uv sync --group ml --locked`,
  `.venv-paddle`, dataset e pesos TrOCR/Qwen; o Paddle baixa no primeiro run.
- `group` (`all`, `paddle`, `paddle-cpu`, `paddle-gpu`, `trocr`, `qwen-4b`,
  `qwen-8b`) divide a sessão de 12 h; `force` refaz runs completos.
- O batch pula automaticamente runs com `manifest.json` + `predictions.parquet`
  + `run.exit == 0`.
- Cada run grava `results/zs-v2-<model>-<level>-<device>/` com manifest,
  parquet, `run.log`, `run.pid`, `run.start` e `run.exit`; o log do batch fica
  em `results/zero-shot-v2-batch.log`.
- Coleta: `uv run htrbench collect --run-id <run_id>` para cada run; depois
  `evaluate` local. O notebook não agrega.

## Métricas

As métricas são calculadas localmente a partir do parquet coletado:

```bash
uv run htrbench metrics --predictions results/<run_id>/predictions.parquet \
  --output results/<run_id>
```

O notebook não calcula CER, WER, EM nem custo; ele só roda o CLI.

## Ambiente isolado do Paddle e paridade

O Paddle não vive no `.venv` principal. O `paddlex` da linha `paddleocr` 3.5
fixa `numpy<2.4` e `opencv-contrib-python`, que conflitam com o
`numpy>=2.4.6`/`opencv-python-headless` do ambiente principal. Por isso o setup
do molab roda `scripts/setup_paddle_env.sh` sem passo manual e cria
`.venv-paddle` a partir de `envs/paddle/requirements.txt`, com
`paddleocr==3.8.0`, `paddlex==3.8.0`, `transformers==5.27.0` e
`torchvision==0.29.2`. O `paddlex` 3.8 é o primeiro a registrar
`PP-OCRv6_medium_rec`; o `transformers` 5.27 é a primeira versão verificada com
a arquitetura `pp_ocrv6_small_rec`, e o `torchvision` é exigido pelo processor
do Hugging Face.

CPU e GPU compartilham os requirements comuns; o script escolhe o wheel do
Paddle em uma chamada `uv pip install --index-url ...` separada. `CPU` usa
`paddlepaddle==3.2.1` do índice `stable/cpu/`; GPU usa
`paddlepaddle-gpu==3.2.1` do índice `stable/cu129/` (o `cu126` não tem kernels
para a RTX Pro 6000 Blackwell, `sm_120`). A variável
`HTRBENCH_PADDLE_VARIANT` (`auto`|`cpu`|`gpu`, default `auto`) decide, e `auto`
só escolhe GPU quando `nvidia-smi -L` funciona; sem o binário ou com falha,
cai para CPU. `HTRBENCH_PADDLE_PADDLE_INDEX` e
`HTRBENCH_PADDLE_PADDLE_PACKAGE` sobrescrevem índice e pacote.

O script faz quatro chamadas `uv` ordenadas: `venv`, instalação dos
requirements comuns, wheel do Paddle da variante e instalação editável do
repo.

Localmente, os mesmos alvos existem no `Makefile`:

```bash
make paddle-env       # cria/atualiza .venv-paddle
make paddle-parity    # compara os engines paddle e transformers
```

`make paddle-parity` falha com mensagem clara se `.venv-paddle/bin/python` não
existir; rode `make paddle-env` antes.

O smoke de paridade usa o mesmo recorte de palavra e linha nos dois engines,
com a mesma amostragem/seeds do `benchmark`, e exige igualdade exata de string.
O relatório fica em `results/paddle-parity/parity.json`; qualquer divergência
faz o comando sair com código diferente de zero e precisa entrar no protocolo
antes de comparar com os números v1.

O `manifest.json` de cada run do Paddle registra `device`, `engine` e
`paddleocr_version`; CPU e GPU compartilham o mesmo caminho de código.

## Solução de problemas

- **O item de pareamento não aparece.** No molab 0.25.2 ele fica atrás de
  **Settings → Labs → External Agents**; marque a opção e recarregue a página.
  O item então aparece no menu **☰** (Actions) do próprio notebook, logo abaixo
  do header do molab, como **Connect your agent** (o texto dos docs mais novos
  é “Pair with an agent”). Não é o menu **Share / Save a copy** do header.
- **`marimo` não está no PATH.** O agente precisa do binário para
  `pair list`/`pair execute`; instale com `uv tool install marimo`. `uvx
  marimo@latest` executa o CLI, mas não deixa `marimo` no PATH.
- **O token some ou está mascarado.** Use o botão de copiar ao lado do token
  mascarado na modal e grave direto no arquivo com modo 600; não cole o token
  no chat, na issue ou no notebook.
- **`pair list` devolve `notebook_id: null`.** Com um único notebook aberto,
  use `--url` sozinho no `pair execute` (ou `--session` com o `session_id`
  listado). O `session_id` muda quando o kernel reinicia.
- **O kernel reiniciou ou desconectou.** O `pair list` mostra uma sessão nova.
  Runs já coletados em `results/<run_id>/` permanecem válidos; o `run.exit` e o
  `run.log` do run antigo ficam no sandbox.
- **A branch clonada é a `main`.** O default do notebook é `branch=main`. Para
  testar o código de um PR, troque o campo **Branch** na célula de parâmetros
  antes do setup, sem editar o arquivo. Em `fine_tune_qwen.py` o campo
  `branch` existia, mas não estava no `mo.vstack`; se ele não aparecer, o setup
  clona `main` silenciosamente. Confira o clone e, se preciso, corrija pelo
  kernel (ver abaixo).

## Lições do treino 8B (#16)

- **Preflight do clone.** Antes de treinar, confirme
  `git -C /tmp/bressay-htr-bench rev-parse --abbrev-ref HEAD` (tem que ser a
  branch do run) e a existência de `configs/treino/<config>.yaml`. Se o setup
  clonou `main`, rode
  `git fetch origin <branch> && git reset --hard FETCH_HEAD` pelo
  `marimo pair execute` e só então inicie o treino.
- **`HF_TOKEN`.** O notebook carrega `HF_TOKEN` do ambiente do kernel
  (painel **Secrets**) e, se ausente, lê `/marimo/.env`; o valor é injetado no
  ambiente do subprocesso de treino e aparece redigido nos logs. Sem o token, o
  upload dos checkpoints ao repo privado falha.
- **Publicação.** O treino grava `results/<run_id>/export/`, mas não faz
  upload. O botão **3. Publicar export** roda
  `hf upload <repo público> results/<run_id>/export . --repo-type model`;
  confira o `README.md` (model card) no repo público.
- **Trilha melhor-esforço (#17).** Em `fine_tune_qwen.py`, selecione o modelo
  `qwen-8b` e a trilha `melhor-esforco` para usar
  `configs/treino/qwen_8b_melhor_esforco.yaml` (mistura de 60.000 linhas e
  seleção por CER macro). A sessão de 12 h pode terminar no meio da época:
  reinicie o kernel, clique em **1. Preparar ambiente** e depois em
  **2. Treinar** com **Retomar** ligado; o `--resume` continua em
  `batch_in_epoch` a partir do checkpoint privado.
- **Setup longo.** `uv sync --group ml --locked` pode passar do timeout do
  `pair execute`; rode em segundo plano (`Popen` + log) e acompanhe o log em
  vez de repetir o comando.

## O que não persiste

- O notebook é o único arquivo sincronizado; `src/`, `configs/`, `Makefile` e
  `uv.lock` vêm do clone feito pelo notebook.
- Dataset e pesos não são versionados: continuam vindo da fonte oficial, do HF
  Hub ou do Drive. O gatilho de decidir por um espelho privado é o tempo de
  setup medido em `setup.log`.
- A sessão dura até 12 h e é desligada após 90 min ociosa. Rode o coletor
  antes de encerrar; os arquivos versionados ficam em `results/<run_id>/`.

## Dependências e ambiente

- Sempre use `uv sync --group ml --locked`; o `uv.lock` é a fonte das versões.
- O Paddle só é instalado no `.venv-paddle` por `scripts/setup_paddle_env.sh`
  (pins de `envs/paddle/requirements.txt`). Não adicione `paddleocr`,
  `paddlepaddle` ou `paddlex` ao `.venv` principal.
- Não instale pacotes manualmente no notebook: o ambiente do molab pode
  divergir do CI e do checkout local.
- O `make data` usa a URL oficial do Google Drive. O adapter de download fica
  em `src/htrbench/dataset.py`; se o `gdown` mudar a API outra vez, o teste
  `TestDriveDownload` em `tests/test_dataset.py` deve falhar antes do smoke.
