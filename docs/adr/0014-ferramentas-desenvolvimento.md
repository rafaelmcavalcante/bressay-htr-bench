# 0014 — Ferramentas de desenvolvimento

Status: aceito (2026-12-06)

## Contexto

O esqueleto já tem `uv`, `ruff`, `mypy --strict` e `pytest`, mas roda só na
máquina local: não há CI, Makefile nem política para as dependências pesadas de
ML. O plano promete `make data` e `make bench`, e o fluxo de agentes depende de
comandos determinísticos em `docs/agents/workflow.json`.

## Decisão

- GitHub Actions em `pull_request` e `push` na `main`, CPU-only, Python 3.11 (o
  piso declarado). O job `check` roda `make install` e `make check`, ou seja,
  lock, lint, formatação, `mypy` e testes sem GPU.
- `Makefile` é a superfície de comando canônica (`install`, `test`, `test-file`,
  `test-all`, `test-gpu`, `lint`, `format`, `format-check`, `typecheck`,
  `check`); `workflow.json` delega para ele. `data` e `bench` falham
  explicitamente até as issues correspondentes.
- Stack pesada (torch, paddle, transformers) fica em grupos nomeados (`ml`,
  `paddle`, `analysis`) em `[dependency-groups]`, nunca em `dependencies`; as
  entradas são adicionadas quando a primeira lib chegar. O CI instala só core +
  dev. O core permanece leve.
- Sem `pre-commit`: `make check` e o CI cobrem o mesmo terreno.
- Sem MLflow/W&B, DVC ou codecarbon: manifest + parquet, HF Hub e molab já
  cobrem rastreio, dados e energia.
- Dependabot adiado; atualizações de `uv` ficam manuais enquanto o stack de GPU
  estiver pinado.
- `main` protegida: PR + check `check` verde, sem force-push, branch removida no
  merge.

## Consequências

- Todo PR nasce com lint, formatação, tipos e testes verificados.
- Testes que exigem GPU precisam do marcador `gpu` e ficam fora do alvo padrão;
  `make test-all` inclui.
- O CI não cobre o stack de ML; isso continua sendo responsabilidade do molab e
  do manifest de cada run.
- A formatação atual foi corrigida neste PR; a partir daqui, `ruff format
  --check` é gate.

## Alternativas descartadas

- `pre-commit`: segundo conjunto de configs, roda em arquivos staged e não
  substitui o CI.
- Matriz 3.11 + 3.13 agora: sem dor que justifique; a versão do molab entra
  quando for conhecida.
- Dependabot para `uv`: risco de quebrar compatibilidade CUDA por pouco ganho.
- MLflow/W&B: duplicam o manifest e adicionam serviço externo.

## Emenda (2026-12-08) — ambiente isolado do Paddle

- O grupo `paddle` **previsto** em `[dependency-groups]` não é criado: em vez
  dele há um ambiente isolado próprio, `envs/paddle/requirements.txt` (pins
  comuns de `paddleocr`, `paddlex`, `transformers`, `torchvision`, `numpy`,
  `opencv-contrib-python` e `torch`) criado por
  `scripts/setup_paddle_env.sh` em `.venv-paddle`. Nada disso entra em
  `dependencies` nem no `.venv` principal.
- O motivo é de resolução: o `paddlex` da linha `paddleocr` 3.5 fixa
  `numpy<2.4` e arrasta `opencv-contrib-python`; o ambiente principal mantém
  `numpy>=2.4.6` e `opencv-python-headless` e não pode ser rebaixado.
- CPU e GPU compartilham o mesmo `requirements.txt`; o wheel do Paddle é
  escolhido pelo script, que faz quatro chamadas `uv` ordenadas: `venv`,
  requirements comuns, `paddlepaddle==3.2.1` (índice `cpu/`) ou
  `paddlepaddle-gpu==3.2.1` (índice `cu129/`), e instalação editável do repo.
  `HTRBENCH_PADDLE_VARIANT` (`auto`|`cpu`|`gpu`, default `auto`) decide: `auto`
  usa GPU quando `nvidia-smi -L` funciona e cai para CPU em qualquer falha,
  inclusive quando o binário não existe. `HTRBENCH_PADDLE_PADDLE_INDEX` e
  `HTRBENCH_PADDLE_PADDLE_PACKAGE` sobrescrevem índice e specifier.
- O script também honra `HTRBENCH_PADDLE_VENV`, `HTRBENCH_PADDLE_REQUIREMENTS`,
  `HTRBENCH_PADDLE_REPO` e `HTRBENCH_PADDLE_PYTHON_VERSION`, falha alto sem
  `uv` antes de tocar em qualquer binário externo e é idempotente. O
  `Makefile` ganha `paddle-env` e `paddle-parity`; o smoke de paridade roda no
  Python do ambiente isolado e falha com mensagem clara se ele não existir.
- O setup do molab chama o script automaticamente e registra
  `paddle_env_seconds` em `setup.log`. A escolha do interpretador vem de
  `htrbench.molab_env.selects_isolated_python`: `paddle-parity` e
  `benchmark --model paddleocr` usam `.venv-paddle/bin/python`; os demais
  seguem no `.venv` principal.
- O ambiente principal continua sem `paddlepaddle`; o CI segue só com core +
  dev.

## Emenda (2026-12-08) — pins que carregam o PP-OCRv6

- O piso `transformers==5.8.0` não carrega o `PP-OCRv6_medium_rec`: o
  `paddlex` 3.5 não registra o modelo e o `transformers` 5.8 não reconhece a
  arquitetura `pp_ocrv6_small_rec`.
- Pins verificados: `paddleocr==3.8.0`, `paddlex==3.8.0`,
  `transformers==5.27.0` e `torchvision==0.29.2`. O processor do Hugging Face
  exige `torchvision`; sem ele o engine `transformers` falha ao construir.
- O engine `transformers` ignora `input_shape`; o harness aplica a largura
  antes da inferência, resize para a altura e largura alvo com padding à
  direita, para que `--input-shape` e o manifest sejam verdadeiros.

## Emenda (2026-12-10) — auditoria dos resultados publicados

- `tests/test_zero_shot_v2_publication.py` entra no `make check` e falha se uma
  linha publicada não tiver run/manifest rastreável, se um manifest estiver
  incompleto, se houver linha duplicada ou se a tabela divergir do agregado.
- A auditoria lê apenas artefatos versionados (`summary.csv`, `manifest.json` e
  parquets); não precisa de GPU nem de rede, então roda no CI CPU-only.
