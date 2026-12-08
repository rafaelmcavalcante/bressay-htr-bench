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

- O grupo `paddle` em `[dependency-groups]` é substituído por um ambiente
  isolado próprio: `envs/paddle/requirements.txt` (pins exatos de `paddleocr`,
  `paddlepaddle`, `paddlex`, `transformers`, `numpy`, `opencv-contrib-python` e
  `torch`) criado por `scripts/setup_paddle_env.sh` em `.venv-paddle`. Nada
  disso entra em `dependencies` nem no `.venv` principal.
- O motivo é de resolução: o `paddlex` da linha `paddleocr` 3.5 fixa
  `numpy<2.4` e arrasta `opencv-contrib-python`; o ambiente principal mantém
  `numpy>=2.4.6` e `opencv-python-headless` e não pode ser rebaixado.
- O script honra `HTRBENCH_PADDLE_VENV`, `HTRBENCH_PADDLE_REQUIREMENTS`,
  `HTRBENCH_PADDLE_REPO` e `HTRBENCH_PADDLE_PYTHON_VERSION`, falha alto sem
  `uv` e é idempotente. O `Makefile` ganha `paddle-env` e `paddle-parity`; o
  smoke de paridade roda no Python do ambiente isolado.
- O setup do molab chama o script automaticamente e registra
  `paddle_env_seconds` em `setup.log`; o comando `benchmark --model paddleocr`
  e o `paddle-parity` usam `.venv-paddle/bin/python`, os demais seguem no
  `.venv` principal.
- O ambiente principal continua sem `paddlepaddle`; o CI segue só com core +
  dev.
