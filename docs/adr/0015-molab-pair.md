# 0015 — Integração com o molab via marimo pair

Status: aceito (2026-12-07)

## Contexto

O notebook de verificação anterior (`molab_qwen_smoke.py`) tinha a branch e o
modelo fixos no código. Rodar outro modelo ou outro subcomando exigia editar o
arquivo, e cada run terminava com o pesquisador copiando `manifest.json`,
`predictions.parquet` e o log do sandbox para o checkout local. A cópia manual
não tem validação, perde o vínculo com o commit e não escala para treino
(#13–#17) nem para avaliação.

O molab oferece GPU RTX Pro 6000, sessões de 12 h e o recurso **Pair with an
agent** do marimo, que expõe uma URL de sessão e um token efêmero ao agente. O
`marimo pair execute` roda código no kernel do notebook sem passar pelo
navegador.

## Decisão

- `marimo pair` é o plano de controle do agente no molab: descobrir a sessão
  pareada, executar código no kernel e iniciar o CLI. O agente não depende de
  copiar texto entre máquinas.
- Um único notebook parametrizado, `notebooks/molab.py`, é o entry point. Os
  parâmetros (`branch`, `run_id`, `command`, `arguments`, `checkpoint`,
  `fetch_data`) têm defaults para o smoke do Qwen 8B de 20 linhas na GPU, e o
  mesmo arquivo roda qualquer subcomando do CLI sem edição.
- O setup mede clone, dependências, dataset e pesos separadamente e grava
  `results/<run_id>/setup.log`; o tempo é o gatilho para decidir sobre um
  espelho privado.
- O run começa em segundo plano (`Popen` com `start_new_session=True`), grava
  `run.log`, `run.pid`, `run.start` e, ao terminar, `run.exit`. A célula de
  status lê esses arquivos e mostra estado, tempo, log e erros; o kernel não
  bloqueia durante runs longos.
- O coletor `htrbench collect` pede ao kernel, via `marimo pair execute`, os
  três artefatos obrigatórios (`manifest.json`, `predictions.parquet`,
  `run.log`) e, quando existir, `setup.log`; decodifica o bundle base64, valida
  o sha256 de cada arquivo e só então escreve em `results/<run_id>/`. Checksum
  divergente é erro e nada é escrito; a ausência de `setup.log` não é erro.
- Métricas (CER, WER, EM, custo) são calculadas localmente, a partir do parquet
  coletado. O notebook não calcula métricas.
- O token de pareamento é uma credencial efêmera guardada fora do git, em
  `~/.config/htrbench/molab-token` (modo 600). O coletor recebe
  `--token-file <path>` e nunca lê o conteúdo. `.secrets/` também fica
  ignorado para quem preferir essa localização.
- Resultados (`manifest.json`, `predictions.parquet`, `run.log`, `setup.log`)
  são versionados em git em `results/<run_id>/`. Dataset e pesos continuam
  vindo da fonte oficial, do HF Hub ou do Drive, sem versionamento no
  repositório.

## Consequências

- Um único notebook cobre smoke e avaliação; o treino tem entry points finos
  por ferramenta (ver a emenda de 2026-12-10).
- O agente trabalha no checkout normal e o PR recebe evidência de uma sessão
  real (setup + smoke pareados) sem cópia manual.
- Runs longos podem ser acompanhados por polling sem derrubar a conexão do
  kernel; `run.exit` fecha o ciclo.
- O repositório deve continuar público para o clone no sandbox.
- O setup ainda baixa dataset e pesos a cada sessão; os tempos medidos decidem
  se vale manter um espelho privado no HF/Drive. Primeira medição real
  (2026-12-07, RTX Pro 6000 Blackwell): clone 0,37 s, dependências 105,79 s,
  dataset 279,16 s, pesos 40,15 s, total 425,46 s.
- A credencial não pode aparecer em chat, issue, log ou commit; o custo é uma
  etapa manual (abrir sessão, anexar GPU, gerar token) que permanece humana.

## Alternativas descartadas

- Manter notebooks por modelo/subcomando: duplicação e branch fixa no código.
- Copiar artefatos pelo navegador: sem checksum, sem vínculo com o commit e
  dependente do pesquisador no meio do run.
- Coletar via `scp`/Drive do sandbox: mais um download manual e nenhuma
  validação de integridade.
- Calcular métricas no notebook: duplica a lógica do pacote e enfraquece o
  manifest do CLI como fonte dos números publicados.
- Guardar o token em variável de ambiente ou no comando: vaza em `ps` e em
  logs. O arquivo com modo 600 é o menor risco operacional.

## Emenda (2026-12-10): notebooks de treino por ferramenta

O treino do #13-#17 não reutiliza o notebook parametrizado de smoke/avaliação.
Cada ferramenta tem um entry point fino próprio no molde do `zero_shot_v2.py`:
`notebooks/fine_tune_paddle.py`, `notebooks/fine_tune_trocr.py` e
`notebooks/fine_tune_qwen.py`. Eles clonam a branch, rodam
`uv sync --group ml --locked`, preparam `.venv-paddle` quando necessário,
baixam dataset/pesos, chamam `htrbench train` em segundo plano e mostram o
status. O notebook **não** treina nem calcula métricas inline; o run grava
`manifest.json`, `history.jsonl`, `run.log`, `run.exit` e o checkpoint
exportado em `results/<run_id>/`, e expõe `resume` e `force` para a sessão de
12 h.

O coletor `htrbench collect` passa a aceitar o conjunto de treino
(`manifest.json`, `history.jsonl`, `run.log`, `run.exit` e `setup.log`
opcional) sem exigir `predictions.parquet`; o perfil é escolhido pelo campo
`command` do manifest e o sha256 continua sendo validado antes de qualquer
escrita. A parte de treino em si permanece fora deste ADR: o notebook é só o
plano de controle, e a receita vive em `configs/treino/`.
