# 0012 — Stack de engenharia

Status: aceito (2026-12-06)

## Contexto

O trabalho estava em quatro notebooks marimo de 18 a 79 células, misturando
download de dataset, carregamento de modelo, benchmark e gráficos. Rodar
qualquer coisa exigia abrir o navegador, e o agente precisava editar o arquivo
local e o pesquisador puxar para o molab. O molab oferece GPU RTX Pro 6000 de
96 GB gratuita, sessões de 12 h, espelhamento de repositório do GitHub e
`marimo pair` para agentes.

## Decisão

- Núcleo em pacote Python `htrbench` com CLI, configurado por YAML e executado
  com `uv run`; `uv.lock` versionado.
- marimo permanece apenas para análise e figuras exploratórias, lendo parquet.
- molab é hardware efêmero: o notebook é o único arquivo sincronizado; ele
  clona o repositório, roda `uv sync`, obtém dataset/pesos e executa o script.
  O controle pelo agente usa `marimo pair` e um único notebook parametrizado
  (ADR 0015). Não é ambiente de desenvolvimento.
- Resultados (`manifest.json`, `predictions.parquet`, `run.log`, `setup.log`)
  são versionados em git em `results/<run_id>/`. Dataset e pesos vivem no HF
  Hub ou no Drive, fora do repositório.
- Nenhum notebook é fonte de número publicado.

## Consequências

- Iteração barata por flags (`--only paddle --limit 50`).
- O agente trabalha no repositório normal, sem cópia manual entre máquinas.
- Sessões de 12 h exigem checkpoint frequente e retomada.
- Dataset e pesos não são versionados; só arquivos abaixo de 1 GB persistem no
  molab. Os resultados coletados voltam para `results/<run_id>/` no git, com
  sha256 validado pelo coletor (ADR 0015).

## Alternativas descartadas

- Continuar tudo em notebook: arquivo longo, difícil de revisar e de reproduzir.
- Scripts sem pacote: duplicação de carregamento de modelo e de métricas.
