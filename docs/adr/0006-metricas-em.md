# 0006 — Nomes e definição das métricas

Status: aceito (2026-12-06)

## Contexto

O texto anterior chamava de "Word Accuracy" a proporção de transcrições
exatamente iguais ao gabarito. Em OCR e reconhecimento de fala, "word accuracy"
normalmente significa `1 - WER`, uma métrica em nível de palavra — o que gera
ambiguidade e convite a erro de revisão.

## Decisão

Renomear para **EM (exact match)** e **EM@80%**, mantendo o rótulo antigo entre
parênteses uma única vez, na seção de metodologia, para continuidade com a
versão anterior. CER, WER, distância de Levenshtein e similaridade permanecem
com os nomes usuais.

## Consequências

- A comparação direta com números já publicados do texto anterior exige nota de
  rodapé.
- Fica explícito que EM é uma métrica de amostra inteira, não de palavra.

## Alternativas descartadas

- Manter "Word Accuracy": ambíguo para revisores.
- Reportar `1 - WER` como word accuracy adicional: mais uma métrica sem
  contribuição para a tese.
