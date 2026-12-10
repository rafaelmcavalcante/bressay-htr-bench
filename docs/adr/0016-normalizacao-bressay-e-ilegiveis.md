# 0016 — Normalização BRESSAY e amostras ilegíveis

Status: aceito (2026-12-10)

## Contexto

A avaliação zero-shot v1 usava uma limpeza que não seguia a convenção
documentada do BRESSAY: `@@???@@` era tratado como forma fixa, o markup podia
atravessar quebra de linha, o dehyphenation unia hífen + espaço (não só hífen +
quebra de linha) e referências que ficavam vazias continuavam sendo pontuadas.
Isso contaminava EM, EM@80%, CER e WER com artefatos de anotação, não com erro
de reconhecimento. O v1 também não expunha um estrato que removesse as amostras
com trecho ilegível, então não era possível ver se a conclusão dependia delas.

## Decisão

- **Limpeza por linha.** Inserções `##...##` e `$$...$$` são desembrulhadas;
  riscos `--...--` e ilegíveis `@@\?*@@` são removidos. Cada markup fica
  limitado à sua própria linha: um marcador sem fechamento não engole o texto
  da linha seguinte.
- **Dehyphenation de parágrafo.** Só em parágrafo, e só quando o hífen é seguido
  de quebra de linha (`-\s*\n\s*`). Hífen legítimo seguido de espaço dentro da
  linha não é unido. Palavra e linha não recebem dehyphenation.
- **Caixa baixa na métrica principal.** A comparação continua case-insensitive;
  uma visão case-sensitive, se reportada, é sensibilidade e não substitui o
  número principal.
- **Referências vazias.** A amostra não é removida do conjunto. Se a referência
  fica vazia depois da limpeza, ela sai da métrica principal e entra na contagem
  de descartadas (`discarded.empty_reference`), que aparece no resultado. As 6
  referências vazias do conjunto principal (5 palavras e 1 linha) explicam as
  bases de 995 palavras e 999 linhas; os 400 parágrafos não perdem amostra.
- **Trecho ilegível.** Cada amostra avaliada carrega `has_illegible` conforme a
  presença de `@@\?@@` na referência bruta. O trecho é removido da referência,
  mas a amostra permanece no conjunto. O número principal é `stratum=all`;
  `stratum=no_illegible` remove exatamente as amostras marcadas e é a
  sensibilidade.
- **Agregado.** `summary.csv` e manifest registram `stratum` e a contagem de
  descartadas por nível. O v1 é re-pontuado com este normalizador, sem inferência
  nova, como tabela de sensibilidade; o v2 é a baseline publicada.

## Consequências

- Os números do v1 e do v2 não são diretamente comparáveis sem passar pela
  tabela de sensibilidade; a diferença de protocolo é explicada em
  `docs/protocolo-zero-shot-v2.md`.
- Toda afirmação sobre ilegível precisa declarar o estrato. `stratum=all` é o
  número principal; `stratum=no_illegible` responde se a conclusão muda sem o
  trecho que o anotador não leu.
- Referências vazias não entram em nenhum dos dois estratos principais, mas a
  contagem de descartadas continua visível para auditoria.
- A mudança é coberta por testes de mesa com exemplos reais do BRESSAY e pela
  auditoria de publicação (`tests/test_zero_shot_v2_publication.py`).

## Alternativas descartadas

- Manter `@@???@@` como forma fixa: perpetua um artefato de anotação que o v1
  já publicava como erro de modelo.
- Remover a linha/parágrafo inteiro quando há ilegível: reduziria a amostra e
  misturaria ausência de anotação com dificuldade de reconhecimento. O estrato
  `no_illegible` mede o efeito sem tirar a amostra da tabela principal.
- Pontuar referência vazia: qualquer predição vira erro contra um gabarito que
  não existe; a contagem de descartadas é a informação correta.
