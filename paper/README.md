# Artigo IEEE — HTR no BRESSAY

Fonte do artigo do TCC, versionada junto com o código. O artigo antigo
(`/home/rafael/Documents/tcc/tcc_artigo`) fica como histórico e não é fonte de
verdade.

## Estrutura

```
paper/
  main.tex              # IEEEtran, conferência
  preamble.tex          # pacotes e configuração
  references.bib        # bibliografia
  sections/             # uma seção por arquivo
  STATUS.md             # o que está feito, pendente e o alvo de cada versão
  CLAIMS.md             # ledger: afirmação numérica -> run de origem
```

## Compilar

```bash
cd paper
latexmk -pdf main.tex
```

Para limpar:

```bash
latexmk -C
```

## Regras

- Nenhum número de resultado é digitado sem uma linha correspondente em
  `CLAIMS.md`.
- Tabelas e figuras finais vêm do comando de geração (#20). As tabelas atuais
  são temporárias e trazem `% fonte:` no `.tex`.
- Seções com resultado pendente não entram no PDF; ficam comentadas em
  `main.tex` e listadas em `STATUS.md`.
