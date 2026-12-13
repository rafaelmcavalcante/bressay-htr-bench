# Status do artigo — ticket #21

Alvo: **terça-feira, 15/12/2026**, PDF parcial limpo para o orientador.
Ticket: #21 (Tier 0). Branch: `docs/21-ieee-paper`.

## Decisões

- Artigo em `paper/`, IEEEtran conferência, até 20 páginas; o antigo
  (`../tcc_artigo`) fica como histórico.
- Título: *Avaliação de abordagens de OCR para reconhecimento de textos
  manuscritos em português: acurácia, adaptação ao domínio e custo-benefício*.
- Trilha adaptada: Paddle (recognizer) + Qwen 4B/8B. **TrOCR não será
  adaptado**; entra apenas no zero-shot e nas ameaças à validade.
- Versão de terça: PDF limpo só com o que fechou; pendências ficam neste
  arquivo, não no PDF.
- Tabelas: montadas à mão a partir dos CSVs/manifests nesta rodada, com
  comentário de fonte; o #20 substitui pela geração automática.
- Números no texto: cada afirmação numérica rastreia para um run em
  `CLAIMS.md`.
- Seções 4–6 estão com `\input` comentado em `main.tex` até fecharem.

## Feito (13/12)

- Esqueleto `paper/`: `main.tex`, `preamble.tex`, `references.bib`, `sections/`.
- Seção 1 (Introdução), 2 (Trabalhos relacionados) e 3 (Metodologia).
- Tabelas 1–4: splits, amostras, modelos/granularidade, receitas de adaptação.
- `CLAIMS.md` e este `STATUS.md`.

## Pendente

| Item | Dono | Entra na terça? |
|---|---|---|
| 4.1 zero-shot (3 famílias × 3 níveis) | #21 | sim |
| 4.2 adaptação controlada (Paddle + Qwen 4B/8B) | #21 | sim |
| Pareados adaptado × zero-shot | #21 | sim (rodar `htrbench metrics --compare`) |
| 4.5 custo parcial (latência/energia/US$ por recorte) | #21 | sim |
| 4.3 pré-processamento | #18/#41 | não (stub) |
| 4.4 resolução | #18/#9 | não (stub) |
| 4.6 página inteira e apêndice | #19 | não (stub) |
| Qwen 8B melhor-esforço (#17) | #17 | se fechar a tempo |
| Tabelas/figuras automáticas | #20 | substitui as tabelas temporárias |
| Ameaças à validade, conclusão, abstract com números | #21 | sim |

## Riscos

- **Paddle FT fraco** (CER 0,801; EM 0,4%): reportar como resultado, não
  esconder; discutir receita/arquitetura e linha longa.
- **TrOCR sem FT**: declarar como limitação de orçamento; não comparar
  adaptação do TrOCR com as demais.
- **#17 e #18**: se não fecharem, a versão de terça sai sem melhor-esforço nem
  matriz; o claim de custo-benefício fica restrito ao que existe.
- **Custo end-to-end** depende do #19; na terça, reportar custo por recorte e
  declarar a ausência do custo por página.

## Compilar

```bash
cd paper
latexmk -pdf main.tex
```
