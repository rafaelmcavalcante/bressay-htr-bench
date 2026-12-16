# Termos do BRESSAY para imagens em publicação

Status: verificado em 2026-12-16 (issue #79).

## Fonte verificada

- `README.md` do dataset BRESSAY, seção **Terms of Usage**, lido no dataset local
  em `/home/rafael/Documents/tcc/bressay` (o dataset não é versionado).
- SHA-256 do `README.md` verificado:
  `1301f45054cb4c1f311456f767b021cbe02652aba9342664b108706d03c287af`.

Trecho relevante:

> The BRESSAY dataset may be used for non-commercial research and teaching
> purposes only. If you are publishing scientific work based on the BRESSAY
> dataset, we request you to include a reference to our paper:
>
> - Neto, A.F.S., Bezerra, B.L.D., Araujo, S.S., Souza, W.M.A.S., Alves, K.F.,
>   Oliveira, M.F., Lins, S.V.S., Hazin, H.J.F., Rocha, P.H.V., Toselli, A.H.:
>   BRESSAY: A Brazilian Portuguese Dataset for Offline Handwritten Text
>   Recognition. In: 18th International Conference on Document Analysis and
>   Recognition (ICDAR). Springer, Athens, Greece (9 2024).
> - Neto, A.F.S., Bezerra, B.L.D., Araujo, S.S., Souza, W.M.A.S., Alves, K.F.,
>   Oliveira, M.F., Lins, S.V.S., Hazin, H.J.F., Rocha, P.H.V., Toselli, A.H.:
>   ICDAR 2024 Competition on Handwritten Text Recognition in Brazilian Essays –
>   BRESSAY. In: 18th International Conference on Document Analysis and
>   Recognition (ICDAR). Springer, Athens, Greece (9 2024).

## Veredito

Uso não comercial e de ensino; para publicação científica os termos pedem a
citação dos artigos do BRESSAY. Reproduzir poucos recortes do dataset embutidos
nos PDFs gerados pelo artigo é compatível com esse uso, desde que o dataset em si
não seja redistribuído. Portanto:

- Os PDFs em `paper/generated/visuals/` podem embutir um número mínimo de
  recortes (um por nível na figura de amostras e um por exemplo qualitativo).
- Nenhuma imagem do dataset é commitada fora desses PDFs gerados; o dataset
  continua fora do git.
- O artigo cita os dois trabalhos do BRESSAY acima.
- O `manifest.json` de `paper/generated/visuals/` registra fonte, SHA-256,
  veredito, citações e a seleção auditável de cada recorte.

## Fallback restritivo

Se os termos forem restritivos ou mudarem, o comando suporta explicitamente o
modo sem imagens:

```bash
htrbench visuals build --license-policy restrictive ...
```

Nesse modo, as duas figuras são geradas como layout esquemático/tabela, sem ler
nem embutir imagens do dataset (`fallback: true`,
`license.fallback_mode: "schematic_no_dataset_images"`), e o manifesto registra
o fallback. O dataset nem precisa existir no disco para esse modo.
