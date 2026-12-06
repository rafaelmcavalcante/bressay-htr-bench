# 0010 — Granularidade respeitada por arquitetura

Status: aceito (2026-12-06)

## Contexto

Na versão anterior o TrOCR recebeu recortes de parágrafo, apesar de ter sido
treinado em linhas. O resultado agregado de 1,41% de EM misturou dois efeitos:
modelo fora de domínio e input fora da arquitetura. O mesmo vale para o
recognizer do Paddle, que foi alimentado por um pipeline com detector em
recortes de palavra — o detector erra ou devolve vazio nesse cenário.

## Decisão

- TrOCR é avaliado em linhas (e palavras); em parágrafo, só como **pipeline**
  detector + segmentação + TrOCR por linha.
- O recognizer do Paddle é chamado diretamente (`TextRecognition`) nos recortes
  de palavra e linha; o pipeline completo (det+rec) só é usado em página
  inteira.
- Célula não aplicável é registrada como **N/A**, nunca preenchida por proxy.

## Consequências

- Os números da versão anterior mudam, e a mudança é explicada no texto como
  correção de protocolo.
- A tabela por nível passa a ter N/A legítimos, o que precisa ser explicado na
  legenda.

## Alternativas descartadas

- Manter o protocolo anterior para preservar comparabilidade: perpetua um erro
  metodológico.
