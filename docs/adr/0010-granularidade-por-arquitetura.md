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

## Emenda (2026-12-07) — parágrafo como pipeline

- O pipeline do PaddleOCR (detector + recognizer) passa a ser válido no nível
  de parágrafo, não só em página inteira. O recognizer continua sendo avaliado
  isoladamente em palavra e linha.
- O TrOCR em parágrafo usa `TextDetection` do Paddle + ordenação de leitura +
  warp de cada polígono + TrOCR por linha. O modelo isolado continua restrito a
  palavra e linha.
- O caminho de parágrafo é rotulado `mode=pipeline` no manifest e no agregado,
  distinto de `mode=isolated`; o Qwen em parágrafo continua isolado.
- A normalização de parágrafo dehyphena `(\w)-\s+` na referência e na predição,
  porque o BRESSAY preserva hífens de quebra de linha. Palavra e linha não
  mudam.
- O custo de um run de parágrafo não usa `crops_per_page` de linhas; reporta
  `per_1000_pages` como `N/A` ou usa um `paragraphs_per_page` explícito.

| Modelo | Palavra/linha | Parágrafo | Rótulo no agregado |
| --- | --- | --- | --- |
| PaddleOCR | recognizer isolado | pipeline detector + recognizer | `isolated` / `pipeline` |
| TrOCR | TrOCR isolado | detector Paddle + ordem de leitura + warp + TrOCR por linha | `isolated` / `pipeline` |
| Qwen 4B/8B | VLM isolado | VLM isolado | `isolated` |

O agregado zero-shot distingue `mode=isolated` de `mode=pipeline` no
`summary.csv` e no manifest; a versão crua (sem dehyphenation) dos parágrafos
fica registrada como sensibilidade, ao lado da versão normalizada.

## Emenda (2026-12-08) — engine `transformers`, device e paridade

- O PaddleOCR roda com o engine `transformers` por padrão; `paddle` continua
  aceito para o smoke de paridade e para reproduzir runs antigos. A escolha
  chega ao `TextRecognition` e ao `PaddleOCR` sem mudar o caminho de código.
- CPU e GPU usam o mesmo caminho; `device` é repassado sem tradução. Cada
  manifest registra `device` (o valor pedido), `engine` e
  `paddleocr_version`, além das chaves anteriores.
- O engine `transformers` exige o ambiente isolado do Paddle (ADR 0014), com
  `transformers==5.27.0` e `torchvision==0.29.2` (o piso 5.8.0 não carrega o
  PP-OCRv6): o `paddlex` da linha 3.8 fixa `numpy<2.4` e
  `opencv-contrib-python`, que conflitam com o
  `numpy>=2.4.6` e o `opencv-python-headless` do ambiente principal. CPU e GPU
  compartilham os requirements comuns; o wheel do Paddle é selecionado pelo
  script de setup.
- O smoke de paridade (`htrbench paddle-parity`) compara a saída crua dos dois
  engines em recortes de palavra e linha, com a mesma amostragem por nível e
  seed do `benchmark`. Igualdade exata de string é o contrato: qualquer
  diferença é escrita em `parity.json` e o comando sai com código diferente de
  zero.
- Se a paridade não for exata, a diferença entra no protocolo e os números v1
  do Paddle deixam de ser comparáveis; a troca de engine não pode ser
  apresentada como continuidade silenciosa.
