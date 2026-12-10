# Protocolo zero-shot v2

Status: publicado (2026-12-10)

O v1 continua no repositório como histórico (`results/zero-shot/` e
`results/zs-*`). O v2 é a baseline que o artigo passa a citar: os 15 runs em
`results/zs-v2-*` e o agregado em `results/zero-shot-v2/`. A tabela de
sensibilidade re-pontua as predições do v1 com o normalizador novo, sem rodar
inferência, em `results/zero-shot-v1-rescored/`.

## Por que os números mudaram

Quatro correções de protocolo, registradas no ADR 0016 e nas emendas dos ADR
0010 e 0014, separam o v2 do v1:

1. **Normalização BRESSAY.** O v1 tratava `@@???@@` como forma fixa, deixava o
   markup atravessar quebra de linha e dehyphenava hífen seguido de espaço.
   Agora inserções `##...##` e `$$...$$` são desembrulhadas, riscos `--...--` e
   ilegíveis `@@\?*@@` são removidos dentro da própria linha, e o dehyphenation
   só une hífen + quebra de linha. A regra de parágrafo vale apenas para
   parágrafo; palavra e linha não mudam.
2. **Referências vazias.** Referências que ficam totalmente vazias depois da
   limpeza saem da métrica principal. São 6 no total (5 palavras e 1 linha), o
   que explica as bases de 995 palavras, 999 linhas e 400 parágrafos, com 379
   parágrafos no estrato `no_illegible`. O v1 pontuava essas amostras.
3. **Limites de geração.** O Qwen deixa o cap fixo de 256 tokens e passa a usar
   cap por nível, calibrado pelo maior tokenizado da amostra, com controle de
   repetição. O TrOCR passa de 20 para 256 tokens. Menos truncamento muda
   principalmente linha e parágrafo.
4. **Paddle com engine `transformers` e device.** O v1 rodava o Paddle só em
   CPU, no engine `paddle`, e não registrava `device` nem `engine`. O v2 roda o
   mesmo engine `transformers` em CPU e GPU, mantém `input_shape` 3×48×320 e
   registra a limitação de linha longa. CPU e GPU do Paddle coincidem na
   acurácia publicada; `device` é um eixo de custo, não de qualidade.
5. **Agregação por device e estrato.** O `summary.csv` do v2 tem `device` e
   `stratum`. O número principal é `stratum=all`; `stratum=no_illegible` é a
   sensibilidade que remove as amostras com trecho ilegível, sem tirá-las do
   conjunto.

A tabela de sensibilidade do v1 isola o efeito da normalização: ela usa as
mesmas predições do v1 e aplica só a normalização e a exclusão de referências
vazias do ADR 0016, sem inferência nova. As diferenças entre v1 re-pontuado e
v2 vêm das demais correções (geração, engine/device e o novo conjunto de runs),
não de um novo sorteio — os dois usam as mesmas 2.400 amostras de
`results/zero-shot/samples.jsonl`, no split `test`.

## Tabela principal

Cada linha aponta para o run que a produziu. `n` é o número de amostras
avaliáveis no estrato; `Modo` distingue `isolated` de `pipeline`; EM, EM@80 e
CER aparecem como proporção com IC 95% por cluster bootstrap na página.

<!-- table: zero-shot-v2-main -->
| Modelo | Nível | Device | Estrato | Modo | n | EM (IC 95%) | EM@80 (IC 95%) | CER (IC 95%) | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PaddleOCR | palavra | cpu | all | isolated | 995 | 0.212 (0.181–0.243) | 0.397 (0.356–0.439) | 0.425 (0.394–0.456) | `zs-v2-paddleocr-words-cpu` |
| PaddleOCR | palavra | cpu | no_illegible | isolated | 995 | 0.212 (0.181–0.243) | 0.397 (0.356–0.439) | 0.425 (0.394–0.456) | `zs-v2-paddleocr-words-cpu` |
| PaddleOCR | palavra | gpu | all | isolated | 995 | 0.212 (0.181–0.243) | 0.397 (0.356–0.439) | 0.425 (0.394–0.456) | `zs-v2-paddleocr-words-gpu` |
| PaddleOCR | palavra | gpu | no_illegible | isolated | 995 | 0.212 (0.181–0.243) | 0.397 (0.356–0.439) | 0.425 (0.394–0.456) | `zs-v2-paddleocr-words-gpu` |
| PaddleOCR | linha | cpu | all | isolated | 999 | 0.001 (0.000–0.003) | 0.010 (0.004–0.017) | 0.983 (0.976–0.989) | `zs-v2-paddleocr-lines-cpu` |
| PaddleOCR | linha | cpu | no_illegible | isolated | 988 | 0.001 (0.000–0.003) | 0.010 (0.004–0.017) | 0.983 (0.975–0.989) | `zs-v2-paddleocr-lines-cpu` |
| PaddleOCR | linha | gpu | all | isolated | 999 | 0.001 (0.000–0.003) | 0.010 (0.004–0.017) | 0.983 (0.976–0.989) | `zs-v2-paddleocr-lines-gpu` |
| PaddleOCR | linha | gpu | no_illegible | isolated | 988 | 0.001 (0.000–0.003) | 0.010 (0.004–0.017) | 0.983 (0.975–0.989) | `zs-v2-paddleocr-lines-gpu` |
| PaddleOCR | parágrafo | cpu | all | pipeline | 400 | 0.000 (0.000–0.000) | 0.398 (0.333–0.461) | 0.399 (0.363–0.436) | `zs-v2-paddleocr-paragraphs-cpu` |
| PaddleOCR | parágrafo | cpu | no_illegible | pipeline | 379 | 0.000 (0.000–0.000) | 0.414 (0.353–0.480) | 0.392 (0.355–0.429) | `zs-v2-paddleocr-paragraphs-cpu` |
| PaddleOCR | parágrafo | gpu | all | pipeline | 400 | 0.000 (0.000–0.000) | 0.398 (0.333–0.461) | 0.399 (0.363–0.436) | `zs-v2-paddleocr-paragraphs-gpu` |
| PaddleOCR | parágrafo | gpu | no_illegible | pipeline | 379 | 0.000 (0.000–0.000) | 0.414 (0.353–0.480) | 0.392 (0.355–0.429) | `zs-v2-paddleocr-paragraphs-gpu` |
| TrOCR | palavra | gpu | all | isolated | 995 | 0.046 (0.033–0.059) | 0.151 (0.125–0.178) | 1.134 (1.065–1.201) | `zs-v2-trocr-words-gpu` |
| TrOCR | palavra | gpu | no_illegible | isolated | 995 | 0.046 (0.033–0.059) | 0.151 (0.125–0.178) | 1.134 (1.065–1.201) | `zs-v2-trocr-words-gpu` |
| TrOCR | linha | gpu | all | isolated | 999 | 0.000 (0.000–0.000) | 0.001 (0.000–0.003) | 0.864 (0.851–0.880) | `zs-v2-trocr-lines-gpu` |
| TrOCR | linha | gpu | no_illegible | isolated | 988 | 0.000 (0.000–0.000) | 0.001 (0.000–0.003) | 0.863 (0.850–0.879) | `zs-v2-trocr-lines-gpu` |
| TrOCR | parágrafo | gpu | all | pipeline | 400 | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.816 (0.802–0.831) | `zs-v2-trocr-paragraphs-gpu` |
| TrOCR | parágrafo | gpu | no_illegible | pipeline | 379 | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.816 (0.802–0.832) | `zs-v2-trocr-paragraphs-gpu` |
| Qwen 4B | palavra | gpu | all | isolated | 995 | 0.094 (0.072–0.118) | 0.158 (0.130–0.187) | 4.235 (3.527–4.996) | `zs-v2-qwen-4b-words-gpu` |
| Qwen 4B | palavra | gpu | no_illegible | isolated | 995 | 0.094 (0.072–0.118) | 0.158 (0.130–0.187) | 4.235 (3.527–4.996) | `zs-v2-qwen-4b-words-gpu` |
| Qwen 4B | linha | gpu | all | isolated | 999 | 0.021 (0.010–0.035) | 0.382 (0.331–0.436) | 0.516 (0.463–0.571) | `zs-v2-qwen-4b-lines-gpu` |
| Qwen 4B | linha | gpu | no_illegible | isolated | 988 | 0.021 (0.010–0.035) | 0.386 (0.335–0.441) | 0.507 (0.455–0.558) | `zs-v2-qwen-4b-lines-gpu` |
| Qwen 4B | parágrafo | gpu | all | isolated | 400 | 0.007 (0.000–0.018) | 0.440 (0.372–0.506) | 0.597 (0.528–0.664) | `zs-v2-qwen-4b-paragraphs-gpu` |
| Qwen 4B | parágrafo | gpu | no_illegible | isolated | 379 | 0.008 (0.000–0.018) | 0.456 (0.387–0.524) | 0.576 (0.505–0.646) | `zs-v2-qwen-4b-paragraphs-gpu` |
| Qwen 8B | palavra | gpu | all | isolated | 995 | 0.125 (0.101–0.151) | 0.186 (0.154–0.219) | 3.944 (3.305–4.595) | `zs-v2-qwen-8b-words-gpu` |
| Qwen 8B | palavra | gpu | no_illegible | isolated | 995 | 0.125 (0.101–0.151) | 0.186 (0.154–0.219) | 3.944 (3.305–4.595) | `zs-v2-qwen-8b-words-gpu` |
| Qwen 8B | linha | gpu | all | isolated | 999 | 0.046 (0.029–0.066) | 0.499 (0.444–0.554) | 0.353 (0.318–0.390) | `zs-v2-qwen-8b-lines-gpu` |
| Qwen 8B | linha | gpu | no_illegible | isolated | 988 | 0.047 (0.029–0.067) | 0.502 (0.447–0.556) | 0.345 (0.309–0.380) | `zs-v2-qwen-8b-lines-gpu` |
| Qwen 8B | parágrafo | gpu | all | isolated | 400 | 0.010 (0.000–0.023) | 0.537 (0.471–0.606) | 0.358 (0.314–0.405) | `zs-v2-qwen-8b-paragraphs-gpu` |
| Qwen 8B | parágrafo | gpu | no_illegible | isolated | 379 | 0.011 (0.000–0.024) | 0.557 (0.486–0.626) | 0.344 (0.300–0.391) | `zs-v2-qwen-8b-paragraphs-gpu` |

## Sensibilidade: v1 re-pontuado

A tabela abaixo usa exatamente as predições do v1 (`results/zs-*` sem `-v2`) e
aplica a normalização do ADR 0016, sem inferência nova. Ela não substitui o v1
publicado: serve para mostrar quanto da diferença entre v1 e v2 vem só da
normalização. O Paddle aparece em CPU porque é o device do run original; os
demais modelos rodaram em GPU.

<!-- table: v1-sensitivity -->
| Modelo | Nível | Device | Estrato | Modo | n | EM (IC 95%) | EM@80 (IC 95%) | CER (IC 95%) | Origem |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PaddleOCR | palavra | cpu | all | isolated | 995 | 0.242 (0.211–0.273) | 0.438 (0.397–0.481) | 0.392 (0.361–0.420) | `zs-paddleocr-words` |
| PaddleOCR | palavra | cpu | no_illegible | isolated | 995 | 0.242 (0.211–0.273) | 0.438 (0.397–0.481) | 0.392 (0.361–0.420) | `zs-paddleocr-words` |
| PaddleOCR | linha | cpu | all | isolated | 999 | 0.001 (0.000–0.003) | 0.346 (0.298–0.399) | 0.497 (0.456–0.538) | `zs-paddleocr-lines` |
| PaddleOCR | linha | cpu | no_illegible | isolated | 988 | 0.001 (0.000–0.003) | 0.349 (0.299–0.403) | 0.497 (0.454–0.539) | `zs-paddleocr-lines` |
| PaddleOCR | parágrafo | cpu | all | pipeline | 400 | 0.000 (0.000–0.000) | 0.470 (0.406–0.535) | 0.320 (0.291–0.351) | `zs-paddleocr-paragraphs` |
| PaddleOCR | parágrafo | cpu | no_illegible | pipeline | 379 | 0.000 (0.000–0.000) | 0.493 (0.430–0.563) | 0.314 (0.283–0.344) | `zs-paddleocr-paragraphs` |
| TrOCR | palavra | gpu | all | isolated | 995 | 0.046 (0.033–0.059) | 0.151 (0.125–0.178) | 1.134 (1.065–1.201) | `zs-trocr-words` |
| TrOCR | palavra | gpu | no_illegible | isolated | 995 | 0.046 (0.033–0.059) | 0.151 (0.125–0.178) | 1.134 (1.065–1.201) | `zs-trocr-words` |
| TrOCR | linha | gpu | all | isolated | 999 | 0.000 (0.000–0.000) | 0.001 (0.000–0.003) | 0.854 (0.845–0.864) | `zs-trocr-lines` |
| TrOCR | linha | gpu | no_illegible | isolated | 988 | 0.000 (0.000–0.000) | 0.001 (0.000–0.003) | 0.853 (0.843–0.863) | `zs-trocr-lines` |
| TrOCR | parágrafo | gpu | all | pipeline | 400 | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.799 (0.790–0.808) | `zs-trocr-paragraphs` |
| TrOCR | parágrafo | gpu | no_illegible | pipeline | 379 | 0.000 (0.000–0.000) | 0.000 (0.000–0.000) | 0.798 (0.789–0.808) | `zs-trocr-paragraphs` |
| Qwen 4B | palavra | gpu | all | isolated | 995 | 0.104 (0.081–0.126) | 0.174 (0.144–0.204) | 11.639 (7.970–15.989) | `zs-qwen-4b-words` |
| Qwen 4B | palavra | gpu | no_illegible | isolated | 995 | 0.104 (0.081–0.126) | 0.174 (0.144–0.204) | 11.639 (7.970–15.989) | `zs-qwen-4b-words` |
| Qwen 4B | linha | gpu | all | isolated | 999 | 0.027 (0.015–0.040) | 0.378 (0.326–0.434) | 0.835 (0.704–0.974) | `zs-qwen-4b-lines` |
| Qwen 4B | linha | gpu | no_illegible | isolated | 988 | 0.027 (0.016–0.041) | 0.382 (0.331–0.437) | 0.811 (0.682–0.941) | `zs-qwen-4b-lines` |
| Qwen 4B | parágrafo | gpu | all | isolated | 400 | 0.005 (0.000–0.013) | 0.422 (0.353–0.488) | 0.579 (0.514–0.645) | `zs-qwen-4b-paragraphs` |
| Qwen 4B | parágrafo | gpu | no_illegible | isolated | 379 | 0.005 (0.000–0.013) | 0.438 (0.371–0.506) | 0.560 (0.495–0.629) | `zs-qwen-4b-paragraphs` |
| Qwen 8B | palavra | gpu | all | isolated | 995 | 0.129 (0.104–0.154) | 0.191 (0.159–0.224) | 9.162 (5.566–13.409) | `zs-qwen-8b-words` |
| Qwen 8B | palavra | gpu | no_illegible | isolated | 995 | 0.129 (0.104–0.154) | 0.191 (0.159–0.224) | 9.162 (5.566–13.409) | `zs-qwen-8b-words` |
| Qwen 8B | linha | gpu | all | isolated | 999 | 0.047 (0.029–0.068) | 0.515 (0.460–0.568) | 0.391 (0.340–0.451) | `zs-qwen-8b-lines` |
| Qwen 8B | linha | gpu | no_illegible | isolated | 988 | 0.048 (0.029–0.069) | 0.517 (0.464–0.573) | 0.387 (0.334–0.446) | `zs-qwen-8b-lines` |
| Qwen 8B | parágrafo | gpu | all | isolated | 400 | 0.010 (0.002–0.020) | 0.545 (0.479–0.609) | 0.362 (0.318–0.407) | `zs-qwen-8b-paragraphs` |
| Qwen 8B | parágrafo | gpu | no_illegible | isolated | 379 | 0.011 (0.003–0.021) | 0.565 (0.499–0.633) | 0.349 (0.303–0.394) | `zs-qwen-8b-paragraphs` |

## Rastreabilidade

Cada linha da tabela principal aponta para um `results/zs-v2-*/manifest.json`;
cada linha da sensibilidade aponta para o run v1 de origem. O teste
`tests/test_zero_shot_v2_publication.py` roda em `make check` e falha se um run
faltar, se o manifest não tiver `commit`, `seed`, `config`, `hardware`,
`device` ou `engine`, se houver linha duplicada ou se um número publicado
divergir do agregado. A auditoria lê só artefatos versionados — não depende de
GPU nem de rede.

A limitação de linha longa do Paddle não foi corrigida no v2: o recognizer
continua em 320 px e as linhas com 120 caracteres ou mais permanecem na amostra
publicada. A tabela do artigo precisa declarar isso na legenda e não pode usar
esse bucket para sustentar afirmação de acurácia (ADR 0010).
