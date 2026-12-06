# 0008 — Pré-processamento como fator experimental

Status: aceito (2026-12-06)

## Contexto

O BRESSAY [8] é composto de redações em papel pautado: as linhas horizontais
atravessam a escrita. Binarização, correção de inclinação e remoção de pauta
são candidatos óbvios, mas aplicá-los a todos os modelos ao mesmo tempo, sem
controle, transforma um ganho de acurácia em confundidor.

## Decisão

Fatorial com três variantes fixas: **sem**, **básico** (cinza + CLAHE + deskew
por Hough) e **completo** (básico + remoção de pauta + Sauvola), aplicadas
igualmente a todos os modelos. O resultado principal usa o mesmo input para
todos; uma seção secundária reporta o melhor pré-processamento por família.

## Base metodológica

As variantes usam apenas operadores determinísticos, aplicados imagem a imagem;
nenhum parâmetro é estimado ou ajustado no conjunto de teste.

- **Básico.** Conversão para escala de cinza seguida de equalização adaptativa
  com limitação de contraste (CLAHE) [1], que realça traços claros sem amplificar
  ruído de fundo como a equalização global. O deskew detecta bordas com Canny
  [3], ajusta retas quase horizontais com a transformada probabilística de
  Hough [4] e corrige a mediana dos ângulos, limitada a ±10°; abaixo de 0,1° a
  imagem não é rotacionada.
- **Completo.** A remoção de pauta segue a família de baselines morfológicos de
  Gold e Zesch [6]: binariza a tinta com Otsu [2], extrai linhas com abertura
  horizontal (kernel de aproximadamente um terço da largura, mínimo de 20 px) e
  preenche os pixels removidos com o fundo local estimado por mediana, em vez de
  branco puro. A binarização final usa Sauvola [5].

Gold e Zesch [6] e Kozielski et al. [7] documentam a limitação inerente a essa
abordagem: traços de escrita que coincidem com a pauta ou formam segmentos
horizontais longos podem ser removidos junto com a linha. O harness não tenta
distinguir os dois casos; a ablação mede o efeito líquido no reconhecimento.

Os parâmetros (CLAHE com `clipLimit = 2.0` e grade 8×8; Sauvola com janela 31,
`k = 0.2` e `R = 128`; limiares de Canny/Hough) foram fixados a priori, sem
busca no conjunto de teste. A variante completa é declarada como escolha de
engenharia, não como reprodução exata de um método publicado.

## Consequências

- O custo do pré-processamento é medido e entra no protocolo de custo.
- A ablação roda na subamostra de 800, não nas 2.400.
- A hipótese de que a remoção de pauta ajuda o recognizer CTC mais do que o VLM
  fica testável.

## Alternativas descartadas

- Só no pipeline clássico: impede concluir que o VLM é robusto a ruído de papel.
- Pré-processamento escolhido a priori, sem ablação: nenhum número novo.

## Referências

[1] K. Zuiderveld, "Contrast limited adaptive histogram equalization," in
    *Graphics Gems IV*, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press,
    1994, pp. 474–485, doi: 10.1016/B978-0-12-336156-1.50061-6.

[2] N. Otsu, "A threshold selection method from gray-level histograms," *IEEE
    Trans. Syst., Man, Cybern.*, vol. 9, no. 1, pp. 62–66, Jan. 1979, doi:
    10.1109/TSMC.1979.4310076.

[3] J. Canny, "A computational approach to edge detection," *IEEE Trans.
    Pattern Anal. Mach. Intell.*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986,
    doi: 10.1109/TPAMI.1986.4767851.

[4] R. O. Duda and P. E. Hart, "Use of the Hough transformation to detect lines
    and curves in pictures," *Commun. ACM*, vol. 15, no. 1, pp. 11–15, Jan.
    1972, doi: 10.1145/361237.361242.

[5] J. Sauvola and M. Pietikäinen, "Adaptive document image binarization,"
    *Pattern Recognition*, vol. 33, no. 2, pp. 225–236, Feb. 2000, doi:
    10.1016/S0031-3203(99)00055-2.

[6] C. Gold and T. Zesch, "CNN-based ruled line removal in handwritten
    documents," in *Frontiers in Handwriting Recognition (ICFHR 2022)*, LNCS
    vol. 13639. Cham, Switzerland: Springer, 2022, pp. 530–544, doi:
    10.1007/978-3-031-21648-0_36.

[7] M. Kozielski, P. Doetsch, M. Hamdani, and H. Ney, "Multilingual off-line
    handwriting recognition in real-world images," in *Proc. 11th IAPR Int.
    Workshop on Document Analysis Systems (DAS)*, 2014, pp. 121–125, doi:
    10.1109/DAS.2014.8.

[8] A. F. S. Neto et al., "BRESSAY: A Brazilian Portuguese dataset for offline
    handwritten text recognition," in *Document Analysis and Recognition —
    ICDAR 2024*, LNCS. Cham, Switzerland: Springer, 2024, pp. 315–333, doi:
    10.1007/978-3-031-70536-6_19.
