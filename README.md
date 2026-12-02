# Implementação paralela do algoritmo BRKGA

Algoritmo de referência proposto no artigo:

GONÇALVES, José Fernando; RESENDE, Mauricio G. C. *A biased random key genetic algorithm for 2D and 3D bin packing problems*. International Journal of Production Economics, 2013.

## Instruções

- Use `make` para compilar e `./BRKGA` para executar.
- Use `./BRKGA -h` para ver as flags disponíveis.
- A compilação requer CUDA e GPU NVIDIA. O `Makefile` usa `nvcc`, `g++-10` e a arquitetura CUDA `sm_75`; ajuste essas opções no `Makefile` caso sejam diferentes no seu ambiente.
- Desenvolvido no Ubuntu 22.04

## Flags

- `-n <num>`: número de caixas (padrão no código: 200).
- `-g <num>`: número máximo de gerações do BRKGA (padrão: 5000).
- `-p <num>`: tamanho da população (padrão: `10*n`).
- `-e <num>`: número de indivíduos elite (padrão: `0.1*p`).
- `-mut <num>`: número de mutantes (padrão: `0.15*p`).
- `-prob <float>`: probabilidade de herdar o gene do indivíduo elite no crossover (padrão: 0.75).
- `-patience <num>`: número de gerações sem melhora antes do early stopping (padrão: 200).
- `-t <num>`: tipo da instância, de 1 a 8 (ver artigo).
- `-h`: ajuda.

## Instance Generator

Gera as instâncias de acordo com as definições do artigo. A geração é feita na CPU antes de os dados serem enviados para a implementação CUDA.

### Tamanhos dos bins

- Para as classes de 1 a 5 e 8, todos os bins possuem tamanho `100 × 100 × 100`.
- Para a classe 6, os bins possuem tamanho `10 × 10 × 10`.
- Para a classe 7, os bins possuem tamanho `40 × 40 × 40`.

### Distribuição das caixas

- Para as classes de 1 a 5, cada caixa tem 60% de chance de pertencer à classe selecionada e 10% de pertencer a cada uma das outras quatro classes.
- Para as classes de 6 a 8, todas as caixas pertencem à classe selecionada.

### Valores

As dimensões das caixas seguem os intervalos definidos para cada tipo no artigo. Para conferir os limites mínimos e máximos de cada classe, consulte as seções 3.1 e 3.2 do artigo.

## Bin

Na versão CUDA, `Bin` é uma estrutura de dados definida em `cuda_structures.cuh`. A inicialização de cada bin usado por um indivíduo é feita no kernel `initialize_placement_kernel`.

### bin_update

- Registra a caixa posicionada no bin.
- Encontra espaços maximais vazios que se sobrepõem à caixa e os remove.
- Gera até seis novos espaços vazios junto às faces da caixa posicionada.
- Descarta espaços inválidos, contidos em outros espaços ou pequenos demais para as caixas restantes.

É chamada por `placement_kernel` após a escolha da posição e da orientação da caixa.

### overlapped

Verifica se dois espaços maximais vazios se sobrepõem.

### inscribed

Verifica se um espaço vazio está contido em outro. É usada para evitar que espaços redundantes sejam mantidos.

### eliminate

Remove um espaço maximal vazio do vetor de espaços do bin.

### bin_load

Calcula a fração do volume do bin ocupada pelas caixas nele posicionadas.

## Placement Procedure

O procedimento de posicionamento é executado no dispositivo CUDA. Cada thread processa um indivíduo da população durante a avaliação.

### initialize_placement_kernel

Associa os dados da instância, a sequência BPS, as chaves VBO e o espaço de bins ao indivíduo. Inicializa também o primeiro bin e seu espaço maximal vazio inicial.

### placement_kernel

- Converte as chaves do indivíduo em uma sequência de caixas (BPS).
- Para cada caixa, percorre os bins já abertos e procura uma posição válida com `DFTRC_2`.
- Se nenhum bin existente comportar a caixa, abre um novo bin, respeitando o limite definido no código.
- Seleciona a orientação da caixa, aplica a regra de eliminação de espaços que não comportam as caixas restantes e atualiza o bin.
- Ao final, calcula e grava o fitness do indivíduo.

### DFTRC_2

Percorre os espaços maximais vazios do bin e as seis orientações da caixa. Entre as posições viáveis, seleciona o espaço cuja colocação maximiza a distância ao canto frontal-superior-direito (*front-top-right corner*).

### Orient e Select box orientation

- `orient` retorna as dimensões da caixa em uma das seis rotações possíveis.
- `select_box_orientation` lista as rotações que cabem no espaço selecionado e usa o valor VBO da caixa para escolher uma delas.

### fit_in

Verifica se uma caixa, com determinada orientação, cabe em um espaço maximal vazio.

### elimination_rule

Percorre as caixas que ainda serão posicionadas e encontra seus menores valores de volume e dimensão. Esses limites são usados por `bin_update` para descartar espaços nos quais nenhuma caixa restante caberia.

### evaluate

Calcula o fitness do indivíduo como o número de bins abertos mais a ocupação do bin menos utilizado. O algoritmo minimiza esse valor: menos bins e menor desperdício produzem fitness menor.

## BRKGA

### Construtor

Recebe as caixas, as dimensões dos bins e os parâmetros do BRKGA. Aloca na GPU a população, a lista de fitness e as estruturas usadas no posicionamento. Cada indivíduo possui `2*n` genes: chaves para BPS e para VBO.

### initialize_population

Gera valores aleatórios entre 0 e 1 para os genes da população e copia a população inicial para a GPU.

### calculate_fitness_cuda

- `sort_bps_kernel` ordena as chaves da primeira metade de cada indivíduo e constrói a sequência BPS.
- `initialize_placement_kernel` prepara as estruturas de posicionamento.
- `placement_kernel` decodifica e avalia os indivíduos em paralelo, gravando um fitness para cada um.

A ordenação da população por fitness é feita com Thrust na GPU.

### partition

Ordena os indivíduos pelo fitness em ordem crescente e separa os índices dos indivíduos elite e não elite.

### crossover_kernel

Gera os descendentes em paralelo, gene a gene. Para cada gene, sorteia se o valor será herdado do indivíduo elite ou do não elite, de acordo com `-prob`.

### mutants_kernel

Preenche os genes dos indivíduos mutantes com novos valores aleatórios entre 0 e 1, usando threads CUDA.

### fit

- Avalia a população inicial.
- Repete a seleção, o crossover, a geração de mutantes e o cálculo de fitness até atingir o limite de gerações ou o early stopping.
- Atualiza e exibe o melhor fitness encontrado.

## Main

Na função `main`, são definidos os parâmetros padrão e interpretadas as flags. Em seguida, o programa gera as caixas com `generateInstances`, cria o objeto `BRKGA_GPU` e chama `fit` para executar o algoritmo. Ao final, exibe o número de bins utilizados e o melhor fitness encontrado.
