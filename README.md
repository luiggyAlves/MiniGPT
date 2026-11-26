# MiniGPT

Modelo de linguagem de **~110M parâmetros** treinado do zero em **português brasileiro**.

Transformer decoder-only implementado em PyTorch (atenção multicabeça causal, embeddings posicionais
aprendidos e tokenizador BPE próprio) e pré-treinado em **800M tokens da Wikipédia em português**.

<a href="https://colab.research.google.com/github/luiggyAlves/MiniGPT/blob/main/notebooks/MiniGPT_Colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"></a>

## Arquitetura

| | |
|---|---|
| Tipo | decoder-only, pré-LayerNorm (estilo GPT-2) |
| Camadas / cabeças / dimensão | 12 / 12 / 768 |
| Contexto | 1024 tokens |
| Vocabulário | 32.000 tokens (BPE em nível de bytes) |
| Parâmetros | 110,3M (embeddings de entrada e saída compartilhados) |
| Ativação | GELU, MLP 4× |

- **Atenção multicabeça causal** com Q/K/V numa única projeção e `scaled_dot_product_attention`
  (usa FlashAttention quando a GPU suporta).
- **Embeddings posicionais aprendidos** somados aos embeddings de token.
- **KV-cache** na geração, com amostragem por temperatura, top-k, top-p e penalidade de repetição.
- Inicialização do GPT-2 (projeções residuais escaladas por `1/sqrt(2·n_layer)`).

## Tokenizador BPE

Implementado do zero em `minigpt/tokenizer.py`:

1. pré-tokenização por regex (palavras, números, pontuação, espaços) sobre bytes UTF-8,
   então qualquer texto é representável, sem token desconhecido;
2. treino das fusões com contagem incremental de pares, índice par → palavras e heap com
   invalidação preguiçosa (só as palavras afetadas são reprocessadas a cada fusão);
3. exportação do vocabulário e das fusões no formato `tokenizer.json`, carregado pela biblioteca
   `tokenizers` (Rust) só como motor de codificação rápido para os 800M tokens.
   Os testes garantem que a codificação dela é idêntica à implementação de referência em Python.

## Treinamento

| | |
|---|---|
| Dados | Wikipédia PT (`wikimedia/wikipedia`, `20231101.pt`), 800M tokens de treino, ~0,5% dos artigos para validação |
| Batch efetivo | ~0,5M tokens (micro-batches + acumulação de gradiente) |
| Otimizador | AdamW (β = 0,9 / 0,95, weight decay 0,1 só nas matrizes), clipping 1,0 |
| LR | 6e-4, warmup linear de 100 passos, decaimento cosseno até 6e-5 |
| Passos | ~1.525 (1 época sobre os 800M tokens) |

### Otimizações para o Colab

- **Precisão mista automática**: bf16 em A100/L4, fp16 + `GradScaler` na T4 gratuita.
- **`torch.compile`**, FlashAttention, AdamW *fused* e TF32.
- **Micro-batch escolhido pela VRAM** e acumulação de gradiente para manter o mesmo batch efetivo em qualquer GPU.
- **Checkpoints no Google Drive** com retomada exata (pesos, otimizador, scaler e posição nos dados).
- `--max_runtime_min` salva e encerra antes do limite da sessão; interromper a célula também salva.
- Dados em `uint16` lidos por `memmap`, copiados do Drive para o disco local para leitura rápida.
- `--grad_checkpointing true` para caber em GPUs com pouca memória.

## Como usar

### No Colab

Abra [`notebooks/MiniGPT_Colab.ipynb`](notebooks/MiniGPT_Colab.ipynb), ative a GPU e rode as células em ordem.

### Localmente

```bash
pip install -r requirements.txt
```

```bash
python scripts/train_tokenizer.py --vocab_size 32000 --num_docs 100000 --out tokenizer/tokenizer.json
```

```bash
python scripts/prepare_data.py --tokenizer tokenizer/tokenizer.json --out_dir data --max_train_tokens 800000000
```

```bash
python scripts/train.py --data_dir data --out_dir checkpoints --preset base
```

```bash
python scripts/generate.py --ckpt checkpoints/model_best.pt --tokenizer tokenizer/tokenizer.json --prompt "O Brasil é"
```

Presets de modelo: `tiny` (11M), `small` (42M) e `base` (110M). Todos os hiperparâmetros de
`minigpt/config.py` podem ser passados como argumento (`--lr`, `--total_tokens`, `--micro_batch_size`...).

### Testes

```bash
python -m pytest -q
```

Cobrem formato das saídas, causalidade da atenção, equivalência do KV-cache com o forward completo,
geração, gradient checkpointing, overfitting de um batch e o tokenizador (round-trip e equivalência
com o motor rápido).

## Estrutura

```
minigpt/
  config.py      configurações do modelo e do treino
  model.py       transformer decoder-only
  tokenizer.py   BPE em nível de bytes
  data.py        leitura do corpus e loader de tokens
  utils.py       detecção de GPU, precisão e MFU
scripts/
  train_tokenizer.py  prepare_data.py  train.py  generate.py
notebooks/
  MiniGPT_Colab.ipynb
tests/
```
