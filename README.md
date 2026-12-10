# Matching de produtos com NLP

Trabalho da disciplina de Aprendizado de Máquina: dado um texto livre de produto (por exemplo `"coca cola lt 1l"` ou `"Lava-Roupas Líquido Omo Sachê 900ml Refil"`), encontrar no catálogo o `product_id` correspondente, devolvendo um ranking com os 5 candidatos mais prováveis.

Este README documenta **a minha parte do trabalho**: o **pré-processamento dos dados** e a **Abordagem 1 (NLP clássico: TF-IDF + similaridade de cosseno)**. O repositório também traz o notebook `comparacao_final.ipynb`, que reúne as abordagens com Sentence-Transformers feitas pelo grupo; elas não são detalhadas aqui.

## Dados

| Arquivo | Conteúdo |
|---|---|
| `catalog.csv` | Catálogo com 14.206 produtos (`product_id`, `product_name`, `brand_name`) |
| `queries.csv` | 16.441 queries sem rótulo |
| `queries_val.csv` | 250 queries anotadas (`text`, `matched_id`), usadas para desenvolver e ajustar o pipeline |
| `queries_test.csv` | 250 queries anotadas, usadas **uma única vez**, no final, para as métricas definitivas |

> Os `product_id` começam com zeros à esquerda (ex.: `07891991014915`). Todos os CSVs são lidos com `dtype=str`; sem isso o pandas converte para número, os zeros somem e as métricas ficam artificialmente distorcidas (esse foi justamente o motivo de um Recall inicial suspeito de 100%).

## Pré-processamento (`preprocessor.ipynb`)

Queries e nomes do catálogo passam pela **mesma** função `normalizar()`, para que os dois lados fiquem no mesmo "vocabulário". Para o catálogo, o texto normalizado é `product_name + " " + brand_name`.

1. **Minúsculas e remoção de acentos** (normalização Unicode NFD, descartando a categoria `Mn`).
2. **Expansão de abreviações de volume**: `1l → 1 litro`, `2l → 2 litros`, `1,5l → 1.5 litro` etc., e padronização de `350 ml → 350ml`.
3. **Expansão de abreviações semânticas**: `s/acucar → zero acucar`, `s/gas → sem gas`, `c/gas → com gas`, `s/alcool → sem alcool`, `ln` e `longneck → long neck`.
4. **Remoção de termos de embalagem** que descrevem a quantidade pedida, não o produto: `c/6`, `c/12`, `12x15`, `gr`, `und`, `unid`, `pct`, `pacote`, `kit`, `cx`. O catálogo não lista esse tipo de informação, então ela só atrapalharia o matching.
5. **Remoção de caracteres especiais** (pontuação, barras).
6. **Remoção de stopwords**: lista do NLTK em português (também sem acentos) somada a stopwords de domínio (`c6`, `c12`, `unidade`, ...).

## Abordagem 1: TF-IDF + similaridade de cosseno

Implementada em `preprocessor.ipynb`, usando `scikit-learn`:

- `TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)` treinado sobre os nomes normalizados do catálogo.
  - **Unigramas + bigramas** capturam termos compostos como `coca cola` e `long neck`.
  - **`sublinear_tf=True`** troca TF por `1 + log(TF)`, evitando que uma palavra repetida domine o vetor.
- Cada query é vetorizada com o mesmo vetorizador e comparada com todo o catálogo por **similaridade de cosseno**; os 5 maiores scores formam o ranking (`buscar_top5`), e o 1º é a predição.
- `rodar_pipeline_tfidf` executa isso para um conjunto de queries e `calcular_metricas` calcula as métricas abaixo.

### Métricas

- **P@1**: fração de queries em que o produto correto é o 1º do ranking.
- **MRR@5**: média de `1/posição` do produto correto no top-5 (0 se ele não aparece).
- **R@5**: fração de queries em que o produto correto aparece em qualquer posição do top-5.

### Resultados

| Conjunto | P@1 | MRR@5 | R@5 | Tempo |
|---|---|---|---|---|
| Validação (250 queries) | 0,952 | 0,9728 | 1,000 | ~1,6 s |
| Teste (250 queries) | 0,920 | 0,9537 | 0,996 | n/d |

A queda de validação para teste foi pequena (3,2 p.p. em P@1), sem indício de overfitting ou vazamento. No teste, só 1 das 250 queries teve o produto correto fora do top-5, ou seja, a maior parte do erro está na **ordem dentro do top-5**, não na ausência do produto. Isso sugere que uma etapa de reranking sobre o TF-IDF poderia aumentar o P@1.

Roda em CPU, sem API e sem custo.

### Análise qualitativa (queries manuais fora dos conjuntos)

**Funciona bem**
- Ordem das palavras trocada: `1 litro coca cola` encontra `refrigerante coca cola original 1,5 litro` (score 0,808), pois TF-IDF é bag-of-words.
- Erro de digitação leve: `monstr energy zero acucar` ainda encontra o energético Monster, pelos demais termos.

**Limitações conhecidas**
- **Erros de digitação na marca**: `skoll lt 350ml` não acha nenhuma cerveja (top-1 é um shampoo, score 0,25), porque `skoll` não existe no vocabulário.
- **Termos genéricos diluem a marca**: em `lata 350ml cerveja skol`, `lata`, `cerveja` e `350ml` aparecem em dezenas de produtos e superam o peso de `skol`.
- **Abreviações fora do dicionário**: `2lts` não é tratado (só `2l`), e o produto correto cai para a 4ª posição.
- **`sem`/`com` são removidos como stopwords**: como as abreviações `s/gas` e `c/gas` são expandidas *antes* da remoção de stopwords, `sem gas` e `com gas` viram só `gas`, e a distinção entre água com e sem gás se perde. Ajuste simples: tirar `sem` e `com` da lista de stopwords.
- **Sem mecanismo de rejeição**: o sistema sempre devolve algo, mesmo com score baixo (< 0,25 nos exemplos acima). Um limiar mínimo de similaridade ajudaria a sinalizar casos sem correspondência (`NO_MATCH`).
- **Termos coincidentes de baixa relevância**: em `whisky importado 1l`, `importado` (que também aparece em chás) pesou mais que `whisky`.
- **Ambiguidade real**: `coca` ou `vinho tinto seco garrafa 750ml` têm vários candidatos igualmente plausíveis; não é falha do modelo.

## Como executar

```bash
pip install -r requirements.txt
jupyter notebook preprocessor.ipynb
```

Os CSVs devem estar na mesma pasta do notebook (já é assim neste repositório). Para rodar também `comparacao_final.ipynb`, instale as dependências opcionais listadas em `requirements.txt`.

## Estrutura

```
.
├── preprocessor.ipynb       # pré-processamento + Abordagem 1 (TF-IDF)
├── comparacao_final.ipynb   # comparação com as abordagens de Deep Learning do grupo
├── catalog.csv
├── queries.csv
├── queries_val.csv
├── queries_test.csv
├── requirements.txt
└── .gitignore
```

## Referências

- MANNING, C. D.; RAGHAVAN, P.; SCHÜTZE, H. *Introduction to Information Retrieval*. Cambridge University Press, 2008. https://nlp.stanford.edu/IR-book/
- Documentação do scikit-learn: [`TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- NLTK: lista de stopwords em português.
