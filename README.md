\# NLP Word Valence Prediction



A Python-based NLP project for predicting word valence scores using sparse and dense word embeddings combined with linear regression.



Developed as part of a B.Sc. Computer Science NLP course.



\## Features



\- Sparse word embeddings based on word co-occurrence matrices.

\- Positive Pointwise Mutual Information (PPMI).

\- L2 normalization.

\- Pre-trained Word2Vec embeddings (Google News, 300 dimensions).

\- Vectorized co-occurrence counting using NumPy.

\- Batch processing and caching.

\- Linear regression for valence prediction.

\- Evaluation using Mean Squared Error (MSE) and Pearson correlation.

\- Configurable vocabulary size, context window, and corpus size.



\## Technologies



Python, NumPy, Pandas, SciPy, Scikit-learn, Gensim.



\## Project Structure



```text

NLP-Word-Valence-Prediction/

├── main.py

├── config.json

├── config.demo.json

├── requirements.txt

├── .gitignore

└── demo/

         ├── corpus.txt

         ├── train.csv

         └── test.csv

```



\## Installation



```bash

pip install -r requirements.txt

```



\## Quick Start



Run the demo using the included synthetic dataset:



```bash

python main.py --config config.demo.json

```



The demo requires no external corpus or pre-trained model downloads.



\### Example Demo Output



| Metric | Result |

|---|---:|

| MSE | 0.022 |

| Pearson correlation | 0.981 |

| Runtime | 0.07 seconds |



These results are based on a small synthetic dataset intended to demonstrate functionality, not scientific model performance.



\## Full Experiment



The original academic experiment processes up to 7 million lines of Wikipedia text using a vocabulary of 10,000 words and a context window of 5.



To run the full experiment, provide the required datasets under the `data/` directory and configure `config.json`.



```bash

python main.py --config config.json

```



Set `word\_embedding\_dense` to `false` for sparse embeddings or `true` for pre-trained Word2Vec embeddings.



The dense model is downloaded automatically through Gensim when first required.



\## Data Sources



\- \[Wikipedia corpus](https://drive.google.com/file/d/15H-pg40Epx2u6GE14vquCdF\_-VlOgOG7/view?usp=sharing)

\- \[NRC Valence, Arousal, and Dominance Lexicon](https://saifmohammad.com/WebPages/nrc-vad.html)

\- \[Gensim](https://radimrehurek.com/gensim/)



The original training and testing datasets are not included. Exact reproduction of the academic experiment requires the original course-provided data split.

