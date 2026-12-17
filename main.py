import json
import time
import pickle
import os
import argparse
from collections import Counter

import pandas as pd
import numpy as np
import gensim.downloader as api
from scipy.sparse import csr_matrix
from scipy.stats import pearsonr
from sklearn.preprocessing import normalize
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

VOCABULARY_SIZE = 10000
WINDOW_SIZE = 5
MAX_LINES = 7_000_000

def load_valence_data(file_path):
    df = pd.read_csv(file_path, header=None,
                     names=["word", "valence"])

    words = df["word"].tolist()
    valence_scores = df["valence"].tolist()

    return words, valence_scores

def load_dense_model():
    """
    Loads a pre-trained Word2Vec model.
    """
    return api.load("word2vec-google-news-300")

def build_vocabulary(data_path):
    """
    Builds a vocabulary of the most frequent words
    in the corpus.
    """
    word_counts = Counter()

    with open(data_path, "r", encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i >= MAX_LINES:
                break

            words = line.lower().split()
            word_counts.update(words)

    most_common = word_counts.most_common(VOCABULARY_SIZE)

    vocabulary = {}

    for index, (word, _) in enumerate(most_common):
        vocabulary[word] = index

    return vocabulary

def count_batch(matrix, target_ids, context_ids):
    """
    Counts co-occurrences using vectorized operations
    and NumPy bincount.
    """
    target_ids = np.asarray(target_ids, dtype=np.int32)
    context_ids = np.asarray(context_ids, dtype=np.int32)

    num_cols = matrix.shape[1]
    pair_indices = []

    for distance in range(1, WINDOW_SIZE + 1):
        if distance >= len(target_ids):
            break

        # Right context
        rows = target_ids[:-distance]
        cols = context_ids[distance:]

        valid = (rows >= 0) & (cols >= 0)

        pair_indices.append(
            rows[valid] * num_cols + cols[valid]
        )

        # Left context
        rows = target_ids[distance:]
        cols = context_ids[:-distance]

        valid = (rows >= 0) & (cols >= 0)

        pair_indices.append(
            rows[valid] * num_cols + cols[valid]
        )

    if pair_indices:
        indices = np.concatenate(pair_indices)

        counts = np.bincount(
            indices,
            minlength=matrix.size
        )

        matrix += counts.reshape(matrix.shape).astype(np.int32)

def build_cooccurrence_matrix(data_path, target_words, vocabulary):
    """
    Builds a co-occurrence matrix using vectorized
    processing of word batches.
    """
    target_indices = {
        word: index
        for index, word in enumerate(target_words)
    }

    matrix = np.zeros(
        (len(target_words), len(vocabulary)),
        dtype=np.int32
    )

    target_ids = []
    context_ids = []

    batch_size = 2_000_000
    padding = [-1] * WINDOW_SIZE

    with open(data_path, "r", encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i >= MAX_LINES:
                break

            words = line.lower().split()

            target_ids.extend([
                target_indices.get(word, -1)
                for word in words
            ])

            context_ids.extend([
                vocabulary.get(word, -1)
                for word in words
            ])

            # Prevent counting contexts across lines.
            target_ids.extend(padding)
            context_ids.extend(padding)

            if len(target_ids) >= batch_size:
                count_batch(matrix, target_ids, context_ids)

                target_ids.clear()
                context_ids.clear()

    if target_ids:
        count_batch(matrix, target_ids, context_ids)

    return csr_matrix(matrix)

def get_dense_word_vectors(words, model):
    """
    Returns pre-trained word vectors.
    Uses zero vectors for missing words.
    """
    vectors = np.zeros(
        (len(words), model.vector_size),
        dtype=np.float32
    )

    for i, word in enumerate(words):
        if word in model:
            vectors[i] = model[word]

    return vectors

def load_or_build_embeddings(data_path, target_words):
    """
    Loads cached vocabulary and co-occurrence matrix
    or builds and saves them for future runs.
    """
    os.makedirs("cache", exist_ok=True)

    cache_path = (
        f"cache/embeddings_{MAX_LINES}_"
        f"{WINDOW_SIZE}_{VOCABULARY_SIZE}.pkl"
    )

    if os.path.exists(cache_path):
        with open(cache_path, "rb") as file:
            saved_data = pickle.load(file)

        if (saved_data["target_words"] == target_words
                and saved_data["data_path"] == data_path
                and saved_data["modified_time"] ==
                os.path.getmtime(data_path)):

            return saved_data["vocabulary"], saved_data["matrix"]

    vocabulary = build_vocabulary(data_path)

    matrix = build_cooccurrence_matrix(
        data_path, target_words, vocabulary
    )

    with open(cache_path, "wb") as file:
        pickle.dump({
            "vocabulary": vocabulary,
            "matrix": matrix,
            "target_words": target_words,
            "data_path": data_path,
            "modified_time": os.path.getmtime(data_path)
        }, file)

    return vocabulary, matrix


def calculate_ppmi(matrix):
    """
    Calculates Positive Pointwise Mutual Information
    from the co-occurrence matrix.
    """
    matrix = matrix.astype(np.float64).tocoo()

    total = matrix.sum()
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    col_sums = np.asarray(matrix.sum(axis=0)).ravel()

    matrix.data = np.maximum(
        0,
        np.log(
            (matrix.data * total) /
            (row_sums[matrix.row] * col_sums[matrix.col])
        )
    )

    matrix = matrix.tocsr()
    matrix.eliminate_zeros()

    return matrix

def normalize_embeddings(matrix):
    """
    Applies PPMI weighting and L2 normalization
    to the word vectors.
    """
    matrix = calculate_ppmi(matrix)
    return normalize(matrix, norm="l2", axis=1)

def get_word_vectors(words, target_words, matrix):
    """
    Returns the vectors of the requested words
    while preserving their original order.
    """
    target_indices = {
        word: index
        for index, word in enumerate(target_words)
    }

    indices = [target_indices[word] for word in words]

    return matrix[indices]

def train_and_evaluate(X_train, y_train, X_test, y_test):
    """
    Trains a linear regression model and evaluates
    its predictions using MSE and Pearson correlation.
    """
    model = LinearRegression()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    corr, _ = pearsonr(y_test, y_pred)

    return mse, corr

def predict_words_valence(train_file: str, test_file: str, data_path: str, is_dense_embedding: bool) -> (float, float):
    print(f'starting regression with {train_file}, evaluating on {test_file}, '
          f'and dense word embedding {is_dense_embedding}')

    train_words, y_train = load_valence_data(train_file)
    test_words, y_test = load_valence_data(test_file)

    if is_dense_embedding:
        model = load_dense_model()

        X_train = get_dense_word_vectors(train_words, model)
        X_test = get_dense_word_vectors(test_words, model)

    else:
        target_words = list(dict.fromkeys(train_words + test_words))

        _, matrix = load_or_build_embeddings(
            data_path, target_words
        )

        normalized_matrix = normalize_embeddings(matrix)

        X_train = get_word_vectors(
            train_words, target_words, normalized_matrix
        )

        X_test = get_word_vectors(
            test_words, target_words, normalized_matrix
        )

    mse, corr = train_and_evaluate(
        X_train, y_train, X_test, y_test
    )

    return mse, corr

if __name__ == '__main__':
    start_time = time.time()

    parser = argparse.ArgumentParser(
        description="Word Valence Prediction"
    )

    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to the configuration file"
    )

    args = parser.parse_args()

    with open(args.config, 'r') as json_file:
        config = json.load(json_file)

    VOCABULARY_SIZE = config.get("vocabulary_size", VOCABULARY_SIZE)
    WINDOW_SIZE = config.get("window_size", WINDOW_SIZE)
    MAX_LINES = config.get("max_lines", MAX_LINES)

    mse, corr = predict_words_valence(
        config['train'],
        config['test'],
        config['wiki_data'],
        config["word_embedding_dense"])

    elapsed_time = time.time() - start_time
    print(f"elapsed time: {elapsed_time: .2f} seconds")

    print(f'test set evaluation results: MSE: {mse: .3f}, '
          f'Pearsons correlation: {corr: .3f}')

