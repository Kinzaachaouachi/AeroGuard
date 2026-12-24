
import os
import ast
import math
import json
import importlib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from pathlib import Path
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "retrieval"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def resolve_import(module_name, qualified_name):

    value = importlib.import_module(module_name)

    for part in qualified_name.split("."):
        value = getattr(value, part)

    return value


DEVICE = torch.device('cpu')
EMBEDDING_DIM = ast.literal_eval((DATA_DIR / 'EMBEDDING_DIM.literal.txt').read_text(encoding='utf-8'))
F = importlib.import_module('torch.nn.functional')
MAX_TOKENS = ast.literal_eval((DATA_DIR / 'MAX_TOKENS.literal.txt').read_text(encoding='utf-8'))
embedding_model = AutoModel.from_pretrained(DATA_DIR / 'embedding_model_pretrained', local_files_only=True).to('cpu').eval()
embedding_tokenizer = AutoTokenizer.from_pretrained(DATA_DIR / 'embedding_tokenizer_tokenizer', use_fast=True, local_files_only=True)
np = importlib.import_module('numpy')
torch = importlib.import_module('torch')
lru_cache = resolve_import('functools', 'lru_cache')
hybrid_dense_matrix = np.load(DATA_DIR / 'hybrid_dense_matrix.npy', mmap_mode='r', allow_pickle=False)
N = ast.literal_eval((DATA_DIR / 'N.literal.txt').read_text(encoding='utf-8'))
bm25_index = sp.load_npz(DATA_DIR / 'bm25_index.npz')
re = importlib.import_module('re')
unicodedata = importlib.import_module('unicodedata')
vocabulary = ast.literal_eval((DATA_DIR / 'vocabulary.literal.txt').read_text(encoding='utf-8'))
hybrid_corpus = pd.read_parquet(DATA_DIR / 'hybrid_corpus.parquet')
CANDIDATE_DEPTH = ast.literal_eval((DATA_DIR / 'CANDIDATE_DEPTH.literal.txt').read_text(encoding='utf-8'))
RRF_K = ast.literal_eval((DATA_DIR / 'RRF_K.literal.txt').read_text(encoding='utf-8'))
bibliography_flags = np.load(DATA_DIR / 'bibliography_flags.npy', mmap_mode='r', allow_pickle=False)
QUERY_STOPWORDS = ast.literal_eval((DATA_DIR / 'QUERY_STOPWORDS.literal.txt').read_text(encoding='utf-8'))
SCIENTIFIC_GLOSSARY = ast.literal_eval((DATA_DIR / 'SCIENTIFIC_GLOSSARY.literal.txt').read_text(encoding='utf-8'))
pd = importlib.import_module('pandas')
DEFAULT_RETRIEVER = ast.literal_eval((DATA_DIR / 'DEFAULT_RETRIEVER.literal.txt').read_text(encoding='utf-8'))

def masked_mean_pooling(
    last_hidden_state,
    attention_mask
):

    # Ignore padding tokens during averaging.

    mask = attention_mask.unsqueeze(-1)

    masked_embeddings = (
        last_hidden_state.masked_fill(
            ~mask.bool(), 0.0
        )
    )

    summed_embeddings = (
        masked_embeddings.sum(dim=1)
    )

    valid_token_count = (

        attention_mask.sum(dim=1)

        .unsqueeze(-1)

        .clamp(min=1)
    )

    return (

        summed_embeddings

        / valid_token_count
    )


@torch.inference_mode()
def encode_e5(texts):

    if not texts:

        return np.empty(
            (0, EMBEDDING_DIM),
            dtype=np.float32
        )

    assert all(
        isinstance(text, str)
        and text.strip()
        for text in texts
    )

    # Dynamic padding minimizes unnecessary computation.
    # No truncation is permitted.

    batch = embedding_tokenizer(

        texts,

        padding=True,

        truncation=False,

        add_special_tokens=True,

        return_tensors="pt",

        verbose=False
    )

    token_lengths = batch[
        "attention_mask"
    ].sum(dim=1)

    if int(token_lengths.max()) > MAX_TOKENS:

        raise ValueError(
            "Input exceeds E5 token limit"
        )

    batch = {
        key: value.to(DEVICE)
        for key, value in batch.items()
    }

    outputs = embedding_model(**batch)

    pooled = masked_mean_pooling(

        outputs.last_hidden_state,

        batch["attention_mask"]
    )

    # L2 normalization enables cosine similarity
    # through an efficient dot product.

    normalized = F.normalize(

        pooled,

        p=2,

        dim=1
    )

    vectors = (

        normalized

        .cpu()

        .numpy()

        .astype(np.float32)
    )

    assert vectors.shape == (
        len(texts),
        EMBEDDING_DIM
    )

    assert np.isfinite(vectors).all()

    return vectors


@lru_cache(maxsize=32)
def cached_query_embedding(query):

    vector = encode_e5([
        "query: " + query.strip()
    ])[0]

    assert vector.shape == (768,)

    return vector


def dense_scores(query):

    return np.asarray(

        hybrid_dense_matrix
        @ cached_query_embedding(query)

    )


def lexical_tokenize(text):

    # Accent-insensitive lexical matching.
    # Original scientific text remains unchanged.

    text = unicodedata.normalize(
        "NFKD", str(text).casefold()
    )

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    # Keep letters, numbers and decimal values.
    # Split compound identifiers at underscores
    # and hyphens.

    return re.findall(
        r"\d+(?:[.,]\d+)*|[^\W_]+",
        text,
        flags=re.UNICODE
    )


def bm25_scores(query):

    # Each unique query term contributes once.

    query_terms = set(
        lexical_tokenize(query)
    )

    columns = [

        vocabulary[term]

        for term in sorted(query_terms)

        if term in vocabulary
    ]

    if not columns:

        return np.zeros(
            N,
            dtype=np.float32
        )

    return np.asarray(

        bm25_index[:, columns].sum(axis=1)

    ).ravel()


def eligible_rows(
    knowledge_origin=None,
    module=None
):

    mask = np.ones(
        N,
        dtype=bool
    )

    if knowledge_origin not in [
        None,
        "INTERNAL",
        "EXTERNAL"
    ]:

        raise ValueError(
            "Invalid knowledge origin"
        )

    if knowledge_origin is not None:

        mask &= (

            hybrid_corpus["knowledge_origin"]

            .eq(knowledge_origin)

            .to_numpy()
        )

    if module is not None:

        if module not in set(
            hybrid_corpus["module"]
        ):

            raise ValueError(
                "Unknown scientific module"
            )

        mask &= (

            hybrid_corpus["module"]

            .eq(module)

            .to_numpy()
        )

    return np.flatnonzero(mask)


def rank_scores(
    scores,
    eligible,
    depth,
    positive_only=False
):

    indices = np.asarray(
        eligible,
        dtype=int
    )

    # Do not return arbitrary BM25 results
    # when there are no lexical matches.

    if positive_only:

        indices = indices[
            scores[indices] > 0
        ]

    order = np.argsort(

        -scores[indices],

        kind="stable"
    )

    return indices[
        order[:depth]
    ]


def search_knowledge(
    query,
    top_k=5,
    method="hybrid",
    knowledge_origin=None,
    module=None,
    candidate_depth=CANDIDATE_DEPTH,
    rrf_k=RRF_K,
    dense_weight=1.0,
    sparse_weight=1.0
):

    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "Query must be a non-empty string"
        )

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
    ):

        raise ValueError(
            "top_k must be a positive integer"
        )

    if method not in [

        "dense",
        "bm25",
        "hybrid"

    ]:

        raise ValueError(
            "Unknown retrieval method"
        )

    if (
        not isinstance(candidate_depth, int)
        or candidate_depth < top_k
    ):

        raise ValueError(
            "Candidate depth must be >= top_k"
        )

    parameters = np.array([

        rrf_k,
        dense_weight,
        sparse_weight

    ], dtype=float)

    if (
        not np.isfinite(parameters).all()
        or rrf_k <= 0
        or dense_weight <= 0
        or sparse_weight <= 0
    ):

        raise ValueError(
            "Invalid RRF configuration"
        )

    eligible = eligible_rows(

        knowledge_origin,

        module
    )

    # Calculate only the requested retrieval scores.

    dense = (

        dense_scores(query)

        if method in ["dense", "hybrid"]

        else np.zeros(N)
    )

    sparse = (

        bm25_scores(query)

        if method in ["bm25", "hybrid"]

        else np.zeros(N)
    )

    dense_ranked = (

        rank_scores(
            dense,
            eligible,
            candidate_depth
        )

        if method in ["dense", "hybrid"]

        else []
    )

    sparse_ranked = (

        rank_scores(
            sparse,
            eligible,
            candidate_depth,
            positive_only=True
        )

        if method in ["bm25", "hybrid"]

        else []
    )

    dense_ranks = {

        int(index): rank

        for rank, index in enumerate(
            dense_ranked,
            start=1
        )
    }

    sparse_ranks = {

        int(index): rank

        for rank, index in enumerate(
            sparse_ranked,
            start=1
        )
    }

    # Reciprocal Rank Fusion.

    fusion_scores = {}

    for index, rank in dense_ranks.items():

        fusion_scores[index] = (
            dense_weight / (rrf_k + rank)
        )

    for index, rank in sparse_ranks.items():

        fusion_scores[index] = (

            fusion_scores.get(index, 0.0)

            + sparse_weight / (rrf_k + rank)
        )

    if method == "dense":

        selected = list(dense_ranked[:top_k])

    elif method == "bm25":

        selected = list(sparse_ranked[:top_k])

    else:

        selected = sorted(

            fusion_scores,

            key=lambda index: (

                -fusion_scores[index],

                index
            )

        )[:top_k]

    selected = [int(index) for index in selected]

    results = hybrid_corpus.iloc[
        selected
    ].copy()

    results["retrieval_method"] = method

    results["rank"] = np.arange(
        1,
        len(results) + 1
    )

    results["dense_score"] = (

        dense[selected]

        if method in ["dense", "hybrid"]

        else np.nan
    )

    results["bm25_score"] = (

        sparse[selected]

        if method in ["bm25", "hybrid"]

        else np.nan
    )

    results["dense_rank"] = [

        dense_ranks.get(index, np.nan)

        for index in selected
    ]

    results["bm25_rank"] = [

        sparse_ranks.get(index, np.nan)

        for index in selected
    ]

    results["rrf_score"] = [

        fusion_scores[index]

        if method == "hybrid"

        else np.nan

        for index in selected
    ]

    results["retrieved_by"] = [

        (
            "BOTH"

            if index in dense_ranks
            and index in sparse_ranks

            else "DENSE"

            if index in dense_ranks

            else "BM25"
        )

        for index in selected
    ]

    return results.reset_index(drop=True)


def search_hybrid(
    query,
    top_k=5,
    knowledge_origin=None,
    module=None,
    **kwargs
):

    return search_knowledge(

        query=query,

        top_k=top_k,

        method="hybrid",

        knowledge_origin=knowledge_origin,

        module=module,

        **kwargs
    )


def normalize_query_text(text):

    text = unicodedata.normalize(
        "NFKD", text.casefold()
    )

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return " ".join(
        lexical_tokenize(text)
    )


def bibliography_requested(query):

    normalized = normalize_query_text(query)

    return bool(re.search(

        r"\b(bibliography|bibliographie|"
        r"references bibliographiques|"
        r"list of references|"
        r"works cited|"
        r"liste des references)\b",

        normalized
    ))


def expand_scientific_query(query):

    if not isinstance(query, str) or not query.strip():

        raise ValueError("Invalid empty query")

    normalized = normalize_query_text(query)

    additions = []
    matched_glossary = []

    for expression, equivalent in sorted(
        SCIENTIFIC_GLOSSARY.items(),
        key=lambda item: -len(item[0])
    ):

        pattern = (
            r"\b"
            + re.escape(expression)
            + r"\b"
        )

        if re.search(pattern, normalized):

            additions.extend(
                lexical_tokenize(equivalent)
            )

            matched_glossary.append(expression)

    original_tokens = lexical_tokenize(query)

    filtered_tokens = [

        token for token in original_tokens
        if token not in QUERY_STOPWORDS
    ]

    expanded_tokens = list(
        dict.fromkeys(
            filtered_tokens + additions
        )
    )

    # Avoid producing an empty lexical query.

    if not expanded_tokens:

        expanded_tokens = original_tokens

    return {

        "original_query": query,

        "lexical_query": " ".join(expanded_tokens),

        "matched_glossary_entries": matched_glossary,

        "added_terms": sorted(
            set(additions) - set(original_tokens)
        ),

        "removed_query_terms": sorted(
            set(original_tokens) - set(filtered_tokens)
        )
    }


def search_hybrid_enhanced(

    query,

    top_k=5,

    knowledge_origin=None,

    module=None,

    candidate_depth=30,

    rrf_k=60,

    dense_weight=1.0,

    sparse_weight=1.0,

    bibliography_penalty=0.25
):

    if not isinstance(query, str) or not query.strip():

        raise ValueError("Invalid query")

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
    ):

        raise ValueError("Invalid top_k")

    if (
        not isinstance(candidate_depth, int)
        or candidate_depth < top_k
    ):

        raise ValueError("Invalid candidate depth")

    parameters = np.array([
        rrf_k,
        dense_weight,
        sparse_weight,
        bibliography_penalty
    ], dtype=float)

    if (
        not np.isfinite(parameters).all()
        or rrf_k <= 0
        or dense_weight <= 0
        or sparse_weight <= 0
        or not 0 < bibliography_penalty <= 1
    ):

        raise ValueError("Invalid ranking parameters")

    expansion = expand_scientific_query(query)

    eligible = eligible_rows(
        knowledge_origin,
        module
    )

    # E5 receives the original user query.

    dense = dense_scores(query)

    # BM25 receives the expanded lexical query.

    sparse = bm25_scores(
        expansion["lexical_query"]
    )

    dense_ranked = rank_scores(
        dense,
        eligible,
        candidate_depth
    )

    sparse_ranked = rank_scores(
        sparse,
        eligible,
        candidate_depth,
        positive_only=True
    )

    dense_ranks = {
        int(index): rank
        for rank, index in enumerate(
            dense_ranked, start=1
        )
    }

    sparse_ranks = {
        int(index): rank
        for rank, index in enumerate(
            sparse_ranked, start=1
        )
    }

    candidates = sorted(
        set(dense_ranks) | set(sparse_ranks)
    )

    rank_records = []

    explicit_bibliography = bibliography_requested(
        query
    )

    for index in candidates:

        rrf_score = 0.0

        if index in dense_ranks:

            rrf_score += (
                dense_weight
                / (rrf_k + dense_ranks[index])
            )

        if index in sparse_ranks:

            rrf_score += (
                sparse_weight
                / (rrf_k + sparse_ranks[index])
            )

        penalized = (
            bibliography_flags[index]
            and not explicit_bibliography
        )

        final_score = (

            rrf_score * bibliography_penalty

            if penalized

            else rrf_score
        )

        rank_records.append({

            "row_index": index,

            "dense_score": float(dense[index]),

            "bm25_score": float(sparse[index]),

            "dense_rank":
                dense_ranks.get(index, np.nan),

            "bm25_rank":
                sparse_ranks.get(index, np.nan),

            "rrf_score": rrf_score,

            "enhanced_score": final_score,

            "bibliography_flag":
                bool(bibliography_flags[index]),

            "bibliography_penalized": bool(penalized)
        })

    if not rank_records:

        return hybrid_corpus.iloc[:0].copy()

    ranking = (

        pd.DataFrame(rank_records)

        .sort_values(
            ["enhanced_score", "row_index"],
            ascending=[False, True]
        )

        .head(top_k)

        .reset_index(drop=True)
    )

    results = hybrid_corpus.iloc[
        ranking["row_index"].to_numpy()
    ].copy().reset_index(drop=True)

    results = pd.concat(

        [
            results,
            ranking.drop(columns="row_index")
        ],

        axis=1
    )

    results["rank"] = np.arange(
        1, len(results) + 1
    )

    results["retrieval_method"] = "hybrid_enhanced"

    results["expanded_lexical_query"] = (
        expansion["lexical_query"]
    )

    return results


def tool_search_knowledge(
    query,
    top_k=5,
    method=DEFAULT_RETRIEVER,
    knowledge_origin=None,
    module=None
):

    if method == "enhanced":

        result = search_hybrid_enhanced(
            query=query,
            top_k=top_k,
            knowledge_origin=knowledge_origin,
            module=module
        )

    else:

        result = search_knowledge(
            query=query,
            top_k=top_k,
            method=method,
            knowledge_origin=knowledge_origin,
            module=module
        )

    columns = [

        "chunk_id",
        "document_id",
        "module",
        "knowledge_origin",
        "title",
        "source_file",
        "source_locator",
        "page_number",
        "text",
        "rank",
        "dense_score",
        "bm25_score",
        "rrf_score",
        "enhanced_score"
    ]

    columns = [
        c for c in columns
        if c in result.columns
    ]

    return {

        "success": True,

        "query": query,

        "retrieval_method": method,

        "retrieved_chunks": len(result),

        "passages": result[columns].to_dict("records"),

        "retrieval_scores_are_probabilities": False,

        "relevance_guaranteed": False,

        "selection_provisional": True
    }




assert len(hybrid_corpus) == 2450

assert hybrid_dense_matrix.shape == (2450, 768)

assert bm25_index.shape == (2450, 18702)

assert len(vocabulary) == 18702

assert len(bibliography_flags) == 2450
