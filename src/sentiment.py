import re
import unicodedata

import numpy as np
import pandas as pd

PT_POSITIVE_WORDS = {
    "otimo", "excelente", "perfeito", "perfeita", "maravilhoso", "maravilhosa",
    "bom", "boa", "adorei", "amei", "recomendo", "rapido", "rapida", "antes",
    "prazo", "satisfeito", "satisfeita", "parabens", "lindo", "linda", "top",
    "qualidade", "eficiente", "atencioso", "atenciosa", "confiavel", "superou",
    "impecavel", "certinho", "funciona", "funcionando", "gostei", "feliz",
}

PT_NEGATIVE_WORDS = {
    "ruim", "pessimo", "pessima", "horrivel", "terrivel", "atraso", "atrasado",
    "atrasada", "demora", "demorou", "quebrado", "quebrada", "defeito",
    "danificado", "danificada", "errado", "errada", "falso", "falsificado",
    "nao", "nunca", "jamais", "decepcao", "decepcionado", "decepcionada",
    "insatisfeito", "insatisfeita", "cancelado", "cancelar", "reembolso",
    "estorno", "pior", "lixo", "engano", "enganacao", "propaganda", "faltou",
    "incompleto", "incompleta", "rasgado", "sujo", "usado", "velho", "fraude",
}

PT_NEGATIONS = {"nao", "nunca", "jamais", "nem", "sem"}


def _normalize_pt(text: str) -> str:
    """Lowercases and strips Portuguese accents (e.g., 'ótimo' -> 'otimo')."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9\s]", " ", text)


def score_portuguese_lexicon(text: str) -> float:
    """
    Returns continuous sentiment valence in [-1.0, 1.0] with window negation handling.
    Neutral / empty comments return 0.0.
    """
    cleaned = _normalize_pt(text)
    if not cleaned:
        return 0.0

    tokens = cleaned.split()
    score = 0.0
    hits = 0

    for idx, tok in enumerate(tokens):
        negated = any(t in PT_NEGATIONS for t in tokens[max(0, idx - 2) : idx])
        if tok in PT_POSITIVE_WORDS:
            score += -1.0 if negated else 1.0
            hits += 1
        elif tok in PT_NEGATIVE_WORDS and tok not in PT_NEGATIONS:
            score += 0.5 if negated else -1.0
            hits += 1

    if hits == 0:
        return 0.0
    return float(np.clip(score / np.sqrt(hits), -1.0, 1.0))


def _score_with_transformer(
    texts: pd.Series,
    model_name: str = "nlptown/bert-base-multilingual-uncased-sentiment",
    batch_size: int = 64,
) -> pd.Series:
    """
    Optional multilingual transformer inference (maps 1-5 star logits to [-1.0, 1.0]).
    Requires `transformers` and `torch`.
    """
    from transformers import pipeline

    clf = pipeline(
        "sentiment-analysis",
        model=model_name,
        tokenizer=model_name,
        truncation=True,
        max_length=128,
    )

    results = np.zeros(len(texts), dtype=float)
    non_empty_mask = texts.fillna("").str.strip().str.len() > 0
    valid_texts = texts[non_empty_mask].tolist()

    if not valid_texts:
        return pd.Series(results, index=texts.index)

    preds = clf(valid_texts, batch_size=batch_size)
    mapped = [(int(p["label"].split()[0]) - 3) / 2.0 for p in preds]
    results[non_empty_mask.values] = mapped
    return pd.Series(results, index=texts.index)


def extract_review_sentiment(
    reviews_df: pd.DataFrame,
    mode: str = "lexicon",
) -> pd.DataFrame:
    """
    Aggregates review text valence and emotional polarization to order_id level.
    """
    rev = reviews_df.copy()
    comments = rev["review_comment_message"].fillna("")
    rev["review_length"] = comments.str.len()
    rev["has_comment"] = (rev["review_length"] > 0).astype(float)

    if mode == "transformer":
        rev["text_sentiment"] = _score_with_transformer(comments)
    elif mode == "lexicon":
        rev["text_sentiment"] = comments.map(score_portuguese_lexicon)
    else:
        raise ValueError(f"Unsupported sentiment mode: {mode}")

    star_valence = (rev["review_score"].fillna(3.0) - 3.0) / 2.0
    rev["combined_valence"] = np.where(
        rev["has_comment"] > 0,
        0.5 * star_valence + 0.5 * rev["text_sentiment"],
        star_valence,
    )

    return (
        rev.groupby("order_id", as_index=False)
        .agg(
            review_score=("review_score", "mean"),
            review_length=("review_length", "mean"),
            review_sentiment=("combined_valence", "mean"),
        )
    )
