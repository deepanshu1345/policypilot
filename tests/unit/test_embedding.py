"""The offline embedding backend: deterministic, normalised, no download."""

from __future__ import annotations

import numpy as np
import pytest

from policypilot.ingest.embedding import HashingEmbedder, build_embedder

LEAVE = "Employees receive 24 days of annual leave each year."
LEAVE_AGAIN = "Annual leave for employees is 24 days each year."
VPN = "Connect to the VPN using the company certificate."


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


def test_the_same_text_always_gives_the_same_vector(embedder):
    assert np.array_equal(embedder.embed_query(LEAVE), embedder.embed_query(LEAVE))
    assert np.array_equal(embedder.embed_query(LEAVE), HashingEmbedder().embed_query(LEAVE))


def test_vectors_have_the_dimension_the_schema_stores(embedder):
    assert embedder.embed_query(LEAVE).shape == (384,)
    assert embedder.embed_documents([LEAVE, VPN]).shape == (2, 384)


def test_vectors_are_unit_length_so_cosine_is_a_dot_product(embedder):
    matrix = embedder.embed_documents([LEAVE, VPN])

    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_shared_vocabulary_moves_two_texts_closer_than_unrelated_ones(embedder):
    leave, leave_again, vpn = (embedder.embed_query(text) for text in (LEAVE, LEAVE_AGAIN, VPN))

    assert float(leave @ leave_again) > float(leave @ vpn)


def test_text_with_no_usable_words_is_a_zero_vector_not_a_crash(embedder):
    vector = embedder.embed_query("--- !!! ---")

    assert vector.shape == (384,)
    assert not np.isnan(vector).any()
    assert np.linalg.norm(vector) in (0.0, pytest.approx(0.0))


def test_an_empty_batch_returns_an_empty_matrix_of_the_right_shape(embedder):
    assert embedder.embed_documents([]).shape == (0, 384)


def test_case_and_punctuation_do_not_change_the_vector(embedder):
    assert np.array_equal(
        embedder.embed_query("Annual leave!"), embedder.embed_query("  annual   LEAVE  ")
    )


def test_the_hashing_backend_is_the_default_so_nothing_downloads():
    assert build_embedder().name == "hashing"


def test_an_unknown_backend_is_rejected_clearly():
    with pytest.raises(ValueError, match="unknown embedding backend"):
        build_embedder("word2vec")


def test_asking_for_the_real_model_without_it_installed_says_how_to_fix_it():
    """The error has to name the fix, or a clone just sees ModuleNotFoundError."""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="make models"):
            build_embedder("local")
    else:
        pytest.skip("sentence-transformers is installed; the fallback path cannot be tested")
