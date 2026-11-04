from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from scripts.data_processing import representations


def _structure(formula: tuple[str, ...], lattice: float) -> str:
    return str(
        Structure(
            Lattice.cubic(lattice),
            list(formula),
            [[index / len(formula)] * 3 for index in range(len(formula))],
        )
    )


def test_composition_is_fractional_and_invariant_to_cell_size() -> None:
    first = representations.parse_structure_text(_structure(("K", "S"), 3.5))
    second = representations.parse_structure_text(_structure(("K", "S"), 12.0))
    matrix, names = representations.composition_matrix([first, second])
    assert names == ("K", "S")
    np.testing.assert_allclose(matrix, [[0.5, 0.5], [0.5, 0.5]])
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)


def test_ofm_is_1024_dimensions() -> None:
    pytest.importorskip("matminer")
    structure = _structure(("Si", "O"), 4.0)
    result = representations.build_structure_representation(
        pd.DataFrame(
            {
                "structure": [structure, structure],
                "structure_description": ["SiO crystal", "SiO crystal"],
            }
        ),
        backend="ofm",
    )
    assert result.matrix.shape == (2, 1024)
    assert len(result.feature_names) == 1024


def test_text_representation_records_template_quality(monkeypatch: pytest.MonkeyPatch) -> None:
    structure = _structure(("K", "S"), 4.0)
    monkeypatch.setattr(
        representations,
        "_embed_texts",
        lambda texts, *, text_model, batch_size: np.ones((len(texts), 3), dtype=np.float32),
    )
    result = representations.build_structure_representation(
        pd.DataFrame(
            {
                "structure": [structure, structure],
                "structure_description": [
                    "KS structure with 2 atomic sites.",
                    "KS structure with 2 atomic sites.",
                ],
            }
        ),
        backend="text_embedding",
    )
    quality = result.metadata["text_quality"]
    assert quality["is_template_dominated"]
    assert quality["unique_text_fraction"] == 0.5


def test_representation_disk_cache_survives_memory_cache_clear(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    structure = _structure(("K", "S"), 4.0)
    frame = pd.DataFrame(
        {"structure": [structure, structure], "structure_description": ["KS crystal", "KS crystal"]}
    )
    first = representations.build_structure_representation(
        frame, backend="composition", cache_dir=tmp_path
    )
    assert first.metadata["cache_path"]
    representations._REPRESENTATION_MEMORY_CACHE.clear()
    monkeypatch.setattr(
        representations,
        "_build_structure_representation_uncached",
        lambda *args, **kwargs: pytest.fail("disk cache was not reused"),
    )
    second = representations.build_structure_representation(
        frame, backend="composition", cache_dir=tmp_path
    )
    np.testing.assert_array_equal(second.matrix, first.matrix)
    assert second.metadata["cache_path"] == first.metadata["cache_path"]
