import numpy as np

from test_restore_spread import document as document, finish, frame, ids
from uniscan.io.loaders import imwrite_unicode
from uniscan.session.photo_binding import bind_photo


def test_photo_proofs_restore_in_order_after_restart(document, tmp_path):
    c = document()
    photo = tmp_path / "книга.png"
    proof = tmp_path / "proof.png"
    direct = tmp_path / "direct.png"
    assert imwrite_unicode(photo, frame())
    assert imwrite_unicode(proof, frame()[5:, 10:60])
    assert imwrite_unicode(direct, frame()[:, :80])
    job = c.import_paths(
        [proof, proof, direct, proof],
        photo_groups=[(photo, 2), (None, 1), (photo, 1)],
        detect_document=False,
    )
    left, right, plain, single = finish(c, job)
    for path in (photo, proof, direct):
        path.unlink()
    c = document()
    assert not c.can_restore_spread(plain)
    assert c.entry(left).spread_sources[0].photo_order == (left, right)
    assert c.entry(single).spread_sources[0].photo_order == (single,)
    for identity, leaf in ((left, 1), (right, 2), (single, 0)):
        page = c.entry(identity)
        bound = bind_photo(c.recipe(identity), identity, page.spread_sources, page.original_path)
        assert bound.photo_input.leaf == leaf
        np.testing.assert_array_equal(bound.photo_input.render(("raw",)), frame())
    np.testing.assert_array_equal(c.entry(single).current_image, frame()[5:, 10:60])
    last = c.restore_spread(single)
    assert ids(c) == [left, right, plain, last]
    c = document()
    first = c.restore_spread(right)
    assert ids(c) == [first, plain, last]
    for identity in (first, last):
        page = c.entry(identity)
        assert page.name == photo.name and page.crop_state == "none"
        np.testing.assert_array_equal(page.original_image, frame())
    halves = finish(c, c.split_page(last, 0.6))
    assert ids(c) == [first, plain, *halves]


def test_portable_project_carries_the_full_photo(document, tmp_path):
    c = document()
    photo, proof = tmp_path / "source.png", tmp_path / "leaf.png"
    assert imwrite_unicode(photo, frame())
    assert imwrite_unicode(proof, frame()[5:, 10:60])
    (leaf,) = finish(c, c.import_paths([proof], photo_groups=[(photo, 1)], detect_document=False))
    project = tmp_path / "photo.uniscan"
    c.save_project_as(project)
    photo.unlink()
    proof.unlink()
    c.open_project(project)
    (copy,) = finish(c, c.append_original_spread(leaf))
    assert ids(c) == [leaf, copy]
    np.testing.assert_array_equal(c.entry(copy).original_image, frame())
    np.testing.assert_array_equal(c.entry(leaf).current_image, frame()[5:, 10:60])
    restored = c.restore_spread(leaf)
    np.testing.assert_array_equal(c.entry(restored).original_image, frame())


def test_missing_photo_aborts_whole_import(document, tmp_path):
    c = document()
    proof = tmp_path / "proof.png"
    assert imwrite_unicode(proof, frame())
    job = c.import_paths([proof, proof], photo_groups=[(proof, 1), (tmp_path / "missing.png", 1)])
    finish(c, job, expected="error")
    assert not ids(c)
    assert not list(c.session.store.pages_dir.iterdir())
