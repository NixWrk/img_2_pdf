import json

import pytest

from uniscan.core.processing import PageProcessingRequest
from uniscan.session.photo_binding import bind_photo
from uniscan.session.spread_source import SpreadSource, spread_sources

ROOT, LEFT, RIGHT = "a" * 32, "f" * 32, "1" * 32
DIGEST = "b" * 64


def source(order=()):
    return SpreadSource(ROOT, "camera.jpg", DIGEST, ((RIGHT, "c" * 64), (LEFT, "d" * 64)), order)


def load(identity, record):
    return spread_sources({"entryId": identity, "spreadSources": [json.loads(json.dumps(record))]})


def test_legacy_and_unsplit_requests_are_unchanged(tmp_path):
    request = PageProcessingRequest()
    record = source().to_payload()
    assert "photoOrder" not in record
    legacy = load(LEFT, record)
    assert legacy == (source(),)
    for parents in ((), legacy):
        assert bind_photo(request, LEFT, parents, tmp_path / "original.png") is request


@pytest.mark.parametrize("order", [None, LEFT, [LEFT], [LEFT, LEFT], [LEFT, ROOT], [LEFT, {}]])
def test_invalid_photo_order(order):
    with pytest.raises(ValueError, match="photo leaf order"):
        load(LEFT, dict(source().to_payload(), photoOrder=order))


@pytest.mark.parametrize("identity,leaf", [(LEFT, 1), (RIGHT, 2), (LEFT, 0)])
def test_bind_in_camera_order(tmp_path, identity, leaf):
    parent = (
        source((LEFT, RIGHT))
        if leaf
        else SpreadSource(ROOT, "single.jpg", DIGEST, ((LEFT, "d" * 64),), (LEFT,))
    )
    parents = load(identity, parent.to_payload())
    assert parents == (parent,)
    request = PageProcessingRequest()
    bound = bind_photo(request, identity, parents, tmp_path / identity / "original.png")
    assert bound is not request and request.photo_input is None
    assert bound.photo_input.path == tmp_path / ROOT / "raw.png"
    assert bound.photo_input.digest == DIGEST
    assert bound.photo_input.leaf == leaf
