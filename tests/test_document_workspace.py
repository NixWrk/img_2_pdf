from types import SimpleNamespace

import pytest

from uniscan.application.document_workspace import DocumentWorkspace


def page(identity, *, review=False, crop="applied", recipe=None):
    return SimpleNamespace(
        entry_id=identity, name="same-name.png", needs_review=review, crop_state=crop,
        committed_processing=SimpleNamespace(recipe=recipe) if recipe else None,
    )


def test_filter_then_reorder_preserves_page_identity_and_document_order():
    session = SimpleNamespace(entries=[page("a"), page("b", review=True), page("c"),
                                       page("d", review=True)])
    workspace = DocumentWorkspace(session)
    workspace.set_filter("attention")
    assert [(row.entry_id, row.document_index) for row in workspace.rows()] == [("b", 1), ("d", 3)]
    chosen = workspace.rows()[1].entry_id
    session.entries = [session.entries[3], *session.entries[:3]]
    assert workspace.index_for_id(chosen) == 0
    assert workspace.indices_for_ids([chosen]) == [0]
    assert [row.entry_id for row in workspace.rows()] == ["d", "b"]


def test_removed_page_cannot_resolve_to_a_different_page():
    session = SimpleNamespace(entries=[page("a"), page("b")])
    workspace = DocumentWorkspace(session)
    session.entries.pop(0)
    assert workspace.index_for_id("a") is None
    assert workspace.targets(["a"]) == ()
    assert workspace.targets(["a"], all_pages=True) == ("b",)


def test_attention_includes_processing_errors_and_unchecked_boundaries():
    workspace = DocumentWorkspace(SimpleNamespace(entries=[page("a"), page("b", crop="none")]))
    workspace.set_filter("attention")
    assert [row.entry_id for row in workspace.rows(error_ids=["a"])] == ["a", "b"]
    assert [row.entry_id for row in workspace.rows()] == ["b"]


def test_custom_filter_does_not_label_automatic_processing_as_manual():
    automatic = SimpleNamespace(perspective_points=None, deskew_method="hybrid",
                                dewarp_model=None, shadow_protected_region=None)
    custom = SimpleNamespace(perspective_points=None, deskew_method="manual",
                             dewarp_model=None, shadow_protected_region=None)
    workspace = DocumentWorkspace(SimpleNamespace(entries=[page("a", recipe=automatic),
                                                          page("b", recipe=custom)]))
    workspace.set_filter("custom")
    assert [row.entry_id for row in workspace.rows()] == ["b"]
    assert workspace.targets(["b", "missing"]) == ("b",)


def test_invalid_filter_is_rejected_without_changing_navigation():
    workspace = DocumentWorkspace(SimpleNamespace(entries=[page("a")]))
    with pytest.raises(ValueError, match="Unknown page filter"):
        workspace.set_filter("unknown")
    assert workspace.page_filter == "all"
