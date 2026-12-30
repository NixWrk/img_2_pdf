from test_qt_app import application as application, make_window as make_window, qt_app


def test_project_actions_and_redo(make_window, monkeypatch, tmp_path):
    window, controller, ids = make_window(1)
    key = ids[0]
    controller.set_split_ratio(key, 0.62)
    window._poll()
    window.undo_action.trigger()
    window._poll()
    assert not controller.pending_splits
    assert window.redo_action.isEnabled()
    path = tmp_path / "example.uniscan"
    for method in ("getSaveFileName", "getOpenFileName"):
        monkeypatch.setattr(qt_app.QFileDialog, method, lambda *_: (str(path), ""))
    monkeypatch.setattr(
        window, "_choose_document", lambda title, action, switch: window._activate_document(switch)
    )
    window.save_project_action.trigger()
    assert path.is_file()
    window.new_action.trigger()
    assert not controller.session.entries
    window.open_project_action.trigger()
    window._poll()
    assert window.redo_button.isEnabled()
    window.redo_button.click()
    window._poll()
    assert controller.pending_splits == {key: 0.62}
