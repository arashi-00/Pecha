"""Web Search panel tests: behaviour, not just construction (offscreen Qt)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pecha.application.settings_service import SettingsService
from pecha.application.websearch.service import WebSearchService
from pecha.infrastructure.settings.qsettings_store import QSettingsStore
from pecha.infrastructure.websearch.client import WebImageResult
from pecha.presentation.websearch import WebSearchPanel


class _FakeService:
    def __init__(self, enabled: bool = False) -> None:
        self._enabled = enabled
        self.queries: list[str] = []
        self.face_lane = False
        self.image_lane = False

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "running": False,
            "binary_path": "/usr/bin/pecha-webengine",
            "base_url": "",
        }

    @property
    def face_lane_available(self) -> bool:
        return self.face_lane

    @property
    def image_lane_available(self) -> bool:
        return self.image_lane

    def ensure_started(self) -> str:
        return "http://127.0.0.1:7000"

    def image_search(self, text: str, **kwargs: Any) -> list[WebImageResult]:
        self.queries.append(text)
        self.last_session = kwargs.get("session")
        return [
            WebImageResult(
                rank=1,
                title="Owl",
                engine="google",
                image_url="https://example.com/owl.jpg",
                width=800,
                height=600,
                source_domain="example.com",
            )
        ]

    def export_records(self, items: list[Any], **kwargs: Any) -> list[dict[str, Any]]:
        records = []
        for item in items:
            result = getattr(item, "result", item)
            score = getattr(item, "score", None)
            records.append(
                {
                    "query": kwargs.get("query", ""),
                    "rank": result.rank,
                    "engine": result.engine,
                    "title": result.title,
                    "image_url": result.image_url,
                    "score": score,
                }
            )
        return records

    def sessions(self) -> list[Any]:
        from pecha.infrastructure.websearch.client import SessionInfo

        return [
            SessionInfo("facebook", "https://www.facebook.com/login", True),
            SessionInfo("instagram", "https://www.instagram.com/accounts/login/", False),
        ]

    def start_session_login(self, name: str) -> Any:
        self.queries.append(f"login:{name}")
        return object()

    def finish_session_login(self, handle: Any) -> int:
        self.queries.append("finish-login")
        return 0

    def search_by_text(self, text: str, **kwargs: Any) -> list[Any]:
        from pecha.application.websearch.faces import ScoredWebResult

        self.queries.append(f"imagtext:{text}:{kwargs.get('threshold')}")
        return [
            ScoredWebResult(
                WebImageResult(
                    rank=1,
                    title="Owl image",
                    engine="google",
                    image_url="https://example.com/owl.jpg",
                ),
                score=0.31,
                face_count=0,
            )
        ]

    def search_by_face(self, text: str, probe: Any, **kwargs: Any) -> list[Any]:
        from pecha.application.websearch.faces import ScoredWebResult

        self.queries.append(f"face:{text}:{kwargs.get('threshold')}")
        return [
            ScoredWebResult(
                WebImageResult(
                    rank=1,
                    title="Owl person",
                    engine="bing",
                    image_url="https://example.com/person.jpg",
                    source_domain="example.com",
                ),
                score=0.87,
                face_count=1,
            )
        ]


class _FakeProjectService:
    """Consent-aware stand-in for ProjectService."""

    def __init__(self, facial_enabled: bool = True) -> None:
        self.facial_enabled = facial_enabled

    @property
    def project(self) -> Any:
        class _P:
            facial_settings: dict[str, Any] = {}

        _P.facial_settings = {"enabled": self.facial_enabled}
        return _P()


def _panel(qapp: Any, service: Any, **kwargs: Any) -> WebSearchPanel:
    messages: list[str] = []
    kwargs.setdefault("project_service", _FakeProjectService())
    panel = WebSearchPanel(service, None, messages.append, **kwargs)
    panel._messages = messages  # type: ignore[attr-defined]
    return panel


def _enabled_service_with_lanes(face: bool = False, image: bool = False) -> _FakeService:
    service = _FakeService(enabled=True)
    service.face_lane = face
    service.image_lane = image
    return service


# ------------------------------------------------------------ construction


def test_panel_disabled_by_default(qapp: Any) -> None:
    panel = _panel(qapp, _FakeService(enabled=False))
    assert "Preferences" in panel.status_label.text()
    assert not panel.search_button.isEnabled()
    assert not panel.progress_bar.isVisible()
    panel.close()


def test_grouped_sections_exist(qapp: Any) -> None:
    from pecha.presentation.qt import QGroupBox

    panel = _panel(qapp, _enabled_service_with_lanes())
    boxes = [b.title() for b in panel.findChildren(QGroupBox)]
    assert any("Search" in b for b in boxes)
    assert any("Re-ranking" in b for b in boxes)
    assert any("sign-in" in b for b in boxes)
    assert any("Results" in b for b in boxes)
    panel.close()


# ------------------------------------------------------------ lane gating


def test_lane_radios_disabled_without_models_with_explanations(qapp: Any) -> None:
    service = _enabled_service_with_lanes(face=False, image=False)
    panel = _panel(qapp, service)
    assert not panel.face_radio.isEnabled()
    assert not panel.image_radio.isEnabled()
    assert "ML/DL Studio" in panel.face_radio.toolTip()  # actionable reason
    assert "ML/DL Studio" in panel.image_radio.toolTip()
    assert panel.none_radio.isEnabled()
    panel.close()


def test_lane_radios_enabled_when_models_available(qapp: Any) -> None:
    service = _enabled_service_with_lanes(face=True, image=True)
    panel = _panel(qapp, service)
    assert panel.face_radio.isEnabled()
    assert panel.image_radio.isEnabled()
    panel.close()


def test_face_lane_blocked_without_facial_consent(qapp: Any) -> None:
    service = _enabled_service_with_lanes(face=True, image=True)
    panel = _panel(
        qapp, service, project_service=_FakeProjectService(facial_enabled=False)
    )
    assert not panel.face_radio.isEnabled()
    assert "Project settings" in panel.face_radio.toolTip()
    assert panel.image_radio.isEnabled()  # image lane unaffected
    panel.close()


def test_face_filter_requires_reference_photo(qapp: Any) -> None:
    service = _enabled_service_with_lanes(face=True, image=True)
    panel = _panel(qapp, service)
    panel.face_radio.setChecked(True)
    panel._on_lane_changed()
    panel.query_edit.setText("owls")
    panel.reference_edit.setText("")  # no photo picked
    panel._search()
    # Inline mode: must refuse before calling the service.
    assert not any(q.startswith("face:") for q in service.queries)
    assert any("reference photo" in m.lower() for m in panel._messages)
    panel.close()


# ------------------------------------------------------------ threshold UX


def test_threshold_defaults_switch_only_from_other_lanes_default(qapp: Any) -> None:
    service = _enabled_service_with_lanes(face=True, image=True)
    panel = _panel(qapp, service)
    assert panel.threshold_spin.value() == 0.40  # initial face-ish default
    panel.image_radio.setChecked(True)
    panel._on_lane_changed()
    assert panel.threshold_spin.value() == 0.20  # switched to image default
    panel.threshold_spin.setValue(0.33)  # the user chooses their own value
    panel.face_radio.setChecked(True)
    panel._on_lane_changed()
    assert panel.threshold_spin.value() == 0.33  # user value preserved
    panel.close()


# ------------------------------------------------------------ search flows


def test_panel_plain_search_inline(qapp: Any) -> None:
    service = _enabled_service_with_lanes()
    panel = _panel(qapp, service)
    panel.query_edit.setText("owls")
    panel._search()  # coordinator=None -> inline fallback
    assert service.queries == ["owls"]
    assert panel.results_list.count() == 1
    assert "800×600" in panel.results_list.item(0).text()
    panel.close()


def test_panel_face_flow_and_score_label(qapp: Any) -> None:
    service = _enabled_service_with_lanes(face=True)
    panel = _panel(qapp, service)
    panel.face_radio.setChecked(True)
    panel._on_lane_changed()
    panel.query_edit.setText("owls")
    panel.reference_edit.setText("probe.jpg")
    panel._search()
    assert service.queries == ["face:owls:0.4"]
    assert "face 0.870" in panel.results_list.item(0).text()
    panel.close()


def test_panel_image_text_flow(qapp: Any) -> None:
    service = _enabled_service_with_lanes(image=True)
    panel = _panel(qapp, service)
    panel.image_radio.setChecked(True)
    panel._on_lane_changed()
    assert panel.threshold_spin.value() == 0.20
    panel.query_edit.setText("owls")
    panel.reference_edit.setText("")  # no photo -> text ranking
    panel._search()
    assert service.queries == ["imagtext:owls:0.2"]
    assert "image 0.310" in panel.results_list.item(0).text()
    panel.close()


def test_newer_search_supersedes_older_result_render(qapp: Any) -> None:
    """An older queued search finishing late must not overwrite a newer one."""
    service = _enabled_service_with_lanes()
    panel = _panel(qapp, service)

    gen_1 = panel._search_generation + 1
    stale_results = [
        WebImageResult(99, "stale", "old", "https://example.com/stale.jpg")
    ]

    # Register search #1's pending entry (as _submit does), then issue #2.
    panel._search_generation = gen_1
    panel._pending["task-old"] = {
        "done": lambda results: panel._show_results(results, "plain"),
        "generation": gen_1,
    }
    panel._search_generation = gen_1 + 1  # user searches again before #1 finishes
    panel._task_finished("task-old", stale_results)  # stale completion arrives
    assert panel.results_list.count() == 0  # must NOT render
    # The current generation still renders normally.
    panel._pending["task-new"] = {
        "done": lambda results: panel._show_results(results, "plain"),
        "generation": gen_1 + 1,
    }
    panel._task_finished("task-new", stale_results)
    assert panel.results_list.count() == 1
    panel.close()


def test_empty_filtered_results_suggest_lowering_threshold(qapp: Any) -> None:
    service = _enabled_service_with_lanes(face=True)
    panel = _panel(qapp, service)
    panel.face_radio.setChecked(True)
    panel._on_lane_changed()
    panel._show_results([], "face")
    assert any("lowering" in m.lower() for m in panel._messages)
    panel.close()


# ------------------------------------------------------------ sessions


def test_panel_session_login_flow(qapp: Any) -> None:
    service = _enabled_service_with_lanes()
    panel = _panel(qapp, service)
    panel._refresh_sessions()  # inline (coordinator=None)
    assert panel.session_combo.count() == 2
    assert "signed in" in panel.session_combo.itemText(0)
    assert "no profile" in panel.session_combo.itemText(1)
    assert panel.session_login_button.isEnabled()
    assert not panel.session_finish_button.isVisible()  # hidden until pending

    panel.show()  # isVisible() requires a shown ancestor chain
    panel._start_session_login()
    assert service.queries == ["login:facebook"]
    assert panel.session_finish_button.isVisible()
    assert panel.session_finish_button.isEnabled()
    assert not panel.session_login_button.isEnabled()  # one login at a time

    panel._finish_session_login()
    assert service.queries[-1] == "finish-login"
    assert not panel.session_finish_button.isVisible()
    assert panel.session_login_button.isEnabled()  # restored
    panel.close()


def test_panel_session_passthrough_and_save(
    qapp: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    import pecha.presentation.websearch as websearch_module

    service = _enabled_service_with_lanes()
    saved: list[Any] = []
    panel = WebSearchPanel(
        service, None, lambda _m: None,
        project_service=_FakeProjectService(),
        on_import_paths=lambda paths: saved.extend(paths),
    )
    panel._refresh_sessions()
    panel.query_edit.setText("owls")
    panel._search()  # plain mode, no session opted in
    assert getattr(service, "last_session", "unset") is None

    panel.use_session_check.setChecked(True)
    panel._search()
    assert service.last_session == "facebook"

    monkeypatch.setattr(
        websearch_module, "download_image", lambda url, **kw: b"\x89PNG-fake-bytes"
    )
    panel.results_list.item(0).setSelected(True)
    panel._save_selected()  # inline (coordinator=None)
    assert len(saved) == 1
    assert Path(saved[0]).is_file()
    assert saved[0].suffix == ".png"
    panel.close()


# ------------------------------------------------------------ export / wiring


def test_panel_csv_export_columns(qapp: Any, monkeypatch: Any, tmp_path: Path) -> None:
    from pecha.presentation.qt import QFileDialog

    service = _enabled_service_with_lanes()
    panel = WebSearchPanel(
        service, None, lambda _m: None, exporter=object(),
        project_service=_FakeProjectService(),
    )
    panel.query_edit.setText("owls")
    panel._search()
    target = tmp_path / "results.csv"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        staticmethod(lambda *a, **k: (str(target), "CSV")),
    )
    panel._export_results()  # inline (coordinator=None)
    text = target.read_text()
    assert "image_url" in text and "score" in text
    assert "example.com/owl.jpg" in text
    panel.close()


def test_service_wiring_with_real_settings(tmp_path: Path, qapp: Any) -> None:
    settings = SettingsService(QSettingsStore(tmp_path / "settings.ini"))
    service = WebSearchService(settings)
    panel = WebSearchPanel(
        service, None, lambda _msg: None, settings=settings,
        project_service=_FakeProjectService(),
    )
    assert panel.objectName() == "panel.websearch"
    assert not panel.search_button.isEnabled()  # websearch/enabled defaults off
    panel.close()
