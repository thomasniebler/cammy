"""A config.json with mistakes: reported, never silently dropped, never lost."""

import json

import pytest

from cammy.common.config import CammyConfig, ConfigManager
from cammy.common.diagnostics import find_problems
from cammy.server import RestAPI


def _manager(tmp_path, text):
    (tmp_path / "config.json").write_text(text, encoding="utf-8")
    manager = ConfigManager(tmp_path)
    manager.load()
    return manager


def test_everything_cammy_saves_loads_without_a_problem(tmp_path):
    ConfigManager(tmp_path).save(CammyConfig())
    manager = ConfigManager(tmp_path)
    # (as JSON, because the one tuple comes back as a list)
    assert json.dumps(manager.load().to_dict()) == json.dumps(CammyConfig().to_dict())
    assert manager.load_problem is None


def test_no_file_is_no_problem(tmp_path):
    manager = ConfigManager(tmp_path)
    manager.load()
    assert manager.load_problem is None


def test_invalid_json_names_the_line(tmp_path):
    manager = _manager(tmp_path, '{\n  "camera": { "baseline_cm": 18, }\n}')
    what, fix = manager.load_problem
    assert "line 2" in what and "defaults" in what
    assert str(manager.config_file) in fix


@pytest.mark.parametrize("content", [b"\xff\xfe{}", b"[1, 2]", b""])
def test_unusable_files_do_not_stop_the_start(tmp_path, content):
    (tmp_path / "config.json").write_bytes(content)
    manager = ConfigManager(tmp_path)
    assert manager.load().to_dict() == CammyConfig().to_dict()
    assert manager.load_problem is not None


def test_a_wrong_name_costs_only_that_setting(tmp_path):
    manager = _manager(tmp_path, '{"camera": {"baselin_cm": 18, "second_device_index": 2}, "cam": {}}')
    assert manager.get().camera.second_device_index == 2
    what, _ = manager.load_problem
    assert "camera.baselin_cm does not exist (did you mean baseline_cm?)" in what
    assert "cam does not exist" in what


@pytest.mark.parametrize("name, value", [
    ("baseline_cm", "18"), ("second_device_index", "2"), ("second_device_index", True),
    ("device_index", 1.5), ("device_index", None), ("auto_exposure", "yes"),
])
def test_a_wrong_type_keeps_the_default(tmp_path, name, value):
    manager = _manager(tmp_path, json.dumps({"camera": {name: value}}))
    assert manager.get().to_dict() == CammyConfig().to_dict()
    assert f"camera.{name} cannot be {json.dumps(value)}" in manager.load_problem[0]


def test_harmless_spellings_are_accepted(tmp_path):
    manager = _manager(tmp_path, json.dumps({
        "camera": {"baseline_cm": 18, "device_index": 2.0, "second_device_index": None},
        "action": {"scroll_gesture": None},
    }))
    assert manager.load_problem is None
    assert manager.get().camera.device_index == 2
    assert manager.get().action.scroll_gesture == ""


def test_saving_keeps_a_copy_of_the_file_with_problems(tmp_path):
    original = '{"camera": {"baseline_cm": 18,}}'
    manager = _manager(tmp_path, original)
    manager.update({"camera": {"device_index": 1}})
    manager.update({"camera": {"device_index": 2}})
    backup = tmp_path / "config.json.broken"
    assert backup.read_text() == original
    assert str(backup) in manager.load_problem[1]
    assert len(list(tmp_path.iterdir())) == 2

    # The next mistake does not overwrite the first copy
    _manager(tmp_path, "{").update({"camera": {"device_index": 3}})
    assert backup.read_text() == original
    assert (tmp_path / "config.json.broken-2").read_text() == "{"


def test_a_good_file_is_saved_without_a_copy(tmp_path):
    _manager(tmp_path, "{}").update({"camera": {"device_index": 1}})
    assert [p.name for p in tmp_path.iterdir()] == ["config.json"]


def test_the_status_lists_it_first(tmp_path):
    api = RestAPI.__new__(RestAPI)
    for name in ("_camera", "_second_camera", "_action_executor", "_hand_pipeline",
                 "_pose_pipeline", "_stereo_pipeline"):
        setattr(api, name, None)
    api._config_manager = _manager(tmp_path, "{")
    problems = api.find_problems()
    assert problems[0].id == "config"
    assert "config.json" in problems[0].message


def test_no_config_problem_is_not_listed():
    problems = find_problems(0, 0.0, None, "ydotool", "hyprland", True, True)
    assert problems == []
