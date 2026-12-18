from uvicorn.supervisors import ChangeReload


def test_reload_uses_file_events_not_polling():
    # uvicorn picks its reloader at import time: WatchFilesReload when the
    # watchfiles package is installed, otherwise StatReload, which re-reads
    # every .py file under backend/ (incl. .venv) four times a second and kept
    # one CPU core at ~90 %. This test fails if watchfiles goes missing again.
    assert ChangeReload.__name__ == "WatchFilesReload"
