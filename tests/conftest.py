import pytest

from haptics.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def table(cfg):
    if not cfg.recordings_csv.exists():
        pytest.skip("meta/lmt184_recordings.csv missing: run scripts/prepare_lmt184.py")
    from haptics.data.metadata import read_recordings_table
    return read_recordings_table(cfg.recordings_csv)


@pytest.fixture(scope="session")
def data(cfg):
    if not cfg.cache_file.exists():
        pytest.skip("LMT-184 cache missing: run scripts/prepare_lmt184.py (needs the dataset)")
    from haptics.data.lmt184 import load_cache
    return load_cache(cfg.cache_file)
