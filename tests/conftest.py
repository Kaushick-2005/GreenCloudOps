import pytest

from greencloudops import config
from greencloudops.config import load_config, quick_config


@pytest.fixture(scope="session")
def cfg():
    return quick_config(load_config())


@pytest.fixture(scope="session")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("gco")


@pytest.fixture(scope="session")
def trained(cfg, workdir):
    """Quick-trained predictor, saved under a temp project root so the repo's models/ is never touched."""
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "ROOT", workdir)
    from greencloudops.experiments import train

    pred, _ = train(cfg, verbose=False)
    yield pred, workdir
    mp.undo()
