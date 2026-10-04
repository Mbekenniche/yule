import importlib.metadata


# Checks that the package is installed in the environment.
def test_version_package():
    assert importlib.metadata.version("yule")
