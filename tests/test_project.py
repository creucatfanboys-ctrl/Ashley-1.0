from pathlib import Path


def test_model_config_exists():
    assert Path("configs/ashley-1.0.yaml").is_file()


def test_package_version():
    from ashley import __version__

    assert __version__ == "0.1.0"
