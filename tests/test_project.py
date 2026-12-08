"""Regression tests for the ManimCE project configuration and bundled assets."""

from pathlib import Path

import pytest

from ManimCE import draw_fourier


REQUIRED_ASSETS = {"c_clef.svg", "music_symbols.svg", "蓝兔.svg"}


def test_required_svg_assets_exist() -> None:
    """Every SVG used by the bundled example scenes must remain available."""
    available_assets = {path.name for path in draw_fourier.SVG_ASSET_DIR.glob("*.svg")}
    missing_assets = REQUIRED_ASSETS - available_assets
    assert not missing_assets, f"Missing SVG assets: {sorted(missing_assets)}"


@pytest.mark.parametrize(
    ("scene_class", "asset_name"),
    [
        (draw_fourier.SVGDefault, "c_clef.svg"),
        (draw_fourier.ZoomedActivate, "c_clef.svg"),
        (draw_fourier.ZoomedConfig, "c_clef.svg"),
        (draw_fourier.FourierOfPathsSVG, "music_symbols.svg"),
        (draw_fourier.FourierOfPathsMySVG, "蓝兔.svg"),
    ],
)
def test_scene_default_asset_is_resolvable(scene_class: type, asset_name: str) -> None:
    """Scene construction must retain its own asset config without leaking kwargs."""
    scene = scene_class()
    expected_path = draw_fourier.SVG_ASSET_DIR / asset_name
    assert Path(scene.file_name) == expected_path
    assert expected_path.is_file()


def test_svg_scene_respects_requested_run_time() -> None:
    """AbstractFourierFromSVG must forward the caller's run time unchanged."""
    scene = draw_fourier.SVGDefault(run_time=3)
    assert scene.run_time == 3


@pytest.mark.parametrize(
    ("scene_class", "attribute_name"),
    [
        (draw_fourier.FourierCirclesScene, "colors"),
        (draw_fourier.FourierCirclesScene, "vector_config"),
        (draw_fourier.FourierCirclesScene, "circle_config"),
        (draw_fourier.FourierCirclesScene, "interpolate_config"),
        (draw_fourier.FourierCirclesScene, "zoom_camera_to_full_screen_config"),
        (draw_fourier.AbstractFourierOfTexSymbol, "tex_config"),
        (draw_fourier.AbstractFourierFromSVG, "svg_config"),
        (draw_fourier.FourierOfPaths, "tex_config"),
        (draw_fourier.FourierOfPaths, "svg_config"),
        (draw_fourier.CustomAnimationExample, "fourier_symbol_config"),
    ],
)
def test_mutable_scene_defaults_are_instance_owned(scene_class: type, attribute_name: str) -> None:
    """Each scene instance must own its mutable configuration objects."""
    first_scene = scene_class()
    second_scene = scene_class()

    assert getattr(first_scene, attribute_name) is not getattr(second_scene, attribute_name)


@pytest.mark.parametrize(
    ("scene_class", "argument_name", "attribute_name"),
    [
        (
            draw_fourier.FourierCirclesScene,
            "vector_config",
            "vector_config",
        ),
        (
            draw_fourier.CustomAnimationExample,
            "fourier_symbol_config",
            "fourier_symbol_config",
        ),
    ],
)
def test_scene_copies_caller_owned_config(
    scene_class: type,
    argument_name: str,
    attribute_name: str,
) -> None:
    """Scene construction must not retain caller-owned mutable dictionaries."""
    config = {"stroke_width": 1.7}

    scene = scene_class(**{argument_name: config})

    assert getattr(scene, attribute_name) == config
    assert getattr(scene, attribute_name) is not config
