# xfc-conv-pillow

Raster image conversions with Pillow: PNG, JPEG, WebP, GIF, BMP, TIFF

| | |
|---|---|
| Module id | `conv.pillow` |
| Kind | converter |
| Manifest | [`pyproject.toml`](pyproject.toml) → `[tool.xfc]` |

Part of [XFileConverter](https://github.com/XFileConverter). See
[xfc-docs](https://github.com/XFileConverter/xfc-docs) for the architecture and conventions.

## Settings

| Setting | Default | |
|---|---|---|
| `max_megapixels` | `1000` | Larger images are refused (decompression-bomb guard); `0` = no limit. Replaces Pillow's own limit of about 179 megapixels. |

```sh
xfc-cli config set conv.pillow max_megapixels 2000
```

## Development

```sh
uv sync          # creates .venv with the dev dependencies
uv run pytest    # tests
uvx ruff check . && uvx ruff format .
```

## Releasing

Set `project.version` in `pyproject.toml`, commit, then push a matching tag `vX.Y.Z`.
CI builds and publishes the release (`xfcdev.py release xfc-conv-pillow X.Y.Z` does all of it).
Pre-releases (`X.Y.Zrc1`, `a1`, `b1`) are published on the beta channel.
