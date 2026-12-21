"""Pure-stdlib YAML subset loader for quantlab_core/requirements catalogs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

_REQ_DIR = Path(__file__).resolve().parent


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    try:
        if any(ch in val for ch in (".", "e", "E")) and not val.startswith("0x"):
            return float(val)
        return int(val)
    except ValueError:
        return val


def _strip_inline_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif (
            ch == "#"
            and not in_single
            and not in_double
            and (idx == 0 or line[idx - 1].isspace())
        ):
            return line[:idx]
    return line


def load_yaml_text(text: str) -> dict[str, Any]:
    """Load YAML mapping using PyYAML if available, else deterministic stdlib subset parser."""
    try:
        import yaml  # type: ignore[import-not-found]

        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        loaded = yaml.load(text, Loader=loader)
        return dict(loaded) if isinstance(loaded, dict) else {}
    except ImportError:
        pass

    tokens: list[tuple[int, str]] = []
    for raw in text.splitlines():
        cleaned = _strip_inline_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    def parse_block(pos: int, base_indent: int) -> tuple[Any, int]:
        if pos >= len(tokens):
            return {}, pos
        if tokens[pos][1].startswith("- "):
            items: list[Any] = []
            while pos < len(tokens):
                ind, txt = tokens[pos]
                if ind < base_indent or not txt.startswith("- "):
                    break
                if ind > base_indent:
                    break
                rest = txt[2:].strip()
                if not rest:
                    child, pos = parse_block(pos + 1, base_indent + 2)
                    items.append(child)
                elif ":" in rest and not rest.startswith(('"', "'")):
                    k, v = rest.split(":", 1)
                    item_dict: dict[str, Any] = {}
                    val_str = v.strip()
                    if val_str:
                        item_dict[k.strip()] = _parse_scalar(val_str)
                        pos += 1
                    else:
                        child, pos = parse_block(pos + 1, base_indent + 4)
                        item_dict[k.strip()] = child
                    # Continue reading additional keys at indent >= base_indent + 2
                    if pos < len(tokens) and tokens[pos][0] > base_indent and not tokens[pos][1].startswith("- "):
                        sub_dict, pos = parse_block(pos, tokens[pos][0])
                        if isinstance(sub_dict, dict):
                            item_dict.update(sub_dict)
                    items.append(item_dict)
                else:
                    items.append(_parse_scalar(rest))
                    pos += 1
            return items, pos

        mapping: dict[str, Any] = {}
        while pos < len(tokens):
            ind, txt = tokens[pos]
            if ind < base_indent or txt.startswith("- "):
                break
            if ind > base_indent:
                break
            if ":" not in txt:
                pos += 1
                continue
            k, v = txt.split(":", 1)
            key = k.strip()
            val_str = v.strip()
            if val_str:
                mapping[key] = _parse_scalar(val_str)
                pos += 1
            else:
                if pos + 1 < len(tokens) and tokens[pos + 1][0] > ind:
                    child, pos = parse_block(pos + 1, tokens[pos + 1][0])
                    mapping[key] = child
                else:
                    mapping[key] = {}
                    pos += 1
        return mapping, pos

    parsed, _ = parse_block(0, tokens[0][0] if tokens else 0)
    return parsed if isinstance(parsed, dict) else {}


@lru_cache(maxsize=4)
def load_requirements_yaml(filename: str) -> dict[str, Any]:
    """Load and cache a YAML catalog shipped in quantlab_core/requirements/."""
    path = _REQ_DIR / filename
    return load_yaml_text(path.read_text(encoding="utf-8"))
