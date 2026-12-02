from __future__ import annotations

from typing import Any


def json_parser(obj: dict) -> Any:
    if isinstance(obj.get('$bigint'), str):
        return int(obj['$bigint'], base = 10)
    else:
        return obj

def to_bigint(n: int) -> dict[str, str]:
    return {'$bigint': str(n)}

