"""Input contract and auditable, immutable load records."""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Route:
    minutes: int
    cost: int


@dataclass(frozen=True)
class Order:
    id: str
    minute: int
    origin: str
    destination: str
    cargo: str
    boxes: int


@dataclass(frozen=True)
class Problem:
    capacity: int
    max_wait: int
    routes: Dict[Tuple[str, str], Route]
    orders: List[Order]


@dataclass(frozen=True)
class Load:
    order_id: str
    boxes: int
    minute: int
    station: str


@dataclass
class Trip:
    origin: str
    via: Optional[str]
    destination: str
    cargo: str
    departure: int
    arrival: int
    cost: int
    loads: List[Load] = field(default_factory=list)


def _text(row, name):
    value = row.get(name)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a non-blank string without outer whitespace")
    return value


def _integer(row, name, lower=1):
    value = row.get(name)
    if type(value) is not int or value < lower:
        raise ValueError(f"{name} must be an integer >= {lower}")
    return value


def _records(data, name):
    rows = data.get(name)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{name} must be an array of objects")
    return rows


def parse_problem(data: dict) -> Problem:
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    capacity = _integer(data, "capacity")
    max_wait = _integer(data, "max_wait", 0)
    routes = {}
    for row in _records(data, "routes"):
        edge = _text(row, "from"), _text(row, "to")
        if edge[0] == edge[1] or edge in routes:
            raise ValueError(f"Duplicate or self-directed route {edge}")
        routes[edge] = Route(_integer(row, "minutes"), _integer(row, "cost"))

    orders = []
    seen = set()
    for row in _records(data, "orders"):
        order = Order(_text(row, "id"), _integer(row, "minute", 0),
                      _text(row, "origin"), _text(row, "destination"),
                      _text(row, "cargo"), _integer(row, "boxes"))
        if order.id in seen:
            raise ValueError(f"Duplicate order ID {order.id}")
        if (order.origin, order.destination) not in routes:
            raise ValueError(f"Missing direct route for order {order.id}")
        seen.add(order.id)
        orders.append(order)
    return Problem(capacity, max_wait, routes, sorted(orders, key=lambda o: o.minute))


def read_problem(path: Path) -> Problem:
    return parse_problem(json.loads(path.read_text(encoding="utf-8-sig")))
