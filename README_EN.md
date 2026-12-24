# SuperSaver · Freight dispatch simulator

**How can a fleet pick up freight at multiple stops, deliver every box on time and keep total transport costs down?**

SuperSaver weighs the cost of a detour against the cost of sending another truck for freight left behind. It helps dispatchers choose which trucks to send, in what order to visit the stops and how many boxes to load at each one.

## Three core ideas

1. **Predict freight remaining on arrival.** Use arrival times and spare capacity to estimate how many boxes earlier trucks will collect, so later trucks can avoid empty stops.
2. **Plan routes jointly.** Compare candidate routes across trucks and choose the highest-scoring combination that avoids competing for the same pickup stops. The score accounts for uncertainty in projected savings.
3. **Reserve space for later stops.** Price the remaining freight before deciding whether taking fewer boxes at the first stop could save a separate trip farther along the route.

[中文](README.md) · [38-second animation](assets/dispatch.mp4) · [Two-truck replay](examples/replay.html) · [Multi-stop lab](examples/lab.html)

## Two trucks have room for the same eight boxes. Which one should take the detour?

[![Two trucks compete for a single pickup. Open the video to see the two routes.](assets/replay.png)](assets/dispatch.mp4)

## Try the example

Run from the project root with Python 3.9 or later. Only the standard library is required.

```bash
python3 run.py
python3 run.py --input data/story.json --out runs/story.json
python3 -m unittest discover -s tests -v
```

The second command creates a new JSON file with summaries, trips, loads and candidate decisions. Use a fresh filename for each export. For an offline animated walkthrough in Chinese, open [examples/replay.html](examples/replay.html) in a browser after downloading the project.

At 09:28, the green truck could reach C at 09:40. Eight boxes are waiting there. The orange truck has ten free slots and arrives at 09:31. With that commitment factored in, the green truck can wait seven more minutes and take the direct route. Both plans finish at 09:57.

| Policy | What the planner sees | Trips | Empty stops | Cost |
|---|---|---:|---:|---:|
| `direct` | Dispatch full loads or wait until the deadline | 3 | 0 | 326 |
| `stock` | Consider pickups using visible freight | 2 | 1 | 288 |
| `reserved` | Also replay vehicles already in transit | 2 | 0 | 252 |
| `forecast` | Also replay paired historical arrival windows | 2 | 0 | 252 |

Accounting for trucks in transit saves 36 simulated cost units, or 12.5% relative to the stock-only plan. With fewer than four eligible history windows, the forecast policy falls back to the reservation policy.

## Why take only five of nine boxes?

In the [multi-stop teaching example](examples/lab.html), a truck has 16 slots. Loading only five boxes at P leaves room for six at Q and five at R. The four boxes left at P can travel with eleven later arrivals. This replaces three trips costing 237 units with two costing 194. Open the example locally to compare the two manifests.

For a separate experiment, generate a synthetic network and compare six waiting limits of **15, 30, 45, 60, 90 and 120 minutes**. For waits of up to 15 minutes, the planner compares direct trips with a stock-based pickup rule. For longer waits it also tests joint routes, reserved space and revised plans at the second stop.

```bash
python3 -m research --out runs/demo
```

Use a new output directory each time. To choose your own waiting limits, append an option such as `--wait 15 60 120`. In the lab, choose “打开本地车单” and open `runs/demo/runs.json`. The lab works offline. The [research guide in Chinese](docs/research.md) covers time splits, validation and replay. The built-in teaching case is separate from the generated experiment.

## Compare policies under changing deadlines

```bash
python3 examples/generate.py --cycles 36 --seed 19 | python3 run.py --input - --wait 15 30 45
```

The synthetic generator creates competing pickups and a recurring second wave of orders at the origin. Leaving early can force another direct trip.

| Maximum wait | Direct | Stock | Reserved | Forecast |
|---|---:|---:|---:|---:|
| 15 min | 24,048 | **21,888** | **21,888** | 22,188 |
| 30 min | 19,512 | 19,792 | 19,252 | **18,172** |
| 45 min | 19,512 | 17,736 | **16,692** | 16,854 |

At 30 minutes the forecast policy saves 6.87% against direct dispatch. With a 15-minute limit, it costs 300 more than the reservation policy. The pattern is specific to this synthetic workload.

## Supply your own scenario

Use [data/story.json](data/story.json) as a starting point. Save a UTF-8 JSON object with these fields.

| Field | Contract |
|---|---|
| `capacity` | Positive integer, boxes per vehicle |
| `max_wait` | Non-negative integer, slack beyond each order's direct journey in minutes |
| `routes` | Unique directed edges with `from`, `to`, positive integer `minutes` and `cost` |
| `orders` | Unique string `id`, non-negative release `minute`, string `origin`, `destination`, `cargo`, positive integer `boxes` |

Each order needs a direct edge. Cargo is pooled only within a common destination and cargo class. Vehicles are available on demand. The lightweight simulator allows one intermediate pickup and research mode allows two. Travel time and costs are fixed. The simulator does not model dock congestion, fleet positioning or return trips.

Every plan is [independently checked](src/verify.py) for route cost, timing, capacity, cargo conservation and FIFO. In the export, `decisions` contains alternatives considered by the planner. A vehicle actually dispatched appears in `trips`, with its observed pickups in `loads`.

## Provenance

This standalone implementation grew out of a logistics scheduling project by team 超级省省省. It uses invented stations, prices and freight. Both the sample and the generator are included. No organizer materials, private records or pretrained parameters are needed.

[MIT license](LICENSE) · [Project workflow in Chinese](docs/workflow.md)
