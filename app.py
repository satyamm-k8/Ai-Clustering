"""
SensorField backend (Flask).   Run:  python app.py   then open http://127.0.0.1:5000
All numbers come from Python: the dataset (data/wsn_dataset.csv), the
simulation (simulation.py) and the ML model (ml.py).
"""
from functools import lru_cache

from flask import Flask, jsonify, render_template, request

import ml
import simulation as sim

app = Flask(__name__)
DATA = ml.load()


@lru_cache(maxsize=1)
def _model():
    return ml.train(DATA)


@lru_cache(maxsize=32)
def _run(k, seed):
    ai, le = sim.compare(k=k, seed=seed)
    pack = lambda r: {
        "name": r.name, "alive": r.alive, "energy": r.energy_pct,
        "delivered": r.delivered, "frames": r.frames,
        "first": r.first_dead, "half": r.half_dead, "last": r.all_dead,
    }
    return {"ai": pack(ai), "leach": pack(le)}


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/dataset")
def api_dataset():
    return jsonify(ml.summary(DATA))


@app.get("/api/layout")
def api_layout():
    pos = sim.load_layout()
    return jsonify({"nodes": pos.round(1).tolist(), "sink": sim.SINK.tolist(), "size": 200})


@app.get("/api/model")
def api_model():
    return jsonify(_model())


@app.get("/api/simulate")
def api_simulate():
    k = max(4, min(40, request.args.get("k", 25, type=int)))
    seed = request.args.get("seed", 1, type=int)
    return jsonify(_run(k, seed))


if __name__ == "__main__":
    app.run(debug=True)
