# SensorField: AI clustering and routing for WSNs

## Run in VS Code
1. File > Open Folder > select `wsn-ai`.
2. Terminal > New Terminal, then:
   python -m venv .venv
   .venv\Scripts\activate        (Windows)   or   source .venv/bin/activate  (Mac/Linux)
   pip install -r requirements.txt
   python app.py
3. Open http://127.0.0.1:5000

No internet needed once packages are installed (no CDN, no web fonts).

## Terminal-only demo
   python simulation.py     # LEACH vs AI results table
   python ml.py             # dataset summary + ML model accuracy

## Files
- data/wsn_dataset.csv      your dataset (500 sensors, 12 snapshots)
- simulation.py             radio model, LEACH, AI framework (k-means, score election, Dijkstra)
- ml.py                     dataset stats + Random Forest "will this sensor die?" model
- app.py                    Flask backend: /api/layout, /api/dataset, /api/model, /api/simulate?k=25
- templates/, static/       frontend (HTML, CSS, JS)

## Where to tweak
- Election weights (0.5/0.3/0.2): head_scores() in simulation.py
- Routing battery penalty: dijkstra_routes() in simulation.py
- Radio constants: top of simulation.py
- Colours: :root in static/css/style.css
