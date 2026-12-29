"""REST API + antarmuka web.

    python app.py            -> http://127.0.0.1:5000
    python app.py --https    -> https://127.0.0.1:5000 (sertifikat sementara)
    python app.py --host 0.0.0.0   (dipakai di dalam Docker)
"""
import argparse, os, time
from flask import Flask, jsonify, redirect, request, send_from_directory
from agent import ROOT, SizeAgent

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 4096
agent, STARTED = SizeAgent(), time.time()


def body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


@app.get("/")
def home():
    if os.environ.get("VERCEL"):              # di Vercel, halaman dikirim oleh CDN dari public/
        return redirect("/index.html")
    return send_from_directory(ROOT / "public", "index.html")


@app.get("/ukuran")
def ukuran():
    if os.environ.get("VERCEL"):              # di Vercel, halaman dikirim oleh CDN dari public/
        return redirect("/ukuran.html")
    return send_from_directory(ROOT / "public", "ukuran.html")


@app.post("/recommend")
def recommend():
    result = agent.act(body())
    return jsonify(result), (400 if "errors" in result else 200)


@app.post("/feedback")
def feedback():
    result = agent.learn(body())
    return jsonify(result), (400 if "errors" in result else 200)


@app.post("/ask")
def ask():
    return jsonify(agent.answer(body().get("question")))


@app.get("/health")
def health():
    """Untuk memantau ketersediaan (NFR-03) dan versi model (NFR-08)."""
    return jsonify(status="ok" if agent.model.bundles else "mode_cadangan",
                   uptime_detik=round(time.time() - STARTED), versi_model=agent.model.version)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--https", action="store_true")
    args = ap.parse_args()
    if args.https:
        app.run(args.host, args.port, threaded=True, ssl_context="adhoc")
    else:
        from waitress import serve
        print(f"DULSIZE AI: http://{args.host}:{args.port}")
        serve(app, host=args.host, port=args.port, threads=16)
