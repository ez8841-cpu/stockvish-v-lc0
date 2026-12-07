#!/usr/bin/env python3
"""
Pilot script: random 5-piece endgames -> Stockfish + Lc0 -> compare with Syzygy tablebase.

Usage (from the chess-project folder):
    python3 pilot.py            # 20 positions, seed 1
    python3 pilot.py 50 7       # 50 positions, seed 7

Output: results/pilot_<timestamp>.csv and results/pilot_<timestamp>_info.txt
All evaluations are from the point of view of the SIDE TO MOVE.
"""
import csv
import datetime
import os
import random
import sys
import time

import chess
import chess.engine
import chess.syzygy

# ----------------------------------------------------------------------
# SETTINGS (edit these; write them down in your paper)
# ----------------------------------------------------------------------
BASE = os.path.expanduser("~/Documents/chess-project")
SF_PATH = os.path.join(BASE, "stockfish")
LC0_PATH = os.path.join(BASE, "lc0")
LC0_NET = os.path.join(BASE, "t3-512x15x16h-distill2-swa-03477500.pb.gz")
TB_PATH = os.path.join(BASE, "syzygy")

N_POSITIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1

SF_LIMIT = chess.engine.Limit(time=1.0)   # Stockfish: 1 second per position
LC0_LIMIT = chess.engine.Limit(nodes=800)  # Lc0: 800 nodes per position
MULTIPV = 3                                # top 3 moves

SF_OPTIONS = {"Threads": 1, "Hash": 128, "UCI_ShowWDL": True}
LC0_OPTIONS = {"UCI_ShowWDL": True}
LC0_EXTRA_ARGS = ["--backend=blas"]

# Material configurations: (white pieces, black pieces), kings are added automatically.
# Every entry has exactly 3 non-king pieces, so every position has 5 pieces total.
CONFIGS = [
    ("RP", "R"), ("QP", "Q"), ("QP", "R"), ("RB", "R"), ("RN", "R"),
    ("BN", "P"), ("BP", "B"), ("NP", "N"), ("RP", "B"), ("Q", "RP"),
]
# ----------------------------------------------------------------------

PIECE = {"Q": chess.QUEEN, "R": chess.ROOK, "B": chess.BISHOP,
         "N": chess.KNIGHT, "P": chess.PAWN}


def config_name(white, black):
    return "K" + white + "vK" + black


def random_position(rng, white, black):
    """Random legal position with the given material, no castling, no en passant."""
    pieces = [(chess.KING, chess.WHITE), (chess.KING, chess.BLACK)]
    pieces += [(PIECE[c], chess.WHITE) for c in white]
    pieces += [(PIECE[c], chess.BLACK) for c in black]
    while True:
        squares = rng.sample(range(64), len(pieces))
        board = chess.Board(None)
        board.castling_rights = chess.BB_EMPTY
        ok = True
        for (ptype, color), sq in zip(pieces, squares):
            if ptype == chess.PAWN and chess.square_rank(sq) in (0, 7):
                ok = False
                break
            board.set_piece_at(sq, chess.Piece(ptype, color))
        if not ok:
            continue
        board.turn = rng.choice([chess.WHITE, chess.BLACK])
        if not board.is_valid() or board.is_game_over():
            continue
        return board


def tb_class(wdl):
    """Collapse Syzygy's 5 values to win / draw / loss (cursed/blessed count as draws)."""
    if wdl == 2:
        return "win"
    if wdl == -2:
        return "loss"
    return "draw"


def tb_wdl_after(tb, board, move):
    """Tablebase value (from the mover's point of view) after playing `move`."""
    b = board.copy()
    b.push(move)
    if b.is_checkmate():
        return 2
    if b.is_stalemate():
        return 0
    return -tb.probe_wdl(b)


def analyse(engine, board, limit, game_id):
    """Run a MultiPV search. Returns (list of per-move dicts, summary dict)."""
    start = time.time()
    infos = engine.analyse(board, limit, multipv=MULTIPV, game=game_id)
    elapsed = time.time() - start
    moves = []
    for info in infos[:MULTIPV]:
        pv = info.get("pv") or []
        score = info["score"].relative if "score" in info else None
        wdl = info["wdl"].relative if "wdl" in info else None
        moves.append({
            "move": pv[0] if pv else None,
            "cp": score.score(mate_score=100000) if score is not None else None,
            "w": wdl.wins if wdl is not None else None,
            "d": wdl.draws if wdl is not None else None,
            "l": wdl.losses if wdl is not None else None,
        })
    first = infos[0] if infos else {}
    summary = {
        "nodes": first.get("nodes"),
        "depth": first.get("depth"),
        "time_s": round(elapsed, 3),
    }
    return moves, summary


def columns():
    cols = ["id", "config", "fen", "side_to_move", "tb_wdl", "tb_class"]
    for eng in ("sf", "lc0"):
        for k in (1, 2, 3):
            for field in ("move", "cp", "w", "d", "l", "keeps_result"):
                cols.append(f"{eng}_{field}{k}")
        for field in ("nodes", "depth", "time_s"):
            cols.append(f"{eng}_{field}")
    return cols


def build_row(idx, config, board, tb, sf_res, lc0_res):
    tb_wdl = tb.probe_wdl(board)
    start_class = tb_class(tb_wdl)
    row = {
        "id": idx,
        "config": config,
        "fen": board.fen(),
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "tb_wdl": tb_wdl,
        "tb_class": start_class,
    }
    for eng, (moves, summary) in (("sf", sf_res), ("lc0", lc0_res)):
        for k in (1, 2, 3):
            m = moves[k - 1] if k <= len(moves) else None
            if m is None or m["move"] is None:
                for field in ("move", "cp", "w", "d", "l", "keeps_result"):
                    row[f"{eng}_{field}{k}"] = ""
                continue
            try:
                keeps = int(tb_class(tb_wdl_after(tb, board, m["move"])) == start_class)
            except Exception:
                keeps = ""
            row[f"{eng}_move{k}"] = m["move"].uci()
            row[f"{eng}_cp{k}"] = m["cp"]
            row[f"{eng}_w{k}"] = m["w"]
            row[f"{eng}_d{k}"] = m["d"]
            row[f"{eng}_l{k}"] = m["l"]
            row[f"{eng}_keeps_result{k}"] = keeps
        for field in ("nodes", "depth", "time_s"):
            row[f"{eng}_{field}"] = summary[field]
    return row


def open_engines():
    sf = chess.engine.SimpleEngine.popen_uci(SF_PATH)
    sf.configure(SF_OPTIONS)
    lc0 = chess.engine.SimpleEngine.popen_uci(
        [LC0_PATH, f"--weights={LC0_NET}"] + LC0_EXTRA_ARGS)
    lc0.configure(LC0_OPTIONS)
    return sf, lc0


def main():
    for label, path in (("Stockfish", SF_PATH), ("Lc0", LC0_PATH),
                        ("Lc0 network", LC0_NET), ("Tablebase folder", TB_PATH)):
        if not os.path.exists(path):
            sys.exit(f"Can't find {label} at {path}")

    rng = random.Random(SEED)
    out_dir = os.path.join(BASE, "results")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f"pilot_{stamp}.csv")
    info_path = os.path.join(out_dir, f"pilot_{stamp}_info.txt")

    sf, lc0 = open_engines()
    tb = chess.syzygy.open_tablebase(TB_PATH)
    try:
        with open(info_path, "w") as f:
            f.write(f"date: {datetime.datetime.now().isoformat()}\n")
            f.write(f"positions: {N_POSITIONS}\nseed: {SEED}\n")
            f.write(f"stockfish: {sf.id.get('name')}  limit={SF_LIMIT}  options={SF_OPTIONS}\n")
            f.write(f"lc0: {lc0.id.get('name')}  limit={LC0_LIMIT}  options={LC0_OPTIONS}"
                    f"  args={LC0_EXTRA_ARGS}\n")
            f.write(f"lc0 network: {os.path.basename(LC0_NET)}\n")
            f.write(f"multipv: {MULTIPV}\nconfigs: {CONFIGS}\n")
            f.write(f"python-chess: {chess.__version__}\n")
            f.write("engines run WITHOUT tablebases; tablebase used only for scoring\n")

        # warm-up so first-search startup cost doesn't distort anything
        warm = chess.Board()
        sf.analyse(warm, chess.engine.Limit(nodes=1000))
        lc0.analyse(warm, chess.engine.Limit(nodes=10))

        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns())
            writer.writeheader()
            for i in range(N_POSITIONS):
                white, black = CONFIGS[i % len(CONFIGS)]
                name = config_name(white, black)
                board = random_position(rng, white, black)
                try:
                    sf_res = analyse(sf, board, SF_LIMIT, ("sf", i))
                    lc0_res = analyse(lc0, board, LC0_LIMIT, ("lc0", i))
                    row = build_row(i, name, board, tb, sf_res, lc0_res)
                except Exception as e:
                    print(f"[{i + 1}/{N_POSITIONS}] {name} skipped: {e}")
                    continue
                writer.writerow(row)
                fh.flush()
                print(f"[{i + 1}/{N_POSITIONS}] {name:8s} tb={row['tb_class']:5s} "
                      f"sf={row['sf_move1']:6s} lc0={row['lc0_move1']:6s}")
    finally:
        sf.quit()
        lc0.quit()
        tb.close()
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
