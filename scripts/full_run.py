#!/usr/bin/env python3
"""
full_run.py - Stockfish vs Lc0 against Syzygy tablebases on 5-piece endgames.

Covers all 110 five-piece material setups (colors interchangeable), n random
positions per setup (110 * n positions total). For every position it records:
  * the objective result from the tablebase (win/draw/loss for the side to move)
  * every move that keeps the best tablebase result (the "optimal" moves)
  * each engine's top-3 moves, with centipawns, mate distance, and win/draw/loss
    probabilities (per mille) for each move, plus how the tablebase rates each move

Usage (run from the chess-project folder):
    python3 full_run.py --n 10                         # 1,100 positions
    python3 full_run.py --n 50 --seed 1                # 5,500 positions
    python3 full_run.py --n 50 --seed 1 --lc0-nodes 400   # same positions, other budget

Positions are determined by (seed, setup, sample number), so:
  * rerunning the same command RESUMES where it stopped (nothing is repeated)
  * the same seed gives the same positions at any search budget, so you can
    compare budgets position by position
  * use a different --seed to get a fresh set of positions

All scores are from the point of view of the SIDE TO MOVE.
Tablebase values: 2 = win, 1 = cursed win (draw by 50-move rule), 0 = draw,
-1 = blessed loss (draw by 50-move rule), -2 = loss.
"""
import argparse
import csv
import datetime
import itertools
import os
import random
import sys
import time

import chess
import chess.engine
import chess.syzygy

# ----------------------------------------------------------------------
# PATHS (these match your chess-project folder)
# ----------------------------------------------------------------------
BASE = os.path.expanduser("~/Documents/chess-project")
SF_PATH = os.path.join(BASE, "stockfish")
LC0_PATH = os.path.join(BASE, "lc0")
LC0_NET = os.path.join(BASE, "t3-512x15x16h-distill2-swa-03477500.pb.gz")
TB_PATH = os.path.join(BASE, "syzygy")

SF_OPTIONS = {"Threads": 1, "Hash": 128, "UCI_ShowWDL": True}
LC0_OPTIONS = {"UCI_ShowWDL": True}

PIECE = {"Q": chess.QUEEN, "R": chess.ROOK, "B": chess.BISHOP,
         "N": chess.KNIGHT, "P": chess.PAWN}


# ----------------------------------------------------------------------
# Material setups
# ----------------------------------------------------------------------
def all_configs():
    """All 110 five-piece setups up to color swap: (white_pieces, black_pieces).
    Kings are implied. 35 are 3 pieces vs bare king, 75 are 2 pieces vs 1."""
    pieces = "QRBNP"
    configs = []
    for combo in itertools.combinations_with_replacement(pieces, 3):
        configs.append(("".join(combo), ""))
    for combo in itertools.combinations_with_replacement(pieces, 2):
        for p in pieces:
            configs.append(("".join(combo), p))
    assert len(configs) == 110
    return configs


def config_name(white, black):
    return "K" + white + "vK" + black


# ----------------------------------------------------------------------
# Position generation
# ----------------------------------------------------------------------
def random_position(rng, white, black):
    """Random legal position: no castling, no en passant, not already over."""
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


def make_position(seed, white, black, k):
    """Deterministic position for (seed, setup, sample k). Colors are swapped
    half the time so the stronger side is not always White."""
    rng = random.Random(f"{seed}|{config_name(white, black)}|{k}")
    swap = rng.random() < 0.5
    w, b = (black, white) if swap else (white, black)
    return random_position(rng, w, b), swap


def position_flags(board):
    """Crude 'obviously easy' markers, recorded (not filtered) so you can
    filter later: in check, a free capture is available, mate in one exists."""
    opp = not board.turn
    free = mate1 = False
    for m in board.legal_moves:
        if board.is_capture(m) and not board.is_en_passant(m):
            cap = board.piece_at(m.to_square)
            if cap and cap.piece_type != chess.KING:
                board.push(m)
                defended = board.is_attacked_by(opp, m.to_square)
                board.pop()
                if not defended:
                    free = True
        board.push(m)
        if board.is_checkmate():
            mate1 = True
        board.pop()
    return int(board.is_check()), int(free), int(mate1)


# ----------------------------------------------------------------------
# Tablebase helpers
# ----------------------------------------------------------------------
def tb_class(v):
    """Collapse the 5 Syzygy values to win / draw / loss (cursed/blessed = draw)."""
    if v == 2:
        return "win"
    if v == -2:
        return "loss"
    return "draw"


def tb_value_after(tb, board, move):
    """Tablebase value of the position after `move`, from the MOVER's point of view."""
    b = board.copy()
    b.push(move)
    if b.is_checkmate():
        return 2
    if b.is_stalemate():
        return 0
    return -tb.probe_wdl(b)


# ----------------------------------------------------------------------
# Engines
# ----------------------------------------------------------------------
class Engines:
    def __init__(self, lc0_args):
        self.lc0_args = lc0_args
        self.sf = None
        self.lc0 = None
        self.open()

    def open(self):
        self.sf = chess.engine.SimpleEngine.popen_uci(SF_PATH)
        self.sf.configure(SF_OPTIONS)
        self.lc0 = chess.engine.SimpleEngine.popen_uci(
            [LC0_PATH, f"--weights={LC0_NET}"] + self.lc0_args)
        self.lc0.configure(LC0_OPTIONS)
        # warm-up so first-search startup cost doesn't distort anything
        self.sf.analyse(chess.Board(), chess.engine.Limit(nodes=1000))
        self.lc0.analyse(chess.Board(), chess.engine.Limit(nodes=10))

    def close(self):
        for e in (self.sf, self.lc0):
            try:
                if e is not None:
                    e.quit()
            except Exception:
                pass
        self.sf = self.lc0 = None

    def restart(self):
        self.close()
        self.open()


def analyse(engine, board, limit, game_id, multipv):
    """MultiPV search. Returns (list of per-move dicts, summary dict)."""
    start = time.time()
    infos = engine.analyse(board, limit, multipv=multipv, game=game_id)
    elapsed = time.time() - start
    moves = []
    for info in infos[:multipv]:
        pv = info.get("pv") or []
        score = info["score"].relative if "score" in info else None
        wdl = info["wdl"].relative if "wdl" in info else None
        moves.append({
            "move": pv[0] if pv else None,
            "cp": score.score(mate_score=100000) if score is not None else None,
            "mate": score.mate() if score is not None else None,
            "w": wdl.wins if wdl is not None else None,
            "d": wdl.draws if wdl is not None else None,
            "l": wdl.losses if wdl is not None else None,
        })
    first = infos[0] if infos else {}
    summary = {"nodes": first.get("nodes"), "depth": first.get("depth"),
               "time_s": round(elapsed, 3)}
    return moves, summary


# ----------------------------------------------------------------------
# CSV layout
# ----------------------------------------------------------------------
MOVE_FIELDS = ("move", "cp", "mate", "w", "d", "l",
               "tb_after", "keeps_result", "is_optimal")


def columns():
    cols = ["config", "sample", "fen", "side_to_move", "colors_swapped",
            "family", "has_pawns", "in_check", "free_capture", "mate_in_1",
            "n_legal", "tb_wdl", "tb_class", "tb_n_optimal", "tb_optimal_moves",
            "tb_check_ok"]
    for eng in ("sf", "lc0"):
        for k in (1, 2, 3):
            for f in MOVE_FIELDS:
                cols.append(f"{eng}_{f}{k}")
        for f in ("nodes", "depth", "time_s"):
            cols.append(f"{eng}_{f}")
    return cols


def build_row(name, k, white, black, board, swap, tb, sf_res, lc0_res):
    in_check, free, mate1 = position_flags(board)
    values = {m: tb_value_after(tb, board, m) for m in board.legal_moves}
    best = max(values.values())
    optimal = [m.uci() for m, v in values.items() if v == best]
    tb_wdl = tb.probe_wdl(board)
    start_class = tb_class(tb_wdl)
    row = {
        "config": name,
        "sample": k,
        "fen": board.fen(),
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "colors_swapped": int(swap),
        "family": f"{len(white)}v{len(black)}",
        "has_pawns": int("P" in white + black),
        "in_check": in_check,
        "free_capture": free,
        "mate_in_1": mate1,
        "n_legal": len(values),
        "tb_wdl": tb_wdl,
        "tb_class": start_class,
        "tb_n_optimal": len(optimal),
        "tb_optimal_moves": " ".join(optimal),
        "tb_check_ok": int(best == tb_wdl),
    }
    for eng, (moves, summary) in (("sf", sf_res), ("lc0", lc0_res)):
        for i in (1, 2, 3):
            m = moves[i - 1] if i <= len(moves) else None
            if m is None or m["move"] is None:
                for f in MOVE_FIELDS:
                    row[f"{eng}_{f}{i}"] = ""
                continue
            after = values.get(m["move"])
            row[f"{eng}_move{i}"] = m["move"].uci()
            row[f"{eng}_cp{i}"] = m["cp"]
            row[f"{eng}_mate{i}"] = m["mate"] if m["mate"] is not None else ""
            row[f"{eng}_w{i}"] = m["w"]
            row[f"{eng}_d{i}"] = m["d"]
            row[f"{eng}_l{i}"] = m["l"]
            row[f"{eng}_tb_after{i}"] = after if after is not None else ""
            row[f"{eng}_keeps_result{i}"] = (
                int(tb_class(after) == start_class) if after is not None else "")
            row[f"{eng}_is_optimal{i}"] = (
                int(after == best) if after is not None else "")
        for f in ("nodes", "depth", "time_s"):
            row[f"{eng}_{f}"] = summary[f]
    return row


def load_done(path):
    """Return the set of (config, sample) already in an existing CSV."""
    done = set()
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != columns():
            sys.exit(f"{path} has different columns than this script writes. "
                     "Move or rename it, or use a different --seed / budget.")
        for r in reader:
            done.add((r["config"], int(r["sample"])))
    return done


def fmt_time(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="samples per setup (total = 110*n)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sf-time", type=float, default=1.0, help="Stockfish seconds per position")
    ap.add_argument("--lc0-nodes", type=int, default=800, help="Lc0 nodes per position")
    ap.add_argument("--multipv", type=int, default=3)
    ap.add_argument("--lc0-backend", default="blas")
    args = ap.parse_args()

    for label, path in (("Stockfish", SF_PATH), ("Lc0", LC0_PATH),
                        ("Lc0 network", LC0_NET), ("Tablebase folder", TB_PATH)):
        if not os.path.exists(path):
            sys.exit(f"Can't find {label} at {path}")

    sf_limit = chess.engine.Limit(time=args.sf_time)
    lc0_limit = chess.engine.Limit(nodes=args.lc0_nodes)
    configs = all_configs()
    total = len(configs) * args.n

    out_dir = os.path.join(BASE, "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"full_s{args.seed}_sf{args.sf_time}s_lc0n{args.lc0_nodes}"
    csv_path = os.path.join(out_dir, tag + ".csv")
    info_path = os.path.join(out_dir, tag + "_info.txt")

    done = set()
    resuming = os.path.exists(csv_path)
    if resuming:
        done = load_done(csv_path)
        print(f"Resuming: {len(done)} positions already done in {os.path.basename(csv_path)}")

    engines = Engines([f"--backend={args.lc0_backend}"])
    tb = chess.syzygy.open_tablebase(TB_PATH)
    try:
        with open(info_path, "a") as f:
            f.write(f"\n--- {'resumed' if resuming else 'started'} "
                    f"{datetime.datetime.now().isoformat()} ---\n")
            f.write(f"n per setup: {args.n} (total {total})  seed: {args.seed}\n")
            f.write(f"stockfish: {engines.sf.id.get('name')}  limit={sf_limit}  options={SF_OPTIONS}\n")
            f.write(f"lc0: {engines.lc0.id.get('name')}  limit={lc0_limit}  options={LC0_OPTIONS}"
                    f"  backend={args.lc0_backend}\n")
            f.write(f"lc0 network: {os.path.basename(LC0_NET)}\n")
            f.write(f"multipv: {args.multipv}  python-chess: {chess.__version__}\n")
            f.write("engines run WITHOUT tablebases; tablebase used only for scoring\n")

        fh = open(csv_path, "a", newline="")
        writer = csv.DictWriter(fh, fieldnames=columns())
        if not resuming:
            writer.writeheader()

        started = time.time()
        finished = 0
        for k in range(args.n):          # round-robin so partial runs stay balanced
            for white, black in configs:
                name = config_name(white, black)
                if (name, k) in done:
                    continue
                board, swap = make_position(args.seed, white, black, k)
                row = None
                for attempt in (1, 2):
                    try:
                        sf_res = analyse(engines.sf, board, sf_limit,
                                         (name, k, "sf"), args.multipv)
                        lc0_res = analyse(engines.lc0, board, lc0_limit,
                                          (name, k, "lc0"), args.multipv)
                        row = build_row(name, k, white, black, board, swap,
                                        tb, sf_res, lc0_res)
                        break
                    except (chess.engine.EngineError,
                            chess.engine.EngineTerminatedError) as e:
                        print(f"  engine problem ({e}); restarting engines")
                        engines.restart()
                    except Exception as e:
                        print(f"  {name} #{k} skipped: {e}")
                        break
                if row is None:
                    continue
                writer.writerow(row)
                fh.flush()
                finished += 1
                per = (time.time() - started) / finished
                left = per * (total - len(done) - finished)
                print(f"[{len(done) + finished}/{total}] {name:8s} #{k:<3d} "
                      f"tb={row['tb_class']:5s} sf={row['sf_move1']:6s} "
                      f"lc0={row['lc0_move1']:6s}  ({per:.1f}s/pos, ~{fmt_time(left)} left)")
        fh.close()
    finally:
        engines.close()
        tb.close()
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
