from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates

app = FastAPI(title="Rotating Doubles Selector (BO3 to 21)")
templates = Jinja2Templates(directory="templates")

BYE = "__BYE__"

# Rules
SETS_PER_MATCH = 3
SETS_TO_WIN = 2
TARGET_POINTS = 21
WIN_BY = 2


# -----------------------------
# Models
# -----------------------------
@dataclass(frozen=True)
class Match:
    match_id: int
    round_no: int
    p1: str
    p2: str
    p3: str
    p4: str

    def teamA(self) -> Tuple[str, str]:
        return (self.p1, self.p2)

    def teamB(self) -> Tuple[str, str]:
        return (self.p3, self.p4)


@dataclass
class Result:
    # 3 sets; unplayed sets are (None, None)
    set_scores: List[Tuple[Optional[int], Optional[int]]]

    @property
    def setsA(self) -> int:
        return sum(1 for a, b in self.set_scores if a is not None and b is not None and a > b)

    @property
    def setsB(self) -> int:
        return sum(1 for a, b in self.set_scores if a is not None and b is not None and b > a)

    @property
    def ptsA(self) -> int:
        return sum(a for a, _ in self.set_scores if a is not None)

    @property
    def ptsB(self) -> int:
        return sum(b for _, b in self.set_scores if b is not None)

    def winner(self) -> Optional[str]:
        if self.setsA == self.setsB:
            return None
        return "A" if self.setsA > self.setsB else "B"


@dataclass
class PlayerStats:
    name: str
    match_wins: int = 0
    match_losses: int = 0
    set_wins: int = 0
    set_losses: int = 0
    pts_for: int = 0
    pts_against: int = 0

    @property
    def points_diff(self) -> int:
        return self.pts_for - self.pts_against


# -----------------------------
# In-memory state
# -----------------------------
PLAYERS: List[str] = ["A", "B", "C", "D", "E", "F"]
MATCHES: List[Match] = []
RESULTS: Dict[int, Result] = {}  # match_id -> Result


def all_partnerships(players: List[str]) -> List[Tuple[str, str]]:
    pairs = []
    for i in range(len(players)):
        for j in range(i + 1, len(players)):
            pairs.append((players[i], players[j]))
    return pairs


from typing import List, Tuple

BYE = "__BYE__"

def round_robin_partner_pairs(players: List[str]) -> List[List[Tuple[str, str]]]:
    """
    Circle-method round robin generator -> partner pairs per round.
    Property: every unordered pair partners exactly once across rounds.
    For odd N, adds a BYE and removes BYE pairs (one player rests each round, equally over tournament).
    """
    ps = [p.strip() for p in players if p.strip()]
    if len(ps) < 2:
        return []

    if len(ps) % 2 == 1:
        ps.append(BYE)

    n = len(ps)
    fixed = ps[0]
    rot = ps[1:]  # n-1 players

    rounds: List[List[Tuple[str, str]]] = []
    for _ in range(n - 1):
        cur = [fixed] + rot
        pairs: List[Tuple[str, str]] = []
        for i in range(n // 2):
            a = cur[i]
            b = cur[n - 1 - i]
            if a != BYE and b != BYE:
                pairs.append((a, b))
        rounds.append(pairs)
        rot = [rot[-1]] + rot[:-1]

    return rounds


def build_matches_super_fair(players: List[str]) -> List[Match]:
    """
    SUPER FAIR format (your 6-player example generalized):
    - Generate partner pairs each round (everyone partners everyone exactly once across rounds)
    - Within each round, run full round-robin among the PAIRS:
        If m pairs in round => C(m,2) matches in that round.
    This guarantees equal match count per player (and equal BYE distribution for odd N).
    """
    partner_rounds = round_robin_partner_pairs(players)
    matches: List[Match] = []
    mid = 1

    for rno, pairs in enumerate(partner_rounds, start=1):
        # pairs are teams for this round
        m = len(pairs)
        if m < 2:
            continue

        # full round-robin among teams: all combinations of 2 teams
        for i in range(m):
            for j in range(i + 1, m):
                (a1, a2) = pairs[i]
                (b1, b2) = pairs[j]
                matches.append(Match(match_id=mid, round_no=rno, p1=a1, p2=a2, p3=b1, p4=b2))
                mid += 1

    return matches

# -----------------------------
# BO3 to 21 validation
# -----------------------------
def _is_valid_played_set(a: int, b: int) -> bool:
    if a == b:
        return False
    if max(a, b) < TARGET_POINTS:
        return False
    if abs(a - b) < WIN_BY:
        return False
    return True


def parse_and_validate_bo3(
    s1a: str, s1b: str, s2a: str, s2b: str, s3a: str, s3b: str
) -> Optional[Result]:
    raw = [(s1a, s1b), (s2a, s2b), (s3a, s3b)]

    set_scores: List[Tuple[Optional[int], Optional[int]]] = []
    played_count = 0

    for a_str, b_str in raw:
        a_str = (a_str or "").strip()
        b_str = (b_str or "").strip()

        if a_str == "" and b_str == "":
            set_scores.append((None, None))
            continue
        if a_str == "" or b_str == "":
            return None

        try:
            a = int(a_str)
            b = int(b_str)
        except ValueError:
            return None
        if a < 0 or b < 0:
            return None
        if not _is_valid_played_set(a, b):
            return None

        set_scores.append((a, b))
        played_count += 1

    # Need at least 2 sets played in BO3
    if played_count < 2:
        return None

    # Enforce match ends when someone reaches 2 set wins
    setsA = 0
    setsB = 0
    finished_at: Optional[int] = None

    for i, (a, b) in enumerate(set_scores):
        if a is None or b is None:
            continue
        if a > b:
            setsA += 1
        else:
            setsB += 1
        if setsA == SETS_TO_WIN or setsB == SETS_TO_WIN:
            finished_at = i
            break

    if finished_at is None:
        # e.g. only 2 sets entered but split 1-1 without 3rd
        return None

    # Ensure no extra sets after finished
    for j in range(finished_at + 1, SETS_PER_MATCH):
        a, b = set_scores[j]
        if a is not None or b is not None:
            return None

    r = Result(set_scores=set_scores)
    if r.setsA == r.setsB:
        return None
    if r.setsA != SETS_TO_WIN and r.setsB != SETS_TO_WIN:
        return None

    return r


# -----------------------------
# Ranking logic
# -----------------------------
def compute_base_stats(players: List[str], matches: List[Match], results: Dict[int, Result]) -> Dict[str, PlayerStats]:
    stats = {p: PlayerStats(name=p) for p in players}

    for m in matches:
        r = results.get(m.match_id)
        if r is None:
            continue

        A = m.teamA()
        B = m.teamB()

        # sets/points to individuals
        for p in A:
            stats[p].set_wins += r.setsA
            stats[p].set_losses += r.setsB
            stats[p].pts_for += r.ptsA
            stats[p].pts_against += r.ptsB

        for p in B:
            stats[p].set_wins += r.setsB
            stats[p].set_losses += r.setsA
            stats[p].pts_for += r.ptsB
            stats[p].pts_against += r.ptsA

        # match win/loss
        w = r.winner()
        if w == "A":
            for p in A:
                stats[p].match_wins += 1
            for p in B:
                stats[p].match_losses += 1
        elif w == "B":
            for p in B:
                stats[p].match_wins += 1
            for p in A:
                stats[p].match_losses += 1

    return stats


def head_to_head_key(tied_players: List[str], matches: List[Match], results: Dict[int, Result]) -> Dict[str, Tuple[int, int, int]]:
    """
    Head-to-head step as a mini-league among tied players:
    Only count matches where all 4 players are in the tied group.
    Returns per player: (h2h_match_wins, h2h_set_wins, h2h_points_diff)
    """
    tied = set(tied_players)
    agg = {p: {"mw": 0, "sw": 0, "pd": 0} for p in tied_players}

    for m in matches:
        r = results.get(m.match_id)
        if r is None:
            continue

        A = set(m.teamA())
        B = set(m.teamB())
        if not (A | B).issubset(tied):
            continue

        w = r.winner()
        if w == "A":
            for p in A:
                agg[p]["mw"] += 1
        elif w == "B":
            for p in B:
                agg[p]["mw"] += 1

        for p in A:
            agg[p]["sw"] += r.setsA
            agg[p]["pd"] += (r.ptsA - r.ptsB)
        for p in B:
            agg[p]["sw"] += r.setsB
            agg[p]["pd"] += (r.ptsB - r.ptsA)

    return {p: (agg[p]["mw"], agg[p]["sw"], agg[p]["pd"]) for p in tied_players}


def rank_players(players: List[str], matches: List[Match], results: Dict[int, Result]) -> List[PlayerStats]:
    base = compute_base_stats(players, matches, results)

    prelim = sorted(
        base.values(),
        key=lambda st: (st.match_wins, st.set_wins, st.points_diff, st.pts_for),
        reverse=True,
    )

    final: List[PlayerStats] = []
    i = 0
    while i < len(prelim):
        j = i
        while j < len(prelim) and (prelim[j].match_wins, prelim[j].set_wins) == (prelim[i].match_wins, prelim[i].set_wins):
            j += 1

        group = prelim[i:j]
        if len(group) == 1:
            final.extend(group)
            i = j
            continue

        names = [g.name for g in group]
        h2h = head_to_head_key(names, matches, results)

        group_sorted = sorted(
            group,
            key=lambda st: (
                h2h[st.name][0],  # h2h MW
                h2h[st.name][1],  # h2h SW
                h2h[st.name][2],  # h2h PD
                st.points_diff,
                st.pts_for,
            ),
            reverse=True,
        )

        final.extend(group_sorted)
        i = j

    return final


# -----------------------------
# Exports
# -----------------------------
def _csv_response(filename: str, header: List[str], rows: List[List[str]]) -> StreamingResponse:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )

@app.get("/export/matches.png")
def export_matches_png():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import io

    # Build rows
    headers = ["ID", "Rnd", "Team A", "Team B", "Set1", "Set2", "Set3", "Result"]

    rows = []
    for m in MATCHES:
        r = RESULTS.get(m.match_id)

        if r is None:
            s = [(None, None), (None, None), (None, None)]
            result_text = "-"
        else:
            s = r.set_scores
            result_text = f"{r.setsA}-{r.setsB}  ({r.ptsA}-{r.ptsB})"

        def fmt_set(t):
            a, b = t
            return "" if a is None or b is None else f"{a}-{b}"

        rows.append([
            str(m.match_id),
            str(m.round_no),
            f"{m.p1} + {m.p2}",
            f"{m.p3} + {m.p4}",
            fmt_set(s[0]),
            fmt_set(s[1]),
            fmt_set(s[2]),
            result_text,
        ])

    if not rows:
        rows = [["-", "-", "-", "-", "-", "-", "-", "-"]]

    # Dynamic sizing
    n = len(rows)
    fig_h = 2 + 0.38 * max(8, n)
    fig_w = 15

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    fig.patch.set_facecolor("#0b1020")
    ax.set_facecolor("#0b1020")

    ax.text(
        0.05, 0.96,
        "Rotating Doubles Selector — Match History",
        fontsize=18,
        fontweight="bold",
        color="#EAF0FF",
        va="top"
    )

    ax.text(
        0.05, 0.92,
        f"Format: BO3 to {TARGET_POINTS}, win by {WIN_BY} • Total matches: {len(MATCHES)}",
        fontsize=11,
        color="#B8C4FF",
        va="top"
    )

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        bbox=[0.03, 0.04, 0.94, 0.84],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)

    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.6)
        cell.set_edgecolor((1, 1, 1, 0.10))

        if r == 0:
            cell.set_facecolor((1, 1, 1, 0.10))
            cell.get_text().set_color("#EAF0FF")
            cell.get_text().set_fontweight("bold")
        else:
            if r % 2 == 0:
                cell.set_facecolor((1, 1, 1, 0.04))
            else:
                cell.set_facecolor((1, 1, 1, 0.02))
            cell.get_text().set_color("#EAF0FF")

    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=200,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.3
    )
    plt.close(fig)
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="image/png",
        headers={"Content-Disposition": 'attachment; filename="match_history.png"'},
    )

@app.get("/export/leaderboard.png")
def export_leaderboard_png():
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt

    ranking = rank_players(PLAYERS, MATCHES, RESULTS)
    top2 = [ranking[0].name, ranking[1].name] if len(ranking) >= 2 else []

    # Build table rows
    headers = ["Rank", "Player", "MW", "SW", "PD", "PF", "PA"]
    rows = []
    for idx, st in enumerate(ranking, start=1):
        rows.append([
            str(idx),
            st.name,
            str(st.match_wins),
            str(st.set_wins),
            str(st.points_diff),
            str(st.pts_for),
            str(st.pts_against),
        ])

    # --- Render a clean PNG ---
    # Size scales with players (so it stays readable)
    n = max(6, len(rows))
    fig_h = 1.8 + 0.45 * n
    fig_w = 11.5

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    title = "Rotating Doubles Selector — Leaderboard"
    subtitle = f"Format: BO3 sets to {TARGET_POINTS} (win by {WIN_BY}) • Tiebreak: MW → SW → H2H → PD → PF"
    status = f"Recorded: {len(RESULTS)} / {len(MATCHES)} matches"
    bestpair = f"Best pair now: {top2[0]} + {top2[1]}" if len(top2) == 2 else "Best pair now: —"

    # Background
    fig.patch.set_facecolor("#0b1020")
    ax.set_facecolor("#0b1020")

    # Title block
    ax.text(0.05, 0.96, title, fontsize=18, fontweight="bold", color="#EAF0FF", va="top")
    ax.text(0.05, 0.915, subtitle, fontsize=10.5, color="#B8C4FF", va="top")
    ax.text(0.05, 0.885, status + " • " + bestpair, fontsize=11, color="#CFE8FF", va="top")

    # Table
    table = ax.table(
        cellText=rows,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        bbox=[0.05, 0.06, 0.90, 0.78],
    )

    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.8)
        cell.set_edgecolor((1, 1, 1, 0.10))

        if r == 0:  # header
            cell.set_facecolor((1, 1, 1, 0.08))
            cell.get_text().set_color("#EAF0FF")
            cell.get_text().set_fontweight("bold")
        else:
            # zebra rows
            if r % 2 == 0:
                cell.set_facecolor((1, 1, 1, 0.04))
            else:
                cell.set_facecolor((1, 1, 1, 0.02))
            cell.get_text().set_color("#EAF0FF")

            # highlight top2 player name cell
            if c == 1 and r in (1, 2):
                cell.get_text().set_fontweight("bold")
                cell.set_facecolor((34/255, 197/255, 94/255, 0.18))

    # Export to PNG bytes
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="image/png",
        headers={"Content-Disposition": 'attachment; filename="leaderboard.png"'},
    )

@app.get("/export/leaderboard.csv")
def export_leaderboard_csv():
    ranking = rank_players(PLAYERS, MATCHES, RESULTS)
    rows = []
    for idx, st in enumerate(ranking, start=1):
        rows.append([
            str(idx),
            st.name,
            str(st.match_wins),
            str(st.set_wins),
            str(st.points_diff),
            str(st.pts_for),
            str(st.pts_against),
        ])
    return _csv_response(
        "leaderboard.csv",
        ["rank", "player", "match_wins", "set_wins", "points_diff", "points_for", "points_against"],
        rows,
    )


@app.get("/export/matches.csv")
def export_matches_csv():
    rows = []
    for m in MATCHES:
        r = RESULTS.get(m.match_id)
        if r is None:
            s = [(None, None), (None, None), (None, None)]
            setsA = setsB = ptsA = ptsB = ""
        else:
            s = r.set_scores
            setsA = str(r.setsA)
            setsB = str(r.setsB)
            ptsA = str(r.ptsA)
            ptsB = str(r.ptsB)

        def fmt_set(t: Tuple[Optional[int], Optional[int]]) -> str:
            a, b = t
            return "" if a is None or b is None else f"{a}-{b}"

        rows.append([
            str(m.match_id),
            str(m.round_no),
            f"{m.p1} + {m.p2}",
            f"{m.p3} + {m.p4}",
            fmt_set(s[0]),
            fmt_set(s[1]),
            fmt_set(s[2]),
            setsA,
            setsB,
            ptsA,
            ptsB,
        ])

    return _csv_response(
        "matches.csv",
        ["match_id", "round", "teamA", "teamB", "set1", "set2", "set3", "setsA", "setsB", "ptsA", "ptsB"],
        rows,
    )


@app.get("/export/all.json")
def export_all_json():
    ranking = rank_players(PLAYERS, MATCHES, RESULTS)
    payload = {
        "rules": {
            "format": "BO3",
            "target_points": TARGET_POINTS,
            "win_by": WIN_BY,
        },
        "players": PLAYERS,
        "matches": [
            {
                "match_id": m.match_id,
                "round": m.round_no,
                "teamA": [m.p1, m.p2],
                "teamB": [m.p3, m.p4],
            }
            for m in MATCHES
        ],
        "results": {
            str(mid): {
                "set_scores": RESULTS[mid].set_scores,
                "setsA": RESULTS[mid].setsA,
                "setsB": RESULTS[mid].setsB,
                "ptsA": RESULTS[mid].ptsA,
                "ptsB": RESULTS[mid].ptsB,
                "winner": RESULTS[mid].winner(),
            }
            for mid in RESULTS
        },
        "leaderboard": [
            {
                "rank": idx,
                "player": st.name,
                "match_wins": st.match_wins,
                "match_losses": st.match_losses,
                "set_wins": st.set_wins,
                "set_losses": st.set_losses,
                "points_for": st.pts_for,
                "points_against": st.pts_against,
                "points_diff": st.points_diff,
            }
            for idx, st in enumerate(ranking, start=1)
        ],
    }
    return JSONResponse(payload)


# -----------------------------
# Web routes
# -----------------------------
@app.on_event("startup")
def startup():
    global MATCHES
    MATCHES = build_matches_super_fair(PLAYERS)


@app.get("/", response_class=HTMLResponse)
def index(request: Request, err: str = ""):
    ranking = rank_players(PLAYERS, MATCHES, RESULTS)
    top2 = [ranking[0].name, ranking[1].name] if len(ranking) >= 2 else []
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "players": PLAYERS,
            "matches": MATCHES,
            "results": RESULTS,
            "ranking": ranking,
            "top2": top2,
            "completed": len(RESULTS),
            "total_matches": len(MATCHES),
            "err": err,
            "target_points": TARGET_POINTS,
            "win_by": WIN_BY,
        },
    )


@app.post("/set_players")
def set_players(players_csv: str = Form(...)):
    global PLAYERS, MATCHES, RESULTS
    new_players = [p.strip() for p in players_csv.split(",") if p.strip()]
    if len(new_players) < 4:
        return RedirectResponse("/?err=Need+at+least+4+players", status_code=303)
    if len(set(new_players)) != len(new_players):
        return RedirectResponse("/?err=Player+names+must+be+unique", status_code=303)

    PLAYERS = new_players
    MATCHES = build_matches_super_fair(PLAYERS)
    RESULTS = {}
    return RedirectResponse("/", status_code=303)


@app.post("/submit_result")
def submit_result(
    match_id: int = Form(...),
    s1a: str = Form(""),
    s1b: str = Form(""),
    s2a: str = Form(""),
    s2b: str = Form(""),
    s3a: str = Form(""),
    s3b: str = Form(""),
):
    r = parse_and_validate_bo3(s1a, s1b, s2a, s2b, s3a, s3b)
    if r is None:
        return RedirectResponse(
            f"/?err=Invalid+score.+BO3,+each+set+to+{TARGET_POINTS}+win+by+{WIN_BY}.+Enter+2+sets+minimum,+3rd+only+if+needed.",
            status_code=303,
        )

    RESULTS[match_id] = r
    return RedirectResponse("/", status_code=303)


@app.post("/clear_results")
def clear_results():
    RESULTS.clear()
    return RedirectResponse("/", status_code=303)