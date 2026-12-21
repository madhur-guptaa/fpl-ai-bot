import logging
import re
import sqlite3
import time
from typing import List, Dict, Any, Optional, Tuple

import pandas as pd
import requests

from fpl_bot import config, optimizer

# ------------------------------------------------------------------------------
# Logging Setup
# ------------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# API Helpers
# ------------------------------------------------------------------------------

# Short-lived response cache: avoids re-hitting the API on every chat message, but still
# picks up a new gameweek in a long-running session. Failed requests are never cached.
_CACHE_TTL_SECONDS = 300
_response_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def fetch_json(endpoint_url: str) -> Dict[str, Any]:
    """
    Fetch JSON data from an API endpoint with a short TTL cache and retry logic.
    Returns {} if every attempt fails.
    """
    cached = _response_cache.get(endpoint_url)
    if cached and time.monotonic() - cached[0] < _CACHE_TTL_SECONDS:
        return cached[1]

    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    for attempt in range(3):
        try:
            r = requests.get(endpoint_url, headers=headers, timeout=10)
            r.raise_for_status()
            data = r.json()
            _response_cache[endpoint_url] = (time.monotonic(), data)
            return data
        except requests.RequestException as e:
            logger.warning(f"⚠️ API attempt {attempt + 1} failed for {endpoint_url}: {e}")
            time.sleep(1)

    logger.error(f"❌ Failed to fetch {endpoint_url} after 3 attempts.")
    return {}


# ------------------------------------------------------------------------------
# Data Fetching
# ------------------------------------------------------------------------------

def _get_gameweek_flags() -> Tuple[Optional[int], Optional[int]]:
    """Return (current_gw, next_gw) as flagged by the FPL API's events list."""
    events = fetch_json(f"{config.FPL_API_URL}bootstrap-static/").get('events', [])
    current_gw = next((gw['id'] for gw in events if gw.get('is_current')), None)
    next_gw = next((gw['id'] for gw in events if gw.get('is_next')), None)
    return current_gw, next_gw


def get_current_gw() -> Optional[int]:
    """
    Return the latest gameweek whose deadline has passed. This is the gameweek a
    manager's published picks belong to. None before the season starts.
    """
    current_gw, _ = _get_gameweek_flags()
    return current_gw


def get_next_gw() -> Optional[int]:
    """
    Return the gameweek the user is planning for: the next deadline. Fixtures, transfer
    targets and the knowledge base all use this. Falls back to the current gameweek
    once the season's last deadline has passed.
    """
    current_gw, next_gw = _get_gameweek_flags()
    gw = next_gw or current_gw
    if gw is None:
        logger.warning("⚠️ No current or next gameweek found.")
    else:
        logger.info(f"📅 Planning gameweek: {gw}")
    return gw


def get_next_fixtures(conn: sqlite3.Connection, gameweek: int) -> Dict[int, str]:
    """
    Creates a lookup map for the given gameweek's fixtures.
    Returns: {team_id: "vs Arsenal (H) [Diff: 4]"}
    """
    # Get all team names first
    teams_df = pd.read_sql_query("SELECT team_id, name FROM teams", conn)
    team_map = teams_df.set_index("team_id")["name"].to_dict()

    # Get fixtures for this gameweek
    query = """
            SELECT home_team_id, away_team_id, home_difficulty, away_difficulty
            FROM fixtures
            WHERE gameweek = ? \
            """
    fixtures_df = pd.read_sql_query(query, conn, params=(gameweek,))

    fixture_map = {}
    for _, row in fixtures_df.iterrows():
        h_id, a_id = row['home_team_id'], row['away_team_id']
        h_name, a_name = team_map.get(h_id, "Unknown"), team_map.get(a_id, "Unknown")

        # Map for Home Team
        fixture_map[h_id] = f"vs {a_name} (H) [Diff: {row['home_difficulty']}]"
        # Map for Away Team
        fixture_map[a_id] = f"vs {h_name} (A) [Diff: {row['away_difficulty']}]"

    return fixture_map


def _purchase_prices(team_id: int, player_ids: List[int], history_data: Dict[str, Any],
                     conn: sqlite3.Connection) -> Dict[int, int]:
    """
    Best-effort purchase price (tenths) per squad player from public endpoints:
    1. the latest transfer that brought the player in (ignoring Free Hit weeks, which revert);
    2. otherwise the player's price in the manager's first gameweek (original squad).
    Players with neither are left out (caller falls back to current price and flags it).
    If the transfer list can't be fetched, nothing is returned: the first-gameweek price
    would be wrong for anyone bought later, so every price is treated as an estimate.
    """
    free_hit_events = {c.get("event") for c in history_data.get("chips", []) if c.get("name") == "freehit"}
    transfers = fetch_json(f"{config.FPL_API_URL}entry/{team_id}/transfers/")
    if not isinstance(transfers, list):  # fetch failed ({}); an empty list means no transfers yet
        logger.warning("⚠️ Transfer history unavailable: selling prices are estimates.")
        return {}

    prices: Dict[int, int] = {}
    for t in sorted(transfers, key=lambda t: (t.get("event") or 0, t.get("time") or "")):
        if t.get("element_in") in player_ids and t.get("event") not in free_hit_events:
            prices[t["element_in"]] = int(t["element_in_cost"])  # later transfers overwrite earlier

    started_event = fetch_json(f"{config.FPL_API_URL}entry/{team_id}/").get("started_event")
    remaining = [pid for pid in player_ids if pid not in prices]
    if started_event and remaining:
        placeholders = ",".join("?" * len(remaining))
        try:
            start_prices = pd.read_sql_query(
                f"""SELECT player_id, value FROM player_gameweek_stats
                    WHERE round = ? AND player_id IN ({placeholders})""",
                conn, params=[started_event, *remaining],
            ).groupby("player_id")["value"].first()
        except pd.errors.DatabaseError as e:  # e.g. stats table written preseason, before any rounds
            logger.warning(f"⚠️ No gameweek prices available ({e}); using current prices.")
            return prices
        prices.update({int(pid): int(v) for pid, v in start_prices.items()})
    return prices


STATUS_LABELS = {"a": "Available", "d": "Doubtful", "i": "Injured", "s": "Suspended",
                 "u": "Unavailable", "n": "Not eligible"}


def describe_status(status: Optional[str], news: Optional[str]) -> str:
    """'Injured: Hamstring injury - Expected back 04 Jan' from FPL's status code and news text."""
    label = STATUS_LABELS.get(status or "a", "Unknown")
    news = (news or "").strip()
    return f"{label}: {news}" if news else label


def format_squad_list(player_data: List[Dict[str, Any]]) -> str:
    """
    One line per squad player for the prompt: position, selling price, availability (status
    and FPL's news), next match, form, xG and xA. Status and news are read from the database
    so a frozen eval snapshot uses its own frozen values.
    """
    ids = [int(p["player_id"]) for p in player_data]
    status = {}
    if ids:
        with sqlite3.connect(config.DB_NAME) as conn:
            rows = conn.execute(f"SELECT player_id, status, news FROM players WHERE player_id IN "
                                f"({','.join('?' * len(ids))})", ids).fetchall()
        status = {pid: describe_status(st, news) for pid, st, news in rows}
    return "\n".join(
        f"{p['name']} ({p.get('position', '?')}) | "
        f"Sells: {optimizer.fmt_money(p['selling_price'])} | "
        f"Status: {status.get(int(p['player_id']), 'Unknown')} | "
        f"Next: {p.get('next_match', 'N/A')} | "
        f"Form: {p.get('form', 0)} | "
        f"xG: {p.get('xG', 0)} | "
        f"xA: {p.get('xA', 0)}"
        for p in player_data
    )


def get_user_team(team_id: int, picks_gw: int, fixture_gw: int) -> Dict[str, Any]:
    """
    Fetch user's FPL team info AND explicitly attach their next fixture.

    picks_gw: gameweek whose published picks to read (deadline already passed).
    fixture_gw: upcoming gameweek whose opponents to attach.

    Returns player_data (one record per squad player, with selling_price in tenths),
    bank (tenths), rank_string, prices_estimated (True if any selling price is a guess)
    and free_transfers (estimated from the transfer history).
    Transfers made since the last deadline are not visible through the public API.
    """
    team_info = {'player_data': [], 'rank_string': "Rank info unavailable.", 'bank': 0,
                 'prices_estimated': False, 'free_transfers': 1}

    if not team_id:
        return team_info

    # 1. Fetch Rank & History
    history_data = fetch_json(f"{config.FPL_API_URL}entry/{team_id}/history/")
    if "current" in history_data and history_data["current"]:
        last_gw = history_data["current"][-1]
        team_info['rank_string'] = (
            f"Overall Rank: {last_gw.get('overall_rank', 'Unranked'):,}. "
            f"Total Points: {last_gw.get('total_points', 0)}. "
            f"Team Value: £{last_gw.get('value', 0) / 10:.1f}m. "
            f"Bank: £{last_gw.get('bank', 0) / 10:.1f}m."
        )
        team_info['free_transfers'] = optimizer.estimate_free_transfers(history_data)

    if not picks_gw:
        return team_info

    # 2. Fetch Current Team Picks. A Free Hit squad reverts afterwards, so plan from the
    #    squad (and bank) of the gameweek before it.
    picks_data = fetch_json(f"{config.FPL_API_URL}entry/{team_id}/event/{picks_gw}/picks/")
    if picks_data.get("active_chip") == "freehit" and picks_gw > 1:
        logger.info("🃏 Free Hit active last gameweek: using the pre-Free-Hit squad.")
        picks_data = fetch_json(f"{config.FPL_API_URL}entry/{team_id}/event/{picks_gw - 1}/picks/")

    team_info['bank'] = int(picks_data.get("entry_history", {}).get("bank", 0))
    player_ids = [p['element'] for p in picks_data.get('picks', [])]
    if not player_ids:
        return team_info

    try:
        with sqlite3.connect(config.DB_NAME) as conn:
            # 1. Get the fixture map for the upcoming week
            fixture_map = get_next_fixtures(conn, fixture_gw)

            # 2. Get the players
            placeholders = ",".join("?" * len(player_ids))
            query = f"""
                SELECT player_id, name, position, team_id, price, form, xG, xA
                FROM players
                WHERE player_id IN ({placeholders})
            """
            players_df = pd.read_sql_query(query, conn, params=player_ids)

            # 3. Merging: Apply the fixture string directly to the dataframe
            # This prevents hallucinations by hardcoding the opponent
            players_df['next_match'] = players_df['team_id'].map(fixture_map).fillna("No Match")

            # 4. Selling prices (what the user actually gets back when selling)
            purchase = _purchase_prices(team_id, player_ids, history_data, conn)
            current = players_df['price'].map(optimizer.to_tenths)
            players_df['selling_price'] = [
                optimizer.selling_price_tenths(purchase[pid], cur) if pid in purchase else cur
                for pid, cur in zip(players_df['player_id'], current)
            ]
            team_info['prices_estimated'] = any(pid not in purchase for pid in players_df['player_id'])

            team_info['player_data'] = players_df.to_dict('records')
            logger.info(f"✅ Fetched details for {len(players_df)} players with fixtures.")
    except Exception as e:
        logger.error(f"❌ Database error fetching team picks: {e}")

    return team_info


# ------------------------------------------------------------------------------
# RAG Retrieval
# ------------------------------------------------------------------------------

def query_faiss(
        query_text: str,
        n_results: int,
        faiss_index,
        documents,
        embedding_model,
        metadatas: List[Dict],
        doc_type: str = "all"
) -> List[str]:
    """
    Query FAISS index for the most relevant documents, with metadata filtering.
    """
    try:
        query_vec = embedding_model.encode([query_text], normalize_embeddings=True)

        # Retrieve more results initially to allow for filtering
        k = n_results * 4
        distances, idxs = faiss_index.search(query_vec.astype('float32'), k)

        results = []
        seen_indices = set()

        for i in idxs[0]:
            # Ensure index is valid and not a duplicate
            if 0 <= i < len(documents) and i not in seen_indices:
                # Check metadata for doc_type if a filter is applied
                if doc_type == "all" or (i < len(metadatas) and metadatas[i].get("doc_type") == doc_type):
                    results.append(documents[i])
                    seen_indices.add(i)

            # Stop when we have enough results
            if len(results) >= n_results:
                break

        logger.info(f"🔍 FAISS retrieved {len(results)} docs (type: {doc_type}) for: '{query_text[:30]}...'")
        return results
    except Exception as e:
        logger.error(f"❌ FAISS query error: {e}")
        return []


# ------------------------------------------------------------------------------
# Analysis Logic
# ------------------------------------------------------------------------------

def get_chip_strategy_advice(user_team_players: List[Dict], current_gw: int) -> str:
    """
    Returns advice string based on gameweek phase.
    """
    if current_gw < 30:
        return "Strategy: Hold your chips (Bench Boost/Triple Captain) for Double Gameweeks later in the season."
    else:
        return "Strategy: We are in the end-game. Look for Double Gameweeks to deploy Bench Boost or Triple Captain immediately."


# ------------------------------------------------------------------------------
# Utility Helpers
# ------------------------------------------------------------------------------

def compress_prompt(prompt: str) -> str:
    """
    Trim redundant whitespace from message text to save tokens, while keeping the
    structure the model relies on: paragraph breaks and list indentation survive.
    Apply this to message contents, never to a chat-templated prompt (the template's
    trailing '<think>\\n' and special-token spacing must stay intact).
    """
    prompt = re.sub(r'\n[ \t]*\n(?:[ \t]*\n)+', '\n\n', prompt)  # 2+ blank lines -> 1
    prompt = re.sub(r'(?<=\S)[ \t]{2,}', ' ', prompt)  # inner runs of spaces, not indentation
    prompt = re.sub(r'[ \t]+\n', '\n', prompt)  # trailing spaces
    return prompt.strip()


# ------------------------------------------------------------------------------
# Reasoning-Model Output Filtering
# ------------------------------------------------------------------------------

# (opening, closing) markers of a reasoning block, per model family.
# DeepSeek-R1 / Qwen3.x: <think>...</think>. Gemma 4: <|channel>thought...<channel|>
# (Gemma opens a thought channel even with thinking switched off in its template).
REASONING_TAGS = (
    ("<think>", "</think>"),
    ("<|channel>thought", "<channel|>"),
)
REASONING_MARKERS = tuple(tag for pair in REASONING_TAGS for tag in pair) + ("<|channel>",)


class ReasoningStreamFilter:
    """
    Separates a reasoning model's hidden chain of thought from its visible answer
    while tokens stream in.

    Some chat templates open the reasoning block in the prompt itself (DeepSeek-R1 and
    Qwen3.x end it with '<think>\n'), so the output only ever contains the closing tag.
    Others let the model open it (Gemma 4's '<|channel>thought'), and some models don't
    reason at all. Pass the rendered prompt; feed each text chunk to `feed()`, which
    returns the answer text visible so far, or None while the model is reasoning.
    """

    def __init__(self, prompt: str = ""):
        # "thinking" | "answer" | "plain" (no reasoning block) | "undecided"
        self.mode = "undecided"
        self.close_tag: Optional[str] = None
        self.text = ""
        self._answer_start = 0

        prompt_tail = prompt.rstrip()
        for open_tag, close_tag in REASONING_TAGS:
            if prompt_tail.endswith(open_tag):
                self.mode, self.close_tag = "thinking", close_tag
                break

    @property
    def reasoning(self) -> str:
        """The chain of thought captured so far (empty for non-reasoning output)."""
        if self.mode == "plain" or self.close_tag is None:
            return ""
        end = self.text.find(self.close_tag)
        thought = self.text if end == -1 else self.text[:end]
        for open_tag, _ in REASONING_TAGS:
            thought = thought.replace(open_tag, "", 1)
        return thought.strip()

    @property
    def still_thinking(self) -> bool:
        return self.mode in ("thinking", "undecided")

    def feed(self, chunk: str) -> Optional[str]:
        self.text += chunk

        if self.mode == "undecided":
            head = self.text.lstrip()
            opened = next((pair for pair in REASONING_TAGS if head.startswith(pair[0])), None)
            if opened:
                self.mode, self.close_tag = "thinking", opened[1]
            elif any(open_tag.startswith(head) for open_tag, _ in REASONING_TAGS):
                return None  # could still be a partial opening tag; wait for more
            else:
                self.mode = "plain"

        if self.mode == "plain":
            return self.text

        if self.mode == "thinking":
            end = self.text.find(self.close_tag)
            if end == -1:
                return None
            self.mode = "answer"
            self._answer_start = end + len(self.close_tag)

        return self.text[self._answer_start:].lstrip()
