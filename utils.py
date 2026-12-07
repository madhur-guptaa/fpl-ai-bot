import logging
import re
import sqlite3
import time
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import requests

import config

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


def get_user_team(team_id: int, picks_gw: int, fixture_gw: int) -> Dict[str, Any]:
    """
    Fetch user's FPL team info AND explicitly attach their next fixture.

    picks_gw: gameweek whose published picks to read (deadline already passed).
    fixture_gw: upcoming gameweek whose opponents to attach.
    """
    team_info = {'player_data': [], 'rank_string': "Rank info unavailable."}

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

    # 2. Fetch Current Team Picks
    if picks_gw:
        picks_url = f"{config.FPL_API_URL}entry/{team_id}/event/{picks_gw}/picks/"
        picks_data = fetch_json(picks_url)

        player_ids = [p['element'] for p in picks_data.get('picks', [])]

        if player_ids:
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

def find_transfer_targets(conn: sqlite3.Connection, next_gw: int, exclude_ids: List[int] = None,
                          num_gameweeks: int = 3, top_n: int = 15) -> List[Dict[str, Any]]:
    """
    Identify transfer targets over the next `num_gameweeks` starting at `next_gw`,
    EXCLUDING players the user already owns.
    Returns [{'player_id', 'name', 'position'}, ...] ranked best first.
    """
    try:
        # 1. Calculate Fixture Difficulty (Same as before)
        fixtures_df = pd.read_sql_query("SELECT * FROM fixtures", conn)
        future_mask = (fixtures_df["gameweek"] >= next_gw) & (fixtures_df["gameweek"] < next_gw + num_gameweeks)
        future_games = fixtures_df[future_mask].copy()

        if future_games.empty:
            return []

        team_difficulty = {}
        home_diff = future_games.groupby("home_team_id")["home_difficulty"].mean()
        away_diff = future_games.groupby("away_team_id")["away_difficulty"].mean()
        all_teams = set(home_diff.index).union(set(away_diff.index))
        for team_id in all_teams:
            d_h = home_diff.get(team_id, np.nan)
            d_a = away_diff.get(team_id, np.nan)
            team_difficulty[team_id] = np.nanmean([d_h, d_a])

        # 2. Select Potential Targets (Added player_id and position)
        players_df = pd.read_sql_query(
            "SELECT player_id, name, position, team_id, form, price, transfers_in FROM players WHERE status='a' AND price < 13.0",
            conn
        )

        # 3. EXCLUSION LOGIC (The Fix)
        if exclude_ids:
            players_df = players_df[~players_df['player_id'].isin(exclude_ids)]

        # 4. Scoring Logic
        players_df['next_difficulty'] = players_df['team_id'].map(team_difficulty).fillna(5)
        players_df["form"] = pd.to_numeric(players_df["form"], errors="coerce").fillna(0)

        # Score = Form + Fixtures + Market Trend
        players_df["score"] = (players_df["form"] * 1.5) + ((5 - players_df["next_difficulty"]) * 2.0)

        # 5. Return IDs (for exact document lookup) plus name/position for logging
        top_players = players_df.nlargest(top_n, "score")
        results = top_players[["player_id", "name", "position"]].to_dict("records")

        preview = [f"{p['name']} ({p['position']})" for p in results[:5]]
        logger.info(f"🎯 Top targets (excluding owned): {preview}")
        return results

    except Exception as e:
        logger.error(f"❌ Error finding transfer targets: {e}")
        return []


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

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


class ReasoningStreamFilter:
    """
    Separates a reasoning model's hidden chain of thought from its visible answer
    while tokens stream in.

    DeepSeek-R1 distill chat templates end the prompt with '<think>\\n', so the model's
    output starts mid-thought and only ever emits the closing '</think>'. Other models
    may emit '<think>' themselves, or not reason at all. Feed each text chunk to
    `feed()`; it returns the answer text visible so far, or None while thinking.
    """

    def __init__(self, prompt_opens_think: bool):
        # "thinking" | "answer" | "plain" (no reasoning block) | "undecided"
        self.mode = "thinking" if prompt_opens_think else "undecided"
        self.text = ""
        self._answer_start = 0

    @property
    def reasoning(self) -> str:
        """The chain of thought captured so far (empty for non-reasoning output)."""
        if self.mode == "plain":
            return ""
        end = self.text.find(THINK_CLOSE)
        thought = self.text if end == -1 else self.text[:end]
        return thought.replace(THINK_OPEN, "", 1).strip()

    @property
    def still_thinking(self) -> bool:
        return self.mode in ("thinking", "undecided")

    def feed(self, chunk: str) -> Optional[str]:
        self.text += chunk

        if self.mode == "undecided":
            head = self.text.lstrip()
            if head.startswith(THINK_OPEN):
                self.mode = "thinking"
            elif THINK_OPEN.startswith(head):
                return None  # could still be a partial '<think>' tag; wait for more
            else:
                self.mode = "plain"

        if self.mode == "plain":
            return self.text

        if self.mode == "thinking":
            end = self.text.find(THINK_CLOSE)
            if end == -1:
                return None
            self.mode = "answer"
            self._answer_start = end + len(THINK_CLOSE)

        return self.text[self._answer_start:].lstrip()
