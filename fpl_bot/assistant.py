import logging
import pickle
import queue
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple

import faiss
import gradio as gr
import pandas as pd
from mlx_lm import load, stream_generate
from mlx_lm.generate import GenerationResponse
from mlx_lm.sample_utils import make_sampler
from sentence_transformers import SentenceTransformer

from fpl_bot import config, optimizer, prompts, utils

# ------------------------------------------------------------------------------
# Logging Configuration
# ------------------------------------------------------------------------------
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Singleton Services (Efficient Resource Management)
# ------------------------------------------------------------------------------

class ModelService:
    """
    Manages the Local LLM (see config.MODEL_NAME), loaded once (singleton).

    MLX arrays belong to the GPU stream of the thread that created them, and Gradio answers
    each request on a worker thread. So the model is loaded and run on one dedicated thread,
    and tokens are handed back through a queue. Requests also take turns on the GPU.
    """
    _instance = None
    _DONE = object()

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self._jobs: "queue.Queue" = queue.Queue()
        self._ready = threading.Event()
        self._load_error: Optional[BaseException] = None
        threading.Thread(target=self._worker, name="mlx-worker", daemon=True).start()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            instance = cls()
            instance._ready.wait()
            if instance._load_error is not None:
                raise instance._load_error
            cls._instance = instance
        return cls._instance

    def _load_model(self):
        logger.info(f"🤖 Loading LLM: {config.MODEL_NAME}...")
        try:
            self.model, self.tokenizer = load(config.MODEL_NAME)
            logger.info("✅ LLM loaded successfully.")
        except Exception as e:
            logger.critical(f"❌ Failed to load LLM: {e}")
            raise

    def _worker(self):
        """Owns every MLX call: loads the model, then runs generation jobs one at a time."""
        try:
            self._load_model()
        except BaseException as e:
            self._load_error = e
            return
        finally:
            self._ready.set()

        while True:
            prompt, max_tokens, out, cancelled = self._jobs.get()
            try:
                sampler = make_sampler(temp=config.TEMPERATURE, top_p=config.TOP_P)
                for response in stream_generate(self.model, self.tokenizer, prompt=prompt,
                                                max_tokens=max_tokens, sampler=sampler):
                    if cancelled.is_set():  # the consumer stopped reading (e.g. the user navigated away)
                        break
                    out.put(response)
            except Exception as e:
                out.put(e)
            finally:
                out.put(self._DONE)

    def render_prompt(self, messages: List[Dict[str, str]]) -> str:
        """
        Apply the model's chat template. Each message's text is compressed first, never the
        templated string: the template's trailing '<think>\n' and special tokens must stay intact.
        """
        compressed = [{**m, "content": utils.compress_prompt(m["content"])} for m in messages]
        template_kwargs = {} if config.ENABLE_THINKING is None else {"enable_thinking": config.ENABLE_THINKING}
        return self.tokenizer.apply_chat_template(compressed, add_generation_prompt=True, tokenize=False,
                                                  **template_kwargs)

    def generate_stream(self, prompt: str,
                        max_tokens: Optional[int] = None) -> Generator[GenerationResponse, None, None]:
        """
        Streams generation step by step, from any thread. Each response carries the new text
        plus generation_tokens and finish_reason ('length' means the token budget ran out).
        """
        out: "queue.Queue" = queue.Queue()
        cancelled = threading.Event()
        self._jobs.put((prompt, max_tokens or config.MAX_NEW_TOKENS, out, cancelled))
        try:
            while (item := out.get()) is not self._DONE:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            cancelled.set()


class FAISSService:
    """
    Manages the Vector Database (FAISS).
    Handles semantic search retrieval.
    """
    _instance = None

    def __init__(self):
        self.index = None
        self.documents = None
        self.embedding_model = None
        self.metadatas = None
        self.status_doc_by_player: Dict[int, str] = {}

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._load_assets()
        return cls._instance

    def _load_assets(self):
        logger.info("🧠 Loading RAG Assets (FAISS + Embeddings)...")
        try:
            self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
            self.index = faiss.read_index(config.FAISS_INDEX_PATH)
            with open(config.DOCUMENTS_PATH, "rb") as f:
                self.documents = pickle.load(f)
            with open(config.METADATA_PATH, "rb") as f:
                self.metadatas = pickle.load(f)
            # Exact player_id -> status document index (no semantic search needed for known players)
            self.status_doc_by_player = {
                meta["player_id"]: doc
                for doc, meta in zip(self.documents, self.metadatas)
                if meta.get("doc_type") == "current_status"
            }
            logger.info(f"✅ RAG System Ready ({len(self.documents)} documents loaded).")
        except Exception as e:
            logger.error(f"❌ Failed to load RAG assets. Did you run 'vector_db.py'? Error: {e}")
            raise

    def query_context(self, query: str, top_k: int = 15, doc_type: str = "all") -> List[str]:
        """Wrapper for the util function."""
        return utils.query_faiss(query, top_k, self.index, self.documents, self.embedding_model, self.metadatas,
                                 doc_type)

    def get_player_docs(self, player_ids: List[int]) -> List[str]:
        """Return the current-status document for each player, in order, skipping unknown IDs."""
        docs = [self.status_doc_by_player.get(int(pid)) for pid in dict.fromkeys(player_ids)]
        missing = sum(d is None for d in docs)
        if missing:
            logger.warning(f"⚠️ {missing} player(s) have no status document. Rebuild the knowledge base?")
        return [d for d in docs if d]


# ------------------------------------------------------------------------------
# Context Builders
# ------------------------------------------------------------------------------

class FPLService:
    @staticmethod
    def get_user_team_context(player_ids: List[int], faiss_service: FAISSService) -> str:
        """Retrieves the status docs for the players currently in the user's team."""
        return "\n---\n".join(faiss_service.get_player_docs(player_ids))

    @staticmethod
    def get_transfer_context(conn: sqlite3.Connection, next_gw: int, faiss_service: FAISSService,
                             user_team: Dict[str, Any]
                             ) -> Tuple[str, List[optimizer.TransferSuggestion], List[str], str]:
        """
        Computes legal, affordable transfers and captaincy in code (optimizer), then
        attaches the incoming players' status documents so the LLM can explain them.
        Returns (prompt text, plan moves followed by any alternatives, captain names best first,
        the plan as markdown for the user).
        """
        squad_records = user_team.get("player_data", [])
        if not squad_records:
            return "No squad loaded.", [], [], ""

        players_df = pd.read_sql_query(
            "SELECT player_id, name, team_id, position, price, status, form, points_per_game FROM players",
            conn)
        fixtures_df = pd.read_sql_query("SELECT * FROM fixtures", conn)
        team_names = dict(conn.execute("SELECT team_id, name FROM teams").fetchall())

        squad = pd.DataFrame(squad_records)[["player_id", "name", "team_id", "position", "selling_price"]]
        projections = optimizer.project_points(players_df, fixtures_df, next_gw)
        bank = int(user_team.get("bank", 0))

        free_transfers = int(user_team.get("free_transfers", 1))

        plan, squad_after = optimizer.plan_transfers(squad, players_df, projections, bank, team_names,
                                                         free_transfers)
        # With a single move, offer other options for it; with several, the plan is the answer.
        alternatives = []
        if len(plan) == 1:
            alternatives = [s for s in optimizer.rank_transfers(squad, players_df, projections, bank, team_names)
                            if s.out_id != plan[0].out_id and s.gain >= optimizer.MIN_GAIN_PER_TRANSFER][:2]
        captains = optimizer.suggest_captains(
            squad_after, optimizer.project_points(players_df, fixtures_df, next_gw, horizon=1))
        prices_estimated = user_team.get("prices_estimated", False)
        summary = optimizer.format_recommendations(
            plan, alternatives, captains, bank, free_transfers, next_gw, prices_estimated=prices_estimated)
        rendered = optimizer.render_plan_markdown(
            plan, alternatives, captains, bank, free_transfers, next_gw, prices_estimated=prices_estimated)
        suggestions = plan + alternatives
        logger.info(f"🎯 Computed transfers ({free_transfers} free): "
                    f"{[(s.out_name, s.in_name, s.gain) for s in suggestions]}")

        target_docs = faiss_service.get_player_docs([s.in_id for s in suggestions])
        if target_docs:
            summary += "\n\nIncoming player details:\n" + "\n---\n".join(target_docs)
        return summary, suggestions, list(captains["name"]), rendered


# ------------------------------------------------------------------------------
# Prompt Construction
# ------------------------------------------------------------------------------

def _message_text(content: Any) -> str:
    """Gradio 6 stores message content as a list of parts ({'type': 'text', 'text': ...}); older versions use str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict)).strip()
    return ""


def format_history(history: List[Dict[str, Any]]) -> str:
    """Converts the Gradio 'messages' format into a string for the prompt context."""
    if not history:
        return "No prior conversation."

    formatted = []
    for msg in history[-4:]:  # Only keep last 4 turns to save context window
        role = "User" if msg['role'] == "user" else "Assistant"
        formatted.append(f"{role}: {_message_text(msg.get('content'))}")
    return "\n".join(formatted)


def format_prompt(
        system_prompt: str,
        query: str,
        message_context: str,
        rank_info: str,
        user_team_list: str,
        user_team_context: str,
        transfer_context: str,
        chip_advice: str,
        risk_level: str,
        history_str: str
) -> List[Dict[str, str]]:
    """
    Assembles all data sources into a single structured prompt.
    """
    user_content = f"""
### 📊 USER CONTEXT
**Current Rank:** {rank_info}
**Current Team:** {user_team_list}
**Selected Risk Level:** {risk_level}

### 🧠 KNOWLEDGE BASE (RAG)
**Your Squad Analysis:**
{user_team_context}

**Computed Recommendations (verified: same position, affordable, max 3 per club):**
{transfer_context if transfer_context else "No transfer data requested."}

**Relevant General Info:**
{message_context}

### 💡 STRATEGIC ADVICE
{chip_advice if chip_advice else "No chip strategy relevant."}

### 📜 CONVERSATION HISTORY
{history_str}

---
### ❓ USER QUERY
"{query}"
"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]


# ------------------------------------------------------------------------------
# Main Chat Logic
# ------------------------------------------------------------------------------

@dataclass
class PromptBundle:
    """Everything one chat turn sends to the model, plus the code-computed answers for evaluation."""
    messages: List[Dict[str, str]]
    intent: str
    transfers: List[optimizer.TransferSuggestion] = field(default_factory=list)
    captains: List[str] = field(default_factory=list)
    rendered_plan: str = ""  # code-rendered plan and captain, shown above the model's answer


FIXTURE_KEYWORDS = ["fixture", "schedule", "run", "easy", "easier", "easiest", "difficult", "difficulty"]
PLAN_UNAVAILABLE = "⚠️ *Couldn't compute a transfer plan right now (no squad or gameweek data). The answer below is general.*"
# Words that mean transfer or captaincy help. Generic words ('who', 'best', 'start', 'pick') are
# not enough on their own: "Who has the highest xG?" is a stat question, not a request for a plan.
ADVICE_KEYWORDS = [
    "transfer", "sell", "buy", "captain", "captaincy", "wildcard", "chip", "replace", "optimize", "optimise",
    "suggestion", "recommend", "recommendation", "trade", "bench", "upgrade", "downgrade",
]
# "Who should I start?", "Should I keep Saka?", "Bring in a midfielder", "Get Salah out", "my team".
ADVICE_PHRASES = re.compile(
    r"\bshould i\b|\b(?:bring|get|ship|swap|take)\b(?:\s+\S+){0,2}?\s+(?:in|out)\b|\bmy (?:team|squad)\b",
    re.IGNORECASE)


def _mentions_any(text: str, keywords: List[str]) -> bool:
    """Whole-word match, allowing a plural ('runs', 'fixtures'). 'run' does not match 'Bruno'."""
    pattern = r"\b(?:" + "|".join(map(re.escape, keywords)) + r")(?:s|es)?\b"
    return re.search(pattern, text, re.IGNORECASE) is not None


def wants_advice(message: str) -> bool:
    """Whether the question asks for transfer or captaincy help (computed recommendations apply)."""
    return _mentions_any(message, ADVICE_KEYWORDS) or ADVICE_PHRASES.search(message) is not None


def classify_intent(message: str) -> str:
    """Keyword routing: 'fixture_analysis', 'player_advice' or 'general'."""
    if _mentions_any(message, FIXTURE_KEYWORDS):
        return "fixture_analysis"
    if wants_advice(message):
        return "player_advice"
    return "general"


def build_prompt(message: str, history: List[Dict[str, Any]], risk_level: str, user_team: Dict[str, Any],
                 user_team_list: str, user_context: str, next_gw: Optional[int],
                 faiss_service: "FAISSService") -> PromptBundle:
    """Route the question, gather context and assemble the chat messages. No model calls."""
    # 1. Intent Determination & Prompt Selection
    intent = classify_intent(message)
    logger.info(f"🎯 Intent: {intent}")

    # 2. Computed recommendations
    transfer_context, chip_advice = "", ""
    transfers: List[optimizer.TransferSuggestion] = []
    captains: List[str] = []
    rendered_plan = ""
    # Computed for any advice question, including one routed to fixtures
    # ("Who should I bring in for a good fixture run?").
    if wants_advice(message) and next_gw:
        try:
            with sqlite3.connect(config.DB_NAME) as conn:
                transfer_context, transfers, captains, rendered_plan = FPLService.get_transfer_context(
                    conn, next_gw, faiss_service, user_team)
            chip_advice = utils.get_chip_strategy_advice(user_team.get("player_data", []), next_gw)
        except Exception as e:
            logger.warning(f"⚠️ Advice retrieval warning: {e}")

    # The table is shown only with ADVICE_PROMPT, which tells the model it is on screen. Other intents
    # still get the computed moves as context text. Without a plan, the advice prompt (which forbids
    # numbers because "the table has them") would leave the user with no plan at all.
    if intent == "player_advice" and rendered_plan:
        system_prompt = f"{prompts.ADVICE_PROMPT}\n\n### EXAMPLES:{prompts.FEW_SHOT_ADVICE}"
    elif intent == "player_advice":
        system_prompt = prompts.GENERAL_PROMPT + prompts.NO_PLAN_NOTE
        rendered_plan = PLAN_UNAVAILABLE
    else:
        system_prompt = prompts.GENERAL_PROMPT
        rendered_plan = ""

    # 3. Semantic Search (Static RAG)
    try:
        doc_type_filter = "fixture_run" if intent == "fixture_analysis" else "current_status"
        rag_hits = faiss_service.query_context(message, top_k=config.TOP_K_RESULTS, doc_type=doc_type_filter)
        message_context = "\n---\n".join(rag_hits)
    except Exception as e:
        message_context = ""
        logger.error(f"⚠️ FAISS Search failed: {e}")

    # 4. Prompt Assembly
    messages = format_prompt(
        system_prompt, message, message_context,
        user_team.get("rank_string", "N/A"),
        user_team_list, user_context,
        transfer_context, chip_advice,
        risk_level, format_history(history)
    )
    return PromptBundle(messages=messages, intent=intent, transfers=transfers, captains=captains,
                        rendered_plan=rendered_plan)


def chat_logic(
        message: str,
        history: List[Dict[str, str]],  # Gradio 'messages' format
        team_id: Optional[int],
        risk_level: str,
        user_team: Dict[str, Any],
        user_team_list: str,
        user_context: str
) -> Generator[str, None, None]:
    if not team_id:
        yield "⚠️ Please enter your Team ID above and click 'Load My Team' to start."
        return

    logger.info(f"📨 Query Received: '{message}' | Team: {team_id}")
    faiss_service = FAISSService.get_instance()
    model_service = ModelService.get_instance()

    bundle = build_prompt(message, history, risk_level, user_team, user_team_list, user_context,
                          utils.get_next_gw(), faiss_service)
    prompt_str = model_service.render_prompt(bundle.messages)

    logger.info("🤖 Generating response...")
    # The computed plan shows at once; the model's explanation streams in below it.
    prefix = f"{bundle.rendered_plan}\n\n---\n\n" if bundle.rendered_plan else ""
    if prefix:
        yield prefix
    for chunk in stream_answer(model_service.generate_stream(prompt_str), prompt_str):
        yield prefix + chunk


def stream_answer(responses: Iterable[GenerationResponse], prompt_str: str) -> Generator[str, None, None]:
    """
    Turns raw model output into what the chat UI shows: a progress line while the
    model reasons, then only the answer after '</think>'. The reasoning is logged at
    DEBUG level, never shown.
    """
    reasoning_filter = utils.ReasoningStreamFilter(prompt_str)
    answer = None
    finish_reason = None
    tokens = 0

    try:
        for response in responses:
            tokens = response.generation_tokens
            finish_reason = response.finish_reason
            answer = reasoning_filter.feed(response.text)
            if answer is None:
                yield f"🧠 *Analyzing FPL stats & fixtures... ({tokens} reasoning tokens)*"
            elif answer:
                yield answer
    except Exception as e:
        logger.error(f"❌ Generation Error: {e}")
        yield "⚠️ An error occurred during generation. Please check the logs."
        return

    logger.debug(f"💭 Model reasoning:\n{reasoning_filter.reasoning}")
    logger.info(f"✅ Generated {tokens} tokens (finish: {finish_reason}).")

    if reasoning_filter.still_thinking and finish_reason == "length":
        yield ("⚠️ The model used its whole token budget reasoning and never reached an answer. "
               "Try a narrower question, or raise `MAX_NEW_TOKENS` in config.py.")
    elif not answer:
        yield "⚠️ The model stopped without giving an answer. Please try again."
    elif finish_reason == "length":
        yield answer + "\n\n*⚠️ Answer cut off: token budget reached.*"


# ------------------------------------------------------------------------------
# UI Callbacks
# ------------------------------------------------------------------------------

def load_team_state(team_id: int) -> Tuple[Dict[str, Any], str, str]:
    """
    Fetch a manager's squad and build the context the chat uses:
    (user_team, user_team_list, user_context). Raises ValueError with a user-facing message.
    """
    # Picks are published per gameweek once its deadline passes, so read the latest
    # deadline's picks but attach fixtures for the upcoming deadline.
    picks_gw = utils.get_current_gw()
    fixture_gw = utils.get_next_gw()
    if not fixture_gw:
        raise ValueError("Could not connect to FPL API (No current Gameweek).")
    if not picks_gw:
        raise ValueError("The season hasn't started yet: team picks are published after the GW1 deadline.")

    # Fetch basic team info (Includes Next Match Logic from utils)
    user_team = utils.get_user_team(team_id, picks_gw, fixture_gw)
    if not user_team or not user_team.get("player_data"):
        raise ValueError(f"Team {team_id} not found or has no players.")

    # Position (for legal swaps), status/news and the next match, so the model need not guess them
    user_team_list = utils.format_squad_list(user_team["player_data"])

    player_ids = [p['player_id'] for p in user_team["player_data"]]
    user_context = FPLService.get_user_team_context(player_ids, FAISSService.get_instance())
    return user_team, user_team_list, user_context


def set_team_info(team_id_str: str, risk_level: str):
    """
    Fetches the user's team data when they click the 'Set' button.
    Stores this in Gradio State so we don't re-fetch it every message.
    """
    if not team_id_str.strip().isdigit():
        raise gr.Error("Invalid Team ID. Please enter numbers only.")

    team_id = int(team_id_str)
    gr.Info(f"🔄 Fetching data for Team {team_id}...")

    try:
        user_team, user_team_list, user_context = load_team_state(team_id)
    except Exception as e:
        logger.error(f"Setup failed: {e}")
        raise gr.Error(f"Error loading team: {e}")

    gr.Info(f"✅ Success! Loaded {len(user_team['player_data'])} players for Team {team_id}.")
    return team_id, risk_level, user_team, user_team_list, user_context


# ------------------------------------------------------------------------------
# Gradio App Launcher
# ------------------------------------------------------------------------------

# Gradio 6: theme is passed to launch(), see launch_ui()
THEME = gr.themes.Soft()

with gr.Blocks(title="FPL AI Agent") as demo:
    # Header
    gr.Markdown(
        """
        # ⚽ FPL RAG Assistant
        **Your Personal Fantasy Premier League Analyst** *Powered by Deepseek, FAISS, and Live FPL Data*
        """
    )

    # State Variables (Hidden memory)
    team_state = gr.State(None)
    risk_state = gr.State("Balanced")
    user_team_state = gr.State({})
    user_team_list_state = gr.State("")
    user_context_state = gr.State("")

    # Configuration Row
    with gr.Row(variant="panel"):
        with gr.Column(scale=1):
            team_input = gr.Textbox(
                label="FPL Team ID",
                placeholder="e.g. 5978138",
                info="Find this in your browser URL on the FPL Points page."
            )
        with gr.Column(scale=1):
            risk_input = gr.Radio(
                ["Conservative", "Balanced", "Aggressive"],
                label="Strategy / Risk Profile",
                value="Balanced",
                interactive=True
            )
        with gr.Column(scale=1):
            set_btn = gr.Button("🚀 Load My Team", variant="primary")

    # Chat Interface
    chatbot = gr.ChatInterface(
        fn=chat_logic,
        additional_inputs=[
            team_state,
            risk_state,
            user_team_state,
            user_team_list_state,
            user_context_state
        ],
        title="💬 Chat with Magujawischlichhetu the Astute",
        description="Ask questions about transfers, captaincy, and chips.",
    )

    # Event Wiring
    set_btn.click(
        fn=set_team_info,
        inputs=[team_input, risk_input],
        outputs=[team_state, risk_state, user_team_state, user_team_list_state, user_context_state]
    )

if __name__ == "__main__":
    # Ensure assets are loaded before UI starts
    print("--- ⏳ Initializing System ---")
    try:
        # Pre-load to fail fast if config is wrong
        FAISSService.get_instance()
        ModelService.get_instance()
        print("--- ✅ System Ready. Launching UI ---")
        demo.launch(theme=THEME)
    except Exception as e:
        print(f"--- ❌ Fatal Startup Error: {e} ---")
