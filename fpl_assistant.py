import logging
import pickle
import sqlite3
from typing import Any, Dict, Generator, Iterable, List, Optional

import faiss
import gradio as gr
import pandas as pd
from mlx_lm import load, stream_generate
from mlx_lm.generate import GenerationResponse
from mlx_lm.sample_utils import make_sampler
from sentence_transformers import SentenceTransformer

import config
import fpl_optimizer
import prompts
import utils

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
    Manages the Local LLM (see config.MODEL_NAME).
    Uses the Singleton pattern to ensure we only load the heavy model once.
    """
    _instance = None

    def __init__(self):
        self.model = None
        self.tokenizer = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        logger.info(f"🤖 Loading LLM: {config.MODEL_NAME}...")
        try:
            self.model, self.tokenizer = load(config.MODEL_NAME)
            logger.info("✅ LLM loaded successfully.")
        except Exception as e:
            logger.critical(f"❌ Failed to load LLM: {e}")
            raise

    def generate_stream(self, prompt: str,
                        max_tokens: int = config.MAX_NEW_TOKENS) -> Generator[GenerationResponse, None, None]:
        """
        Streams generation step by step. Each response carries the new text plus
        generation_tokens and finish_reason ('length' means the token budget ran out).
        """
        sampler = make_sampler(temp=config.TEMPERATURE, top_p=config.TOP_P)
        yield from stream_generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens,
                                   sampler=sampler)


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
            logger.error(f"❌ Failed to load RAG assets. Did you run 'fpl_build_vector_db.py'? Error: {e}")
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
                             user_team: Dict[str, Any]) -> str:
        """
        Computes legal, affordable transfers and captaincy in code (fpl_optimizer), then
        attaches the incoming players' status documents so the LLM can explain them.
        """
        squad_records = user_team.get("player_data", [])
        if not squad_records:
            return "No squad loaded."

        players_df = pd.read_sql_query(
            "SELECT player_id, name, team_id, position, price, status, form, points_per_game, ep_next FROM players",
            conn)
        fixtures_df = pd.read_sql_query("SELECT * FROM fixtures", conn)
        team_names = dict(conn.execute("SELECT team_id, name FROM teams").fetchall())

        squad = pd.DataFrame(squad_records)[["player_id", "name", "team_id", "position", "selling_price"]]
        projections = fpl_optimizer.project_points(players_df, fixtures_df, next_gw)
        bank = int(user_team.get("bank", 0))

        suggestions = fpl_optimizer.suggest_transfers(squad, players_df, projections, bank, team_names)
        captains = fpl_optimizer.suggest_captains(squad, players_df)
        summary = fpl_optimizer.format_recommendations(
            suggestions, captains, bank, next_gw, prices_estimated=user_team.get("prices_estimated", False))
        logger.info(f"🎯 Computed transfers: {[(s.out_name, s.in_name, s.gain) for s in suggestions]}")

        target_docs = faiss_service.get_player_docs([s.in_id for s in suggestions])
        if target_docs:
            summary += "\n\nIncoming player details:\n" + "\n---\n".join(target_docs)
        return summary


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

def chat_logic(
        message: str,
        history: List[Dict[str, str]],  # Gradio 'messages' format
        team_id: Optional[int],
        risk_level: str,
        user_team: Dict[str, Any],
        user_team_list: str,
        user_context: str
) -> Generator[str, None, None]:
    # 1. Validation
    if not team_id:
        yield "⚠️ Please enter your Team ID above and click 'Load My Team' to start."
        return

    logger.info(f"📨 Query Received: '{message}' | Team: {team_id}")

    # 2. Service Initialization
    faiss_service = FAISSService.get_instance()
    model_service = ModelService.get_instance()
    next_gw = utils.get_next_gw()

    # 3. Intent Classification
    advice_keywords = [
        "transfer", "change", "sell", "buy", "captain", "wildcard", "chip", "replace",
        "optimize", "fix", "move", "suggestion", "recommend", "pick",
        "who", "whom", "best", "option", "trade", "bench", "start", "transfers"
    ]
    is_advice_query = any(k in message.lower() for k in advice_keywords)

    # 4. Intent Determination & Prompt Selection
    intent = "general"
    if any(k in message.lower() for k in ["fixture", "schedule", "run", "easy", "difficult"]):
        intent = "fixture_analysis"
        system_prompt = prompts.GENERAL_PROMPT
        logger.info("🎯 Intent: Fixture Analysis")
    elif is_advice_query:
        intent = "player_advice"
        system_prompt = f"{prompts.ADVICE_PROMPT}\n\n### EXAMPLES:{prompts.FEW_SHOT_ADVICE}"
        logger.info("🎯 Intent: Player Advice (Retrieving transfer targets...)")
    else:
        system_prompt = prompts.GENERAL_PROMPT
        logger.info("🎯 Intent: General Chat")

    # 5. Data Retrieval (Dynamic)
    transfer_context = ""
    chip_advice = ""

    if is_advice_query and next_gw:
        try:
            with sqlite3.connect(config.DB_NAME) as conn:
                transfer_context = FPLService.get_transfer_context(conn, next_gw, faiss_service, user_team)
            chip_advice = utils.get_chip_strategy_advice(user_team.get("player_data", []), next_gw)
        except Exception as e:
            logger.warning(f"⚠️ Advice retrieval warning: {e}")

    # 6. Semantic Search (Static RAG)
    try:
        # Determine the doc_type based on intent
        if intent == "fixture_analysis":
            doc_type_filter = "fixture_run"
        else:
            doc_type_filter = "current_status"

        rag_hits = faiss_service.query_context(message, top_k=10, doc_type=doc_type_filter)
        message_context = "\n---\n".join(rag_hits)
    except Exception as e:
        message_context = ""
        logger.error(f"⚠️ FAISS Search failed: {e}")

    # 7. Prompt Assembly
    history_str = format_history(history)
    prompt_messages = format_prompt(
        system_prompt, message, message_context,
        user_team.get("rank_string", "N/A"),
        user_team_list, user_context,
        transfer_context, chip_advice,
        risk_level, history_str
    )

    # 8. Inference
    # Compress each message's text, never the templated string: the template's trailing
    # '<think>\n' and special-token layout must reach the model untouched.
    for msg in prompt_messages:
        msg["content"] = utils.compress_prompt(msg["content"])
    prompt_str = model_service.tokenizer.apply_chat_template(
        prompt_messages, add_generation_prompt=True, tokenize=False
    )

    logger.info("🤖 Generating response...")
    yield from stream_answer(model_service.generate_stream(prompt_str), prompt_str)


def stream_answer(responses: Iterable[GenerationResponse], prompt_str: str) -> Generator[str, None, None]:
    """
    Turns raw model output into what the chat UI shows: a progress line while the
    model reasons, then only the answer after '</think>'. The reasoning is logged at
    DEBUG level, never shown.
    """
    reasoning_filter = utils.ReasoningStreamFilter(
        prompt_opens_think=prompt_str.rstrip().endswith(utils.THINK_OPEN)
    )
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
        # Picks are published per gameweek once its deadline passes, so read the latest
        # deadline's picks but attach fixtures for the upcoming deadline.
        picks_gw = utils.get_current_gw()
        fixture_gw = utils.get_next_gw()
        if not fixture_gw:
            raise gr.Error("Could not connect to FPL API (No current Gameweek).")
        if not picks_gw:
            raise gr.Error("The season hasn't started yet: team picks are published after the GW1 deadline.")

        # Fetch basic team info (Includes Next Match Logic from utils)
        user_team = utils.get_user_team(team_id, picks_gw, fixture_gw)
        if not user_team or not user_team.get("player_data"):
            raise gr.Error(f"Team {team_id} not found or has no players.")

        player_summaries = []
        player_ids = []

        for p in user_team["player_data"]:
            player_ids.append(p['player_id'])

            # --- Rich Context Injection ---
            # Includes position (for legal swaps) and 'Next Match' to prevent hallucinations
            summary = (
                f"{p['name']} ({p.get('position', '?')}) | "
                f"Sells: {fpl_optimizer.fmt_money(p['selling_price'])} | "
                f"Next: {p.get('next_match', 'N/A')} | "
                f"Form: {p.get('form', 0)} | "
                f"xG: {p.get('xG', 0)} | "
                f"xA: {p.get('xA', 0)}"
            )
            player_summaries.append(summary)

        user_team_list = "\n".join(player_summaries)  # Pass this rich list to the LLM

        # We need the FAISS service to get player context
        faiss_service = FAISSService.get_instance()
        user_context = FPLService.get_user_team_context(player_ids, faiss_service)

        gr.Info(f"✅ Success! Loaded {len(player_ids)} players for Team {team_id}.")
        return team_id, risk_level, user_team, user_team_list, user_context

    except Exception as e:
        logger.error(f"Setup failed: {e}")
        raise gr.Error(f"Error loading team: {str(e)}")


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
