"""Status/news in the squad list, the code-rendered plan, and the number-attribution check."""
import sqlite3

import pandas as pd

from evals import checks
from fpl_bot import assistant, config, optimizer, prompts, utils

CONTEXT = """Tarkowski (DEF) | Sells: £6.1m | Status: Available | Form: 2.0 | xG: 0.00
Hughes (DEF) | Status: Available | Form: 1.7 | xG: 0.10
---
Player Analysis: Hill (Bournemouth, DEF). Price: £4.5m. Current Form: 6.5.
1. OUT Tarkowski (DEF, sells £6.1m, 4.2 pts) -> IN Hill (DEF, Bournemouth, £4.5m, 17.1 pts)."""
NAMES = {"Tarkowski", "Hughes", "Hill", "B.Fernandes"}


def test_describe_status():
    assert utils.describe_status("a", "") == "Available"
    assert utils.describe_status("u", "Has joined Al Hilal permanently") == "Unavailable: Has joined Al Hilal permanently"
    assert utils.describe_status("d", None) == "Doubtful"


def test_squad_list_reads_status_and_news_from_the_database(tmp_path, monkeypatch):
    db = tmp_path / "fpl.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE players (player_id INTEGER, status TEXT, news TEXT)")
        conn.execute("INSERT INTO players VALUES (7, 'i', 'Hamstring - expected back 04 Jan')")
    monkeypatch.setattr(config, "DB_NAME", str(db))
    line = utils.format_squad_list([{"player_id": 7, "name": "Saka", "position": "MID", "selling_price": 101,
                                     "next_match": "vs X (H)", "form": "6.0", "xG": "3.1", "xA": "2.0"}])
    assert line == ("Saka (MID) | Sells: £10.1m | Status: Injured: Hamstring - expected back 04 Jan | "
                    "Next: vs X (H) | Form: 6.0 | xG: 3.1 | xA: 2.0")


def test_rendered_plan_has_every_move_and_the_captain():
    move = optimizer.TransferSuggestion(out_id=1, out_name="Tarkowski", in_id=2, in_name="Hill", position="DEF",
                                        in_team="Bournemouth", out_sell=61, in_price=45, out_points=4.2,
                                        in_points=17.1, bank_after=26, gain=12.9)
    captains = pd.DataFrame([{"player_id": 2, "name": "Hill", "position": "DEF", "next_gw_points": 6.7},
                             {"player_id": 3, "name": "Wirtz", "position": "MID", "next_gw_points": 6.4}])
    md = optimizer.render_plan_markdown([move], [], captains, bank=10, free_transfers=5, next_gw=17)
    assert "| 1 | Tarkowski (DEF, sells £6.1m) | Hill (DEF, Bournemouth) | £4.5m | 4.2 → 17.1 | +12.9 | £2.6m |" in md
    assert "**Hill** (DEF), 6.7 projected pts in GW17 · **Vice:** **Wirtz** (MID), 6.4 projected pts in GW17" in md
    assert "GW17–GW19" in md


def test_rendered_plan_without_moves_says_save():
    md = optimizer.render_plan_markdown([], [], pd.DataFrame(), bank=0, free_transfers=1, next_gw=17)
    assert "save the free transfer" in md and "1 free transfer " in md


def test_number_given_to_the_wrong_player_is_flagged():
    assert checks.misattributed_numbers("**Tarkowski** - form 6.5, poor.", CONTEXT, NAMES) == ["6.5 (Tarkowski)"]


def test_wrong_integer_form_claim_is_flagged():
    assert checks.misattributed_numbers("Hughes has a form of 5 lately.", CONTEXT, NAMES) == ["form 5 (Hughes)"]


def test_correct_attributions_pass():
    answer = ("* **Tarkowski** - form 2.0. Hill has form 6.5.\n"
              "* **Move 1: Tarkowski ➡️ Hill** - 17.1 projected vs 4.2.")
    assert checks.misattributed_numbers(answer, CONTEXT, NAMES) == []


def test_short_web_name_variant_is_recognised():
    ctx = "B.Fernandes (MID) | Form: 7.2"
    assert checks.misattributed_numbers("Fernandes has form 3.3.", ctx, NAMES) == ["3.3 (B.Fernandes)"]


def test_pronoun_sentence_belongs_to_the_previous_subject():
    answer = "* **Move 1: Tarkowski ➡️ Hill** - Hill is in form. His form of 6.5 beats Tarkowski."
    assert checks.misattributed_numbers(answer, CONTEXT, NAMES) == []
    assert checks.misattributed_numbers("* Tarkowski: form 6.5.", CONTEXT, NAMES) == ["6.5 (Tarkowski)"]


class _FakeFaiss:
    def query_context(self, *args, **kwargs):
        return ["doc"]


def _bundle(message, monkeypatch, tmp_path, plan="PLAN TABLE", next_gw=17):
    monkeypatch.setattr(config, "DB_NAME", str(tmp_path / "fpl.db"))
    monkeypatch.setattr(utils, "get_chip_strategy_advice", lambda *a: "")
    monkeypatch.setattr(assistant.FPLService, "get_transfer_context",
                        staticmethod(lambda *a: ("computed moves", [], ["Hill"], plan)))
    return assistant.build_prompt(message, [], "Balanced", {"player_data": []}, "", "", next_gw, _FakeFaiss())


def test_plan_table_only_for_advice_questions(monkeypatch, tmp_path):
    advice = _bundle("Who should I transfer in?", monkeypatch, tmp_path)
    assert advice.rendered_plan == "PLAN TABLE" and prompts.ADVICE_PROMPT in advice.messages[0]["content"]
    general = _bundle("How many goals has Saka scored?", monkeypatch, tmp_path)
    fixture = _bundle("Who should I bring in for a good fixture run?", monkeypatch, tmp_path)
    for bundle in (general, fixture):
        assert bundle.rendered_plan == "" and prompts.ADVICE_PROMPT not in bundle.messages[0]["content"]
    assert "computed moves" in str(fixture.messages)  # still in context as text


def test_advice_without_a_plan_shows_a_notice_and_drops_the_table_prompt(monkeypatch, tmp_path):
    for bundle in (_bundle("Who should I transfer in?", monkeypatch, tmp_path, plan=""),
                   _bundle("Who should I transfer in?", monkeypatch, tmp_path, next_gw=None)):
        assert bundle.rendered_plan == assistant.PLAN_UNAVAILABLE
        assert prompts.ADVICE_PROMPT not in bundle.messages[0]["content"]
        assert prompts.NO_PLAN_NOTE in bundle.messages[0]["content"]


def test_exact_web_name_beats_a_short_form_and_shared_short_forms_mean_everyone():
    names = {"Williams", "B.Williams", "N.Williams", "R.Ait-Nouri", "J.Ait-Nouri"}
    variants = checks.name_variants(names)
    assert variants["Williams"] == {"Williams"}
    assert variants["Ait-Nouri"] == {"R.Ait-Nouri", "J.Ait-Nouri"}
    ctx = "Williams (DEF) | Form: 4.1\n---\nB.Williams (DEF) | Form: 2.2"
    assert checks.misattributed_numbers("Williams has form 2.2.", ctx, names) == ["2.2 (Williams)"]
