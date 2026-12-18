from fpl_bot.utils import ReasoningStreamFilter


def _stream(f, chunks):
    out = None
    for c in chunks:
        out = f.feed(c) or out
    return out


def test_prompt_opened_think_block():
    """DeepSeek-R1 / Qwen3: the template ends with '<think>\\n'; output only closes it."""
    f = ReasoningStreamFilter("...<|Assistant|><think>\n")
    assert f.feed("Let me weigh ") is None
    assert f.feed("the options.</thi") is None          # partial close tag stays hidden
    assert f.feed("nk>\n\n**Answer**") == "**Answer**"
    assert f.reasoning == "Let me weigh the options."


def test_model_opened_gemma_channel():
    f = ReasoningStreamFilter("<start_of_turn>model\n")
    assert f.feed("<|chan") is None                     # could be a partial opening tag
    assert f.feed("nel>thought\nplanning") is None
    assert _stream(f, ["<channel|>", "Captain Wirtz."]) == "Captain Wirtz."
    assert not f.still_thinking


def test_plain_output_passes_through():
    f = ReasoningStreamFilter("plain prompt")
    assert f.feed("Hello") == "Hello"
    assert f.feed(" there") == "Hello there"
    assert f.reasoning == ""


def test_unfinished_reasoning_shows_nothing():
    f = ReasoningStreamFilter("x<think>\n")
    assert _stream(f, ["still ", "thinking"]) is None
    assert f.still_thinking
