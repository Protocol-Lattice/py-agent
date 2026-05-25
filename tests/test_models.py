from py_agent.models import DummyLLM, combine_prompt_with_files, normalize_mime
from py_agent.types import File


def test_dummy_llm_uses_last_non_empty_line():
    model = DummyLLM("local:")
    assert model.generate("one\n\nlast") == "local: last"


def test_generate_with_files_inlines_text_and_marks_binary():
    text = File(name="notes.md", mime="", data=b"# Notes")
    image = File(name="image.png", mime="", data=b"\x89PNG")

    out = combine_prompt_with_files("prompt", [text, image])

    assert "<<<FILE notes.md [text/markdown]>>>" in out
    assert "# Notes" in out
    assert "[Non-text attachment] image.png (image/png)" in out


def test_normalize_mime_alias_and_extension():
    assert normalize_mime("photo.jpg", "image/jpg") == "image/jpeg"
    assert normalize_mime("clip.mov", "") == "video/quicktime"
