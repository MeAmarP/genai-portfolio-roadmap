import pytest
from PIL import Image

pytest.importorskip("transformers")
pytest.importorskip("torch")

BASE = "HuggingFaceTB/SmolVLM-500M-Instruct"
ANSWERS = ['{"abandoned": true, "description": "a black bag"}', '{"abandoned": false, "description": "a bench"}']


@pytest.fixture(scope="module")
def processor():
    from edgewatch.train.lora import load_processor

    try:
        return load_processor(BASE, local_files_only=True)
    except Exception as e:  # not in the local HF cache
        pytest.skip(f"processor not in local cache: {e}")


def make_row(tmp_path, i, answer):
    path = tmp_path / f"{i}.png"
    Image.new("RGB", (512, 512), (40 * i, 90, 160)).save(path)
    return {
        "id": f"r{i}",
        "images": [str(path)],
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "You are a camera assistant."}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Is it abandoned?"}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ],
    }


def test_collate_masks_non_assistant_tokens(processor, tmp_path):
    from edgewatch.train.lora import make_collate

    rows = [make_row(tmp_path, i, a) for i, a in enumerate(ANSWERS)]
    batch = make_collate(processor)(rows)
    tok = processor.tokenizer
    image_id = processor.image_token_id
    assert batch["labels"].shape == batch["input_ids"].shape
    for i, answer in enumerate(ANSWERS):
        labels, ids = batch["labels"][i], batch["input_ids"][i]
        keep = labels != -100
        assert keep.any()
        # unmasked tokens are one contiguous span: the assistant reply plus end-of-turn
        idx = keep.nonzero().flatten()
        assert idx[-1] - idx[0] + 1 == len(idx)
        text = tok.decode(labels[keep])
        assert text.strip() == answer + "<end_of_utterance>"
        assert not (labels[ids == image_id] != -100).any()
        assert not (labels[batch["attention_mask"][i] == 0] != -100).any()


def test_one_512_crop_is_one_image_tile(processor, tmp_path):
    from edgewatch.train.lora import make_collate

    batch = make_collate(processor)([make_row(tmp_path, 0, ANSWERS[0])])
    assert tuple(batch["pixel_values"].shape) == (1, 1, 3, 512, 512)  # no 4x4 split + global view
    assert int((batch["input_ids"] == processor.image_token_id).sum()) == 64
    assert processor.image_processor.do_image_splitting is False
