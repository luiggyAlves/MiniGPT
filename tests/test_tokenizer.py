import pytest

from minigpt.tokenizer import EOT, BPETokenizer, Tokenizer

TEXTS = [
    "O Brasil é o maior país da América do Sul e da região da América Latina.",
    "A língua portuguesa é falada por mais de 260 milhões de pessoas!",
    "Ação, coração, informação — palavras com acentuação: é, ê, ã, õ, ç.",
    "Em 1500, Pedro Álvares Cabral chegou ao território que hoje é o Brasil.",
    "Manaus é a capital do Amazonas; a Floresta Amazônica é a maior do mundo.",
    "    espaços   múltiplos\n\ne quebras de linha\t\ttabs 😀 emoji",
] * 20


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(TEXTS, vocab_size=400, min_frequency=2)


def test_vocab_size_and_unique_tokens(tok):
    assert tok.vocab_size <= 400
    assert len(set(tok.id_to_token)) == tok.vocab_size
    assert tok.id_to_token[tok.eot_id] == EOT


def test_roundtrip(tok):
    for t in TEXTS[:6] + ["texto inédito: xilofone, 42 ½ — ok?"]:
        assert tok.decode(tok.encode(t)) == t


def test_compresses(tok):
    t = TEXTS[0]
    assert len(tok.encode(t)) < len(t.encode("utf-8")) / 2


def test_fast_engine_matches_reference(tok, tmp_path):
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    fast = Tokenizer(path)
    assert fast.vocab_size == tok.vocab_size
    assert fast.eot_id == tok.eot_id
    for t in TEXTS[:6] + ["texto inédito: xilofone, 42 ½ — ok?", "  a  b"]:
        assert fast.encode(t) == tok.encode(t)
        assert fast.decode(fast.encode(t)) == t
    assert fast.encode_batch(TEXTS[:3]) == [tok.encode(t) for t in TEXTS[:3]]
    assert fast.encode(EOT) == [tok.eot_id]


def test_save_load(tok, tmp_path):
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    tok2 = BPETokenizer.load(path)
    assert tok2.id_to_token == tok.id_to_token
