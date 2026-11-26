import torch

from minigpt import GPT, PRESETS, ModelConfig


def tiny(**kw) -> ModelConfig:
    return ModelConfig(vocab_size=101, block_size=32, n_layer=2, n_head=4, n_embd=32, **kw)


def test_base_preset_has_about_100m_params():
    m = GPT(ModelConfig(vocab_size=32_000, **PRESETS["base"]))
    n = m.num_params()
    assert 100e6 < n < 120e6, n


def test_forward_shapes_and_loss():
    m = GPT(tiny())
    x = torch.randint(0, 101, (3, 16))
    logits, loss, _ = m(x, x)
    assert logits.shape == (3, 16, 101)
    # na inicialização a loss deve ser próxima de ln(vocab)
    assert abs(loss.item() - torch.log(torch.tensor(101.0)).item()) < 0.5


def test_attention_is_causal():
    torch.manual_seed(0)
    m = GPT(tiny()).train(False)
    x = torch.randint(0, 101, (1, 20))
    x2 = x.clone()
    x2[0, 10:] = torch.randint(0, 101, (10,))
    l1, _, _ = m(x, x)
    l2, _, _ = m(x2, x2)
    assert torch.allclose(l1[0, :10], l2[0, :10], atol=1e-5)
    assert not torch.allclose(l1[0, 10:], l2[0, 10:], atol=1e-5)


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = GPT(tiny()).eval()
    x = torch.randint(0, 101, (2, 12))
    full, _, _ = m(x, x)
    # prefill de 5 tokens, prefill de mais 3 e depois um token por vez
    _, _, cache = m(x[:, :5])
    logits, _, cache = m(x[:, 5:8], kv_caches=cache)
    assert torch.allclose(logits[:, -1], full[:, 7], atol=1e-5)
    for t in range(8, 12):
        logits, _, cache = m(x[:, t : t + 1], kv_caches=cache)
        assert torch.allclose(logits[:, -1], full[:, t], atol=1e-5)


def test_generate_greedy_equals_no_cache_argmax():
    torch.manual_seed(0)
    m = GPT(tiny()).eval()
    x = torch.randint(0, 101, (1, 4))
    out = m.generate(x, 40, temperature=0)  # passa do block_size: testa a janela deslizante
    assert out.shape == (1, 44)
    seq = x
    for _ in range(10):
        logits, _, _ = m(seq, seq)
        seq = torch.cat([seq, logits[:, -1].argmax(-1, keepdim=True)], 1)
    assert torch.equal(out[:, :14], seq)


def test_can_overfit_small_batch():
    torch.manual_seed(0)
    m = GPT(tiny())
    opt = m.configure_optimizer(0.0, 3e-3, (0.9, 0.95), "cpu")
    x = torch.randint(0, 101, (4, 32))
    for _ in range(150):
        _, loss, _ = m(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.3


def test_grad_checkpointing_same_gradients():
    torch.manual_seed(0)
    m = GPT(tiny())
    x = torch.randint(0, 101, (2, 16))
    _, loss, _ = m(x, x)
    loss.backward()
    g1 = m.wte.weight.grad.clone()
    m.zero_grad()
    m.grad_checkpointing = True
    _, loss, _ = m(x, x)
    loss.backward()
    assert torch.allclose(g1, m.wte.weight.grad, atol=1e-6)
