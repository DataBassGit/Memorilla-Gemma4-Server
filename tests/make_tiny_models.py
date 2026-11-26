"""Build a tiny random decoder, encoder and memory module so the server can be exercised without the real models.

    python tests/make_tiny_models.py <folder>

The decoder's chat template imitates Gemma 4's (turn markers, a system turn, and the empty thought channel on
generation prompts), which is the part of the prompt handling worth testing. The models are random, so the
text they produce is noise; the tests check the plumbing, not the answers.
"""

import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, Qwen2Model


def build(folder: Path) -> None:
    from memorilla.memory import MemoryModule

    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    specials = ["<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>", "<|channel>", "<channel|>"]
    corpus = [
        "You are a helpful assistant. system user model thought Memory",
        "User: My dog is called Biscuit and she is afraid of thunder. Assistant: Noted, Biscuit dislikes storms.",
        "What is my dog's name? Where did we go last spring? We moved to Lisbon. The answer is 42.",
    ]
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    tokenizer.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>", unk_token="<unk>",
        additional_special_tokens=["<|turn>", "<turn|>", "<|channel>", "<channel|>"],
    )
    fast.chat_template = (
        "{{ bos_token }}{% for m in messages %}{{ '<|turn>' + ('model' if m['role'] == 'assistant' else m['role']) + '\n' "
        "+ (m['content'] | trim) + '<turn|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|turn>model\n' }}"
        "{% if not enable_thinking %}{{ '<|channel>thought\n<channel|>' }}{% endif %}{% endif %}"
    )

    config = Qwen2Config(vocab_size=len(fast) + 8, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=8192)
    decoder = Qwen2ForCausalLM(config)
    decoder.generation_config.eos_token_id = [fast.eos_token_id, fast.convert_tokens_to_ids("<turn|>")]
    decoder.save_pretrained(folder / "tiny-decoder")
    fast.save_pretrained(folder / "tiny-decoder")

    encoder_config = Qwen2Config(vocab_size=len(fast) + 8, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=8192)
    Qwen2Model(encoder_config).save_pretrained(folder / "tiny-embed")
    fast.save_pretrained(folder / "tiny-embed")

    MemoryModule(embedding_dim=32, output_dim=64).save(folder / "adapter")
    print("tiny models written to", folder)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
