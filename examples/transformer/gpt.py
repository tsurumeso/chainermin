import numpy as np
from layers import DecoderBlock

import chainermin
import chainermin.functions as F
import chainermin.links as L
from chainermin import initializers


class GPT(chainermin.Chain):
    """GPT-style autoregressive language model."""

    def __init__(self, vocab_size, context_length, num_layers, num_heads, embd_size):
        super().__init__()
        self.tok_embd = L.EmbedID(vocab_size, embd_size, initialW=initializers.Normal(0.02))
        for idx in range(num_layers):
            layer_name = f"block_{idx}"
            layer = DecoderBlock(num_heads, embd_size)
            setattr(self, layer_name, layer)
        self.ln = L.LayerNormalization(embd_size)

        self.num_layers = num_layers
        self.context_length = context_length

    def __call__(self, x):
        # トークン埋め込み (位置情報は各ブロックの RoPE で付与)
        x = self.tok_embd(x)

        # 埋め込み後のドロップアウト
        x = F.dropout(x, ratio=0.1)

        # デコーダブロックを積層
        for idx in range(self.num_layers):
            block = getattr(self, f"block_{idx}")
            x = block(x)

        x = self.ln(x, n_batch_axes=2)
        return F.linear(x, self.tok_embd.W, n_batch_axes=2)

    def _sample_next_token(
        self,
        logits,
        generated_tokens,
        temperature=1.0,
        top_k=10,
        top_p=1.0,
        repetition_penalty=1.0,
        repeat_last_n=64,
    ):
        """Sample a single token ID from a logit array."""
        next_token_logits = logits.astype(np.float32, copy=True).reshape(1, -1)

        # Repetition Penalty の適用 (直近 repeat_last_n トークンの Logit を減衰; <=0 のときは無効/全体)
        if repetition_penalty != 1.0 and repeat_last_n != 0 and generated_tokens.shape[1] > 0:
            penalty_window = (
                generated_tokens[:, -repeat_last_n:]
                if (repeat_last_n is not None and repeat_last_n > 0)
                else generated_tokens
            )
            seen_tokens = self.xp.unique(penalty_window)
            seen_logits = next_token_logits[:, seen_tokens]
            next_token_logits[:, seen_tokens] = self.xp.where(
                seen_logits < 0,
                seen_logits * repetition_penalty,
                seen_logits / repetition_penalty,
            )

        if temperature <= 0.0:
            next_token_id = self.xp.argmax(next_token_logits, axis=-1)
        else:
            # Temperature スケーリング
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature

            # Top-K サンプリング
            if top_k is not None and top_k > 0:
                k = min(top_k, next_token_logits.shape[-1])
                indices_to_remove = (
                    next_token_logits < self.xp.sort(next_token_logits, axis=-1)[:, -k:][:, 0:1]
                )
                next_token_logits[indices_to_remove] = -np.inf

            # Top-P (Nucleus) サンプリング
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_indices = self.xp.argsort(-next_token_logits, axis=-1)
                sorted_logits = self.xp.take_along_axis(next_token_logits, sorted_indices, axis=-1)
                sorted_probs = F.softmax(sorted_logits, axis=-1).data
                cumulative_probs = self.xp.cumsum(sorted_probs, axis=-1)
                sorted_indices_to_remove = (cumulative_probs - sorted_probs) >= top_p
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = self.xp.zeros_like(sorted_indices_to_remove)
                self.xp.put_along_axis(
                    indices_to_remove, sorted_indices, sorted_indices_to_remove, axis=-1
                )
                next_token_logits[indices_to_remove] = -np.inf

            probs = F.softmax(next_token_logits, axis=-1).data[0].astype(np.float64)
            probs = probs / self.xp.sum(probs)
            next_token_id = self.xp.random.choice(len(probs), size=1, p=probs)

        return next_token_id.reshape(1, 1).astype(np.int32)

    def generate_stream(
        self,
        start_tokens,
        max_new_tokens=1,
        temperature=1.0,
        top_k=10,
        top_p=1.0,
        repetition_penalty=1.0,
        repeat_last_n=64,
    ):
        """Yield newly generated token IDs one by one."""
        if max_new_tokens <= 0:
            return

        # (1, T) の形状に変換
        curr_x = self.xp.array(start_tokens, dtype=np.int32)[None, :]

        with chainermin.inference_mode():
            for _ in range(max_new_tokens):
                # context_length を超えないように末尾をクロップ
                x_crop = curr_x[:, -self.context_length :]
                logits = self(x_crop)

                # 最後のステップの Logits から次トークンをサンプリング
                next_token = self._sample_next_token(
                    logits.data[:, -1, :],
                    x_crop,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    repeat_last_n=repeat_last_n,
                )
                # 次ステップの順伝播でメモリプールが再結合できるよう即座に解放
                del logits
                curr_x = self.xp.concatenate([curr_x, next_token], axis=1)
                yield int(chainermin.backend.to_cpu(next_token)[0, 0])

    def generate(
        self,
        start_tokens,
        max_new_tokens=1,
        temperature=1.0,
        top_k=10,
        top_p=1.0,
        repetition_penalty=1.0,
        repeat_last_n=64,
    ):
        """Generate token continuations and return the full 1-D token array."""
        all_tokens = [int(t) for t in chainermin.backend.to_cpu(start_tokens)]
        all_tokens.extend(
            self.generate_stream(
                start_tokens=all_tokens,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                repeat_last_n=repeat_last_n,
            )
        )
        return self.xp.asarray(all_tokens, dtype=np.int32)
