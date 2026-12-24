"""CUDA-graph batch generation adapted from Fish Speech v1.5.0.

Copyright (c) 2024 Fish Audio. Licensed under Apache-2.0.
"""

from __future__ import annotations

from typing import Any

import torch

from .fish import MAX_TOKENS


class FishGraph:
    """Fixed-width, paired-RNG CUDA graph for Fish Speech autoregression."""

    width = 16
    max_prompt = 128
    window = 192

    def __init__(self, model: Any, generator: Any) -> None:
        self.model = model
        self.generator = generator
        self.limit: int = model.max_seq_len
        self.views: list[tuple[Any, torch.Tensor, torch.Tensor]] = []
        for layer in model.layers:
            cache = layer.attention.kv_cache
            self.views.append((cache, cache.k_cache, cache.v_cache))
        self.end: int = model.tokenizer.get_token_id("<|im_end|>")
        self.codebooks: int = model.config.num_codebooks
        self.system = generator.Conversation(
            messages=[
                generator.Message(
                    role="system",
                    parts=[generator.TextPart(text="Speak out the provided text.")],
                    cal_loss=False,
                )
            ]
        ).encode_for_inference(tokenizer=model.tokenizer, num_codebooks=self.codebooks)
        self.codebook_positions = torch.arange(self.codebooks, device="cuda").split(1)
        semantic_ids = torch.tensor(model.semantic_token_ids, device="cuda")
        semantic_lookup = torch.zeros(model.embeddings.num_embeddings, dtype=torch.bool, device="cuda")
        semantic_lookup[semantic_ids] = True
        offset: torch.Tensor | int = (
            torch.arange(self.codebooks, device="cuda")[None, :, None] * model.config.codebook_size
            if model.config.share_codebook_embeddings
            else 0
        )

        def embed(inputs: torch.Tensor, share_codebook_embeddings: bool) -> torch.Tensor:
            del share_codebook_embeddings
            code_vectors = model.codebook_embeddings(inputs[:, 1:] + offset).sum(1)
            return model.embeddings(inputs[:, 0]) + code_vectors.masked_fill(
                ~semantic_lookup[inputs[:, 0].long()].unsqueeze(-1), 0
            )

        model.embed = embed
        self.rng = [torch.Generator(device="cuda") for _ in range(self.width)]
        self.temperature = torch.tensor(0.6, device="cuda")
        self.top_p = torch.tensor(0.9, device="cuda")
        self.repetition_penalty = torch.tensor(1.2, device="cuda")
        self.current = torch.zeros((self.width, self.codebooks + 1, 1), device="cuda", dtype=torch.int)
        self.position = torch.zeros(1, device="cuda", dtype=torch.int)
        self.history = self.current.expand(-1, -1, 16).clone()
        self.graph: torch.cuda.CUDAGraph | None = None

    def encode(self, text: str) -> torch.Tensor:
        """Encode a text prompt on CPU, ready for caller-side grouping."""
        tokens = self.generator.encode_tokens(self.model.tokenizer, text, device="cpu", num_codebooks=self.codebooks)
        return torch.cat((self.system, tokens), dim=1)

    def _sample(self, logits: torch.Tensor, history: torch.Tensor | None) -> torch.Tensor:
        values = logits[:, -1]
        if history is not None:
            history = history.long()
            prior = values.gather(-1, history)
            values.scatter_(
                -1,
                history,
                torch.where(
                    prior < 0,
                    prior * self.repetition_penalty,
                    prior / self.repetition_penalty,
                ),
            )
        sorted_values, indices = values.sort(descending=True)
        remove = sorted_values.softmax(-1).cumsum(-1) > self.top_p
        remove[:, 0] = False
        probabilities = (
            values.masked_fill(remove.scatter(-1, indices, remove), -torch.inf) / self.temperature
        ).softmax(-1)
        noise = torch.empty_like(probabilities)
        for row, rng in zip(noise.unbind(), self.rng):
            row.exponential_(generator=rng)
        return (probabilities / noise).argmax(-1, keepdim=True).int()

    def _step(self, inputs: torch.Tensor, position: torch.Tensor, history: torch.Tensor | None = None) -> torch.Tensor:
        model = self.model
        result = model.forward_generate(inputs, position)
        token = self._sample(result.logits, None if history is None else history[:, 0])
        codes = [token]
        hidden = result.hidden_states
        for index, code_position in enumerate(self.codebook_positions):
            mask = model.causal_mask[None, None, code_position, : self.codebooks]
            frequencies = model.fast_freqs_cis[code_position]
            for layer in model.fast_layers:
                hidden = layer(hidden, frequencies, mask, input_pos=code_position)
            code = (
                (token - model.tokenizer.semantic_begin_id).clamp_min(0)
                if index == 0
                else self._sample(
                    model.fast_output(model.fast_norm(hidden)),
                    None if history is None else history[:, index + 1],
                )
            )
            codes.append(code)
            if index + 1 < self.codebooks:
                hidden = model.fast_embeddings(code)
        return torch.stack(codes, dim=1)

    def _advance(self) -> None:
        self.current.copy_(self._step(self.current, self.position, self.history))
        self.position.add_(1)
        self.history.copy_(torch.cat((self.history[:, :, 1:], self.current), dim=2))

    def _capture(self) -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._advance()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        for rng in self.rng:
            graph.register_generator_state(rng)
        with torch.cuda.graph(graph, stream=stream):
            self._advance()
        self.graph = graph

    def _resize(self, size: int) -> None:
        self.model.max_seq_len = size
        for cache, key, value in self.views:
            cache.k_cache = key[:, :, :size]
            cache.v_cache = value[:, :, :size]

    def generate(
        self,
        prompts: list[torch.Tensor],
        seeds: list[int],
        temperature: float,
        top_p: float,
        repetition_penalty: float,
    ) -> list[torch.Tensor]:
        """Generate codebooks in order for one equal-length prompt group."""
        prompt_length = prompts[0].size(1)
        # The captured graph uses short views into the same backing KV storage.
        if self.model.max_seq_len != self.window:
            self._resize(self.window)
        if self.graph is None:
            self._capture()
        assert self.graph is not None
        self.temperature.fill_(temperature)
        self.top_p.fill_(top_p)
        self.repetition_penalty.fill_(repetition_penalty)
        padded = prompts + [prompts[-1]] * (self.width - len(prompts))
        inputs = torch.stack(padded).to(device="cuda")
        count = len(prompts)
        for rng, seed in zip(self.rng, seeds + [seeds[-1]] * (self.width - count)):
            rng.manual_seed(seed)
        self.current.copy_(self._step(inputs, torch.arange(prompt_length, device="cuda")))
        self.history.zero_()
        self.position.fill_(prompt_length)
        lengths = [0] * count
        output = torch.empty(
            (self.width, self.codebooks, MAX_TOKENS - 1),
            dtype=torch.int,
            device="cuda",
        )
        for index in range(MAX_TOKENS - 1):
            if index + prompt_length < self.window:
                self.graph.replay()
            else:
                if index + prompt_length == self.window:
                    self._resize(self.limit)
                self._advance()
            output[:, :, index].copy_(self.current[:, 1:, 0])
            end_ids = self.current[:, 0, 0].tolist()
            for row in range(count):
                if end_ids[row] == self.end and lengths[row] == 0:
                    lengths[row] = index + 1
            if all(lengths):
                break
        return [output[row, :, :length].long().contiguous() for row, length in enumerate(lengths)]
