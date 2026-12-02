"""A batch-one streaming keyword decoder for the chunk-16 Zipformer graphs."""
from dataclasses import dataclass
from itertools import islice

import numpy as np


@dataclass
class Hypothesis:
    score: float
    context: tuple = ()
    probabilities: tuple = ()
    blanks: int = 0


def keywords_from_file(tokens_path, keywords_path):
    tokens = {token: int(index) for token, index in
              (line.rsplit(maxsplit=1) for line in tokens_path.read_text().splitlines() if line.strip())}
    keywords = {}
    for line in keywords_path.read_text().splitlines():
        if line.strip():
            phrase, _, label = line.partition("@")
            ids = tuple(tokens[word] for word in phrase.split())
            keywords[ids] = label.strip() or phrase.strip()
    return keywords, tokens.get("<unk>")


def _candidates(history, hypothesis, logits, beam):
    normalized = logits - logits.max()
    logprob = normalized - np.log(np.exp(normalized).sum())
    return [(hypothesis.score + float(logprob[token]), history, hypothesis,
             int(token), float(np.exp(logprob[token])))
            for token in np.argsort(-logprob, kind="stable")[:beam]]


def detect(run, shapes, frames, keywords, unknown, beam=4, threshold=0.25, joiner_batch=1):
    """Run a fixed-batch prefix beam; batch HTP joiner calls when requested."""
    states = {name: np.zeros(shape, dtype=np.int64 if name == "processed_lens" else np.float32)
              for name, shape in shapes.items() if name != "x"}
    prefixes = {()}
    for word in keywords:
        for length in range(1, len(word) + 1):
            prefixes.add(word[:length])
    maximum_depth = max(map(len, prefixes))
    initial = (-1, 0)
    active = {initial: Hypothesis(0)}
    projected = {}
    results = []
    for offset in range(0, len(frames) - 44, 32):
        out = run("encoder", {"x": frames[None, offset:offset + 45], **states})
        states = {name: out[f"new_{name}"] for name in states}
        for frame in out["encoder_out"][0]:
            items = list(active.items())
            decoders = []
            for history, _ in items:
                decoder_input = history[-2:]
                if decoder_input not in projected:
                    projected[decoder_input] = run("decoder", {
                        "y": np.asarray([decoder_input], dtype=np.int64)})["decoder_out"]
                decoders.append(projected[decoder_input])
            options = []
            if joiner_batch == 1:
                for (history, hypothesis), decoder in zip(items, decoders, strict=True):
                    logits = run("joiner", {"encoder_out": frame[None], "decoder_out": decoder})["logit"][0]
                    options.extend(_candidates(history, hypothesis, logits, beam))
            else:
                for start in range(0, len(items), joiner_batch):
                    chunk = items[start:start + joiner_batch]
                    chunk_decoders = decoders[start:start + joiner_batch]
                    # The Context has a fixed batch. Padded rows are discarded.
                    encoder_batch = np.repeat(frame[None], joiner_batch, axis=0)
                    decoder_batch = np.concatenate(
                        chunk_decoders + [chunk_decoders[-1]] * (joiner_batch - len(chunk)), axis=0)
                    logits_batch = run("joiner", {"encoder_out": encoder_batch,
                                                  "decoder_out": decoder_batch})["logit"]
                    for index, (history, hypothesis) in enumerate(chunk):
                        options.extend(_candidates(history, hypothesis, logits_batch[index], beam))
            active = {}
            for score, history, old, token, probability in islice(sorted(options, key=lambda x: -x[0]), beam):
                if token != 0 and token != unknown:
                    extended = old.context + (token,)
                    context = next((extended[-n:] for n in range(min(len(extended), maximum_depth), 0, -1)
                                    if extended[-n:] in prefixes), ())
                    history = (history + (token,)) if context else initial
                    probabilities = (old.probabilities + (probability,))[-len(context):] if context else ()
                    candidate = Hypothesis(score + len(context) - len(old.context), context, probabilities, 0)
                else:
                    candidate = Hypothesis(score, old.context, old.probabilities, old.blanks + 1)
                if previous := active.get(history):
                    winner = max((previous, candidate), key=lambda h: h.score)
                    candidate = Hypothesis(float(np.logaddexp(previous.score, candidate.score)),
                                           winner.context, winner.probabilities, winner.blanks)
                active[history] = candidate
            best = max(active.values(), key=lambda h: h.score)
            if best.context in keywords and best.blanks >= 2 and np.mean(best.probabilities) >= threshold:
                results.append(keywords[best.context])
                active = {initial: Hypothesis(0)}
    return results


def htp_feed(graph, inputs):
    if graph == "decoder":
        return {"y": (inputs["y"] + 1).astype(np.int32)}
    if graph != "encoder":
        return inputs
    feed = {name: value for name, value in inputs.items() if name != "processed_lens"}
    processed = int(inputs["processed_lens"].item())
    pad = np.r_[processed <= np.arange(63, -1, -1), np.zeros(16, dtype=bool)]
    for step in (1, 2, 4, 8):
        mask = pad[None, None, ::step]
        width = mask.shape[-1]
        feed[f"keep_{width}"] = (~mask).astype(np.float32)
        feed[f"bias_{width}"] = -1000 * mask.astype(np.float32)
    return feed


def htp_outputs(graph, inputs, outputs):
    if graph == "encoder":
        return {**outputs, "new_processed_lens": inputs["processed_lens"] + 16}
    return outputs
