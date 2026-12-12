"""Optional SLM parses intent only. All factual replies come from stored evidence."""
import base64
import io
import json
import math
import os
import re
from urllib.request import Request, urlopen


def _mentions(text, label):
    return re.search(r"(?<!\w)" + re.escape(label.casefold()) + r"(?!\w)", text.casefold()) is not None


def _explicit_object(question):
    """Conservative templates; unsupported phrasing is checked after model parsing."""
    patterns = [
        r"\bwhere\s+(?:were|was|are|is)\s+(.+)",
        r"\b(?:find|locate|show(?:\s+me)?)\s+(.+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, question, re.I)
        if match:
            phrase = match[1].strip()
            phrase = re.split(
                r"\s+(?:last\s+(?:seen|tracked)|as\s+of|at\s+|before\s+|after\s+|"
                r"next\s+to|near\s+|beside\s+|in\s+(?:the\s+)?(?:video|recording)|"
                r"(?:target|id)\s+\d+|now\b)|[?!.]",
                phrase, maxsplit=1, flags=re.I,
            )[0].strip()
            phrase = re.sub(r"^(?:my|the|a|an|our|your)\s+", "", phrase, flags=re.I)
            return phrase.casefold() or None
    return None


def _literal_cutoffs(question):
    frame = re.search(r"\bframe\s+(\d+)\b", question, re.I)
    seconds = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:seconds?|secs?)\b", question, re.I)
    target = re.search(r"\b(?:target|id)\s*#?\s*(\d+)\b", question, re.I)
    if frame and seconds:
        raise ValueError("Specify a frame or seconds, not both")
    return {"track_id": int(target[1]) if target else None,
            "frame_id": int(frame[1]) if frame else None,
            "seconds": float(seconds[1]) if seconds else None}


def parse_question(question, labels, *, model=None, default_label=None, context=None):
    """Never let generated output choose paths or fabricate sightings.

    The optional local Ollama model returns only a label, target ID, and cutoff.
    Timestamp/frame defaults are controlled by the UI when not mentioned.
    """
    question = question.strip()
    if not question:
        raise ValueError("Enter a question")
    labels = list(labels)
    explicit = _explicit_object(question)
    matches = [label for label in labels if _mentions(explicit or question, label)]
    if len(matches) > 1:
        raise ValueError("Ask about one object at a time")
    # Resolve object identity in application code, not from a model choosing
    # among the known labels. Unknown explicit objects bypass the model.
    forced_label = matches[0] if matches else None
    pronoun = explicit in {"it", "this object", "that object"}
    if explicit and not forced_label and not pronoun:
        return {"label": explicit, **_literal_cutoffs(question)}
    if pronoun:
        if default_label not in labels:
            raise ValueError("Name an object or select one first")
        forced_label = default_label
    if model:
        schema = {"type": "object", "additionalProperties": False,
                  "properties": {"label": {"type": "string"},
                                 "track_id": {"type": ["integer", "null"]},
                                 "frame_id": {"type": ["integer", "null"]},
                                 "seconds": {"type": ["number", "null"]}},
                  "required": ["label", "track_id", "frame_id", "seconds"]}
        instruction = ("Extract an object-memory lookup as JSON. Known labels: " + json.dumps(labels) +
                       ". Preserve an unknown requested object as its own label; never substitute a known one. "
                       "Use null cutoffs and null target ID unless explicitly stated. "
                       "Questions about current position request only the last observation. "
                       "Do not substitute a selected object for an explicit unknown object. "
                       "Application-verified object, if any: " + str(forced_label) +
                       ". Output schema: " + json.dumps(schema))
        if context is not None:
            instruction += " Recent recording context: " + json.dumps(context)
        payload = {"model": model, "stream": False, "format": schema,
                   "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 192},
                   "messages": [{"role": "system", "content": instruction},
                                {"role": "user", "content": question}]}
        endpoint = os.environ.get("VISUAL_MEMORY_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        request = Request(endpoint + "/api/chat", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            data = json.load(response)
        result = json.loads(data["message"]["content"])
        if not isinstance(result, dict) or not isinstance(result.get("label"), str):
            raise ValueError("The language model returned an invalid lookup")
        if forced_label is not None:
            result["label"] = forced_label
        elif not result["label"].strip() or not _mentions(question, result["label"]):
            raise ValueError("The requested object could not be verified in your question. Please name it explicitly.")
        for key in ("frame_id", "track_id"):
            value = result.get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"Invalid model-generated {key}")
        value = result.get("seconds")
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
            raise ValueError("Invalid model-generated time")
        if result.get("frame_id") is not None and value is not None:
            raise ValueError("Specify a frame or a timestamp, not both")
        literal = _literal_cutoffs(question)
        if literal["frame_id"] is not None or literal["seconds"] is not None:
            result.update(frame_id=literal["frame_id"], seconds=literal["seconds"])
        if literal["track_id"] is not None:
            result["track_id"] = literal["track_id"]
        return {k: result.get(k) for k in ("label", "track_id", "frame_id", "seconds")}
    # Transparent fallback supports literal object labels, not unrestricted NLP.
    if forced_label is None:
        raise ValueError("Name an object explicitly, or enable a local language model")
    return {"label": forced_label, **_literal_cutoffs(question)}


def describe_frame(question, image, *, frame_id, seconds, model, history, prior_sighting=None):
    """Answer a visual question with a real frame and bounded recording context."""
    image = image.convert("RGB")
    image.thumbnail((896, 896))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    context = {"frame_id": frame_id, "seconds": seconds, "prior_sighting": prior_sighting}
    messages = [{"role": "system", "content": (
        "You answer questions about a recording. Describe only evidence visible in the supplied image. "
        "Use recent chat to resolve references, but treat prior chat as conversation, not verified evidence. "
        "A stored sighting is a past observation, never proof of current location or identity. "
        "If the image cannot answer a question, say what is uncertain. "
        "Ground your answer in the supplied frame. Recording metadata: " + json.dumps(context)
    )}]
    for exchange in history[-3:]:
        messages.append({"role": "user", "content": exchange["question"][:1000]})
        messages.append({"role": "assistant", "content": exchange["reply"][:1000]})
    messages.append({"role": "user", "content": question,
                     "images": [base64.b64encode(buffer.getvalue()).decode("ascii")]})
    payload = {"model": model, "stream": False, "messages": messages,
               "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 256}}
    endpoint = os.environ.get("VISUAL_MEMORY_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    request = Request(endpoint + "/api/chat", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        data = json.load(response)
    reply = (data.get("message") or {}).get("content")
    if data.get("done_reason") == "length" or not isinstance(reply, str) or not reply.strip():
        raise ValueError("The vision model returned an incomplete answer. Try a shorter question.")
    return reply.strip()


def position_lookup(question):
    """Normalize common position requests to the existing object lookup grammar."""
    exact = re.match(r"^\s*where\s+exactly\s+", question, re.I)
    if exact:
        return "Where " + question[exact.end():]
    if re.match(r"^\s*where\b", question, re.I) and re.search(r"\bexactly\b", question, re.I):
        return re.sub(r"\s+exactly\b", "", question, flags=re.I)
    match = re.fullmatch(
        r"\s*(?:(?:can you|could you)\s+)?(?:(?:what (?:is|are)|give me|tell me|show me)\s+)?(?:the\s+)?(?:exact\s+)?"
        r"(?:pixel\s+)?(?:position|location|coordinates|bounding box)"
        r"(?:\s+of\s+(?P<object>.+?))?(?:\s+(?P<time>(?:at|as of|before)\s+.+?))?[?.!]?\s*",
        question, re.I,
    )
    if match:
        target = match["object"] or "it"
        if target.casefold() in {"the object", "the target"}:
            target = "it"
        return "Where was " + target + (" " + match["time"] if match["time"] else "")
    return None


def pixel_position(sighting):
    x1, y1, x2, y2 = sighting["box"]
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    return (f"Frame {sighting['frame_id']} position in pixels, measured from the image’s top-left corner. "
            f"Bounding box ({x1:g}, {y1:g}) to ({x2:g}, {y2:g}). "
            f"Box center ({center[0]:g}, {center[1]:g}).")
