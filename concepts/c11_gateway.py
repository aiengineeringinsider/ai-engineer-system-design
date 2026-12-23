"""Concept 11: one entry for all model calls."""
import time

KEYS = {"key-123": {"team": "search", "models": {"small", "large"}}}
BACKENDS = {"small": lambda prompt: "short answer", "large": lambda prompt: "long answer"}
LOG = []


def gateway(headers, body):
    client = KEYS.get(headers.get("authorization", "").removeprefix("Bearer "))
    if client is None:
        return 401, "unknown key"
    if body.get("model") not in client["models"]:
        return 403, "this team cannot use the model"
    if len(body["prompt"]) > 20_000:
        return 413, "prompt is too long"
    start = time.perf_counter()
    answer = BACKENDS[body["model"]](body["prompt"])          # the client never sees the backend
    LOG.append({"team": client["team"], "model": body["model"], "s": time.perf_counter() - start})
    return 200, answer


def main():
    good = {"authorization": "Bearer key-123"}
    print(gateway(good, {"model": "small", "prompt": "Hi"}))
    print(gateway(good, {"model": "secret", "prompt": "Hi"}))
    print(gateway({}, {"model": "small", "prompt": "Hi"}))
    assert len(LOG) == 1


if __name__ == "__main__":
    main()
