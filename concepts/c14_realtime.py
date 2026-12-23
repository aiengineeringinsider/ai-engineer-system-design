"""Concept 14: stream tokens with SSE, and continue after a lost connection."""

TOKENS = ["RAG ", "adds ", "documents ", "to ", "the ", "prompt."]


def server(last_event_id=0, stop_after=None):
    """Write SSE events. Each one has a number, so the client can continue."""
    for i, token in enumerate(TOKENS, start=1):
        if i <= last_event_id:
            continue
        if stop_after is not None and i > stop_after:
            return                                        # the connection is lost
        yield f"id: {i}\ndata: {token}\n\n"
    yield "event: done\ndata: \n\n"


def read(stream, text="", last=0):
    done = False
    for event in stream:
        f = dict(line.split(": ", 1) for line in event.strip("\n").split("\n"))
        if f.get("event") == "done":
            done = True
        else:
            text, last = text + f["data"], int(f["id"])
    return text, last, done


def main():
    text, last, done = read(server(stop_after=3))
    print(f"lost after event {last}: {text!r}")
    text, last, done = read(server(last_event_id=last), text, last)
    print(f"complete: {text!r}")
    assert done and text == "".join(TOKENS)


if __name__ == "__main__":
    main()
