"""Concept 13: the same data with REST, RPC, and GraphQL."""
import json

RUN = {"id": 7, "model": "small", "score": 0.91, "cost": 1.2,
       "answers": [{"id": i, "text": "x" * 200, "correct": i % 5 != 0} for i in range(50)]}


def rest(path):                                  # an address for each thing
    return RUN if path == "/runs/7" else {"error": 404}


def rpc(method, **params):                       # a function for each action
    methods = {"compare_runs": lambda a, b: {"better": max(a, b), "difference": 0.03}}
    return methods[method](**params)


def graphql(fields, data=RUN):                   # the client selects the fields
    pick = lambda d, f: {k: ([pick(x, s) for x in d[k]] if s else d[k]) for k, s in f.items()}
    return pick(data, fields)


def main():
    size = lambda x: len(json.dumps(x))
    print("REST    GET /runs/7              ", size(rest("/runs/7")), "bytes")
    wanted = {"score": None, "answers": {"correct": None}}
    print("GraphQL {score answers{correct}} ", size(graphql(wanted)), "bytes")
    print("RPC     compare_runs(6, 7)       ", rpc("compare_runs", a=6, b=7))
    assert size(graphql({"score": None})) < 20


if __name__ == "__main__":
    main()
