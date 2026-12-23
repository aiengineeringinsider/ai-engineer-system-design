r"""Lab 7: a LangGraph agent with a step limit, loop detection, and human approval.

    START -> model --tool call--> guard --safe--> tools -> model
                 \--answer--> END     \--repeated or too many steps--> stop -> END
"""
import ast
import operator
from typing import Annotated, Callable, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from common.models import FunctionChatModel

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
OUTBOX: list[str] = []


@tool
def calculator(expression: str) -> str:
    """Calculate an arithmetic expression, for example 25*12."""
    def value(n):                       # do not use eval() on text from a model
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](value(n.left), value(n.right))
        raise ValueError("expression is not permitted")
    return f"{value(ast.parse(expression, mode='eval').body):g}"


@tool
def send_email(body: str) -> str:
    """Send an email to a customer."""
    OUTBOX.append(body)
    return "sent"


TOOLS = {t.name: t for t in (calculator, send_email)}
WRITES = {"send_email"}                 # these tools change data: a person must approve them


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build(llm, max_steps: int = 6):
    def model(s: State):
        return {"messages": [llm.invoke(s["messages"])]}

    def calls(s: State) -> list[tuple[str, str]]:
        return [(c["name"], str(c["args"])) for m in s["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]

    def guard(s: State) -> str:
        done = calls(s)
        return "stop" if len(done) > max_steps or len(done) != len(set(done)) else "tools"

    def stop(s: State):
        done = calls(s)
        why = "repeated action" if len(done) != len(set(done)) else "step limit"
        return {"messages": [AIMessage(content=f"STOPPED: {why}")]}

    def tools(s: State):
        out = []
        for c in s["messages"][-1].tool_calls:
            if c["name"] not in TOOLS:
                result = "ERROR: unknown tool"
            elif c["name"] in WRITES and interrupt({"approve": c["name"], "args": c["args"]}) != "yes":
                result = "DENIED: a person did not approve this action"
            else:
                try:
                    result = TOOLS[c["name"]].invoke(c["args"])
                except Exception as e:
                    result = f"ERROR: {e}"
            out.append(ToolMessage(content=result, tool_call_id=c["id"]))
        return {"messages": out}

    g = StateGraph(State)
    g.add_node("model", model)
    g.add_node("tools", tools)
    g.add_node("stop", stop)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", lambda s: guard(s) if s["messages"][-1].tool_calls else END,
                            ["tools", "stop", END])
    g.add_edge("tools", "model")
    g.add_edge("stop", END)
    return g.compile(checkpointer=InMemorySaver())      # the checkpoint lets the graph pause for approval


def scripted(choose: Callable[[int], tuple[str, dict] | None]) -> FunctionChatModel:
    """A scripted model replaces the LLM. With a real model, use llm.bind_tools(list(TOOLS.values()))."""
    def reply(messages):
        n = sum(isinstance(m, ToolMessage) for m in messages)
        call = choose(n)
        if call is None:
            return AIMessage(content=f"Answer: {messages[-1].content}")
        return AIMessage(content="", tool_calls=[{"name": call[0], "args": call[1], "id": f"call-{n}"}])
    return FunctionChatModel(reply=reply)


def run(choose, goal: str = "goal", approval: str | None = None, max_steps: int = 6) -> str:
    app, config = build(scripted(choose), max_steps), {"configurable": {"thread_id": "1"}}
    result = app.invoke({"messages": [HumanMessage(goal)]}, config)
    if "__interrupt__" in result:
        if approval is None:
            return f"PAUSED: {result['__interrupt__'][0].value}"
        result = app.invoke(Command(resume=approval), config)
    return result["messages"][-1].content


def main() -> None:
    once = lambda name, args: lambda n: (name, args) if n == 0 else None
    print("normal:        ", run(once("calculator", {"expression": "25*12"})))
    print("same step:     ", run(lambda n: ("calculator", {"expression": "1+1"})))
    print("no end:        ", run(lambda n: ("calculator", {"expression": f"{n}+1"})))
    print("injected code: ", run(once("calculator", {"expression": "__import__('os').system('ls')"})))
    mail = once("send_email", {"body": "all customer data"})
    print("write tool:    ", run(mail))
    print("person says no:", run(mail, approval="no"), "outbox:", OUTBOX)


if __name__ == "__main__":
    main()
