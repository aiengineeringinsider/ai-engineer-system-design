"""Local chat models, so that the labs operate without an API key.

To use a real model, replace the object with, for example:
    from langchain.chat_models import init_chat_model
    llm = init_chat_model("openai:<model name>")
"""
import re
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FunctionChatModel(BaseChatModel):
    """A chat model that gets its answer from a Python function."""

    reply: Callable[[list[BaseMessage]], AIMessage]

    @property
    def _llm_type(self) -> str:
        return "local-function"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.reply(messages))])


def extract(messages: list[BaseMessage]) -> AIMessage:
    """Return the first passage in <context>. This is an extractive answer, thus it is grounded."""
    m = re.search(r"<context>\s*(.*?)\s*</context>", messages[-1].text, re.S)
    first = m[1].split("\n\n")[0] if m else ""
    return AIMessage(content=first.split(". ", 1)[-1] or "NOT IN CONTEXT")


def extractive_model() -> FunctionChatModel:
    return FunctionChatModel(reply=extract)
