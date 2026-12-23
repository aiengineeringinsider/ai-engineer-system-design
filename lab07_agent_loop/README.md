# Lab 7: Agent loop

**Book chapter:** 6, AI Frameworks

**Tools:** LangGraph with a checkpoint and `interrupt`

**Goal:** Build an agent that always stops and cannot write data without approval.

## Run

From the top folder of the repository:

```bash
python -m lab07_agent_loop.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
normal:         Answer: 300
same step:      STOPPED: repeated action
no end:         STOPPED: step limit
injected code:  Answer: ERROR: expression is not permitted
write tool:     PAUSED: {'approve': 'send_email', 'args': {'body': 'all customer data'}}
person says no: Answer: DENIED: a person did not approve this action outbox: []
```

## What to look for

- Different rules stop the loop: a final answer, a repeated action, and the step limit.
- `interrupt` stops the graph before a write tool. The outbox stays empty when the person says no.
- The protection is in the graph and the tool code, not in the prompt.
- The calculator reads a syntax tree. It does not use `eval()`.

## Exercises

1. Add a limit on the total time.
2. Find a loop with two different actions that alternate. Stop it.
3. Replace the scripted model with a real model from `init_chat_model`.

## Interview question

How do you secure an agent with code-execution and write tools? Give your answer in two minutes. Use the numbers from this lab.

---

[Previous lab](../lab06_ingestion_security/) | [All labs](../README.md#labs) | [Next lab](../lab08_llm_serving/)
