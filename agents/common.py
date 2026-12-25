"""Shared utilities used by all agents."""

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agents.state import TravelState
from tools.config import get_secret


def get_llm():
    """Create the configured Groq chat model.

    Returns ``(llm, error_message)``. When configuration is missing/invalid the
    LLM is ``None`` and ``error_message`` explains why.
    """
    api_key = get_secret("GROQ_API_KEY")
    model_name = get_secret("GROQ_MODEL") or "openai/gpt-oss-20b"

    if not api_key:
        return None, (
            "Missing GROQ_API_KEY. Add it to your .env file locally, or in "
            "Streamlit Cloud open your app -> Manage app -> Settings -> Secrets "
            'and add: GROQ_API_KEY = "gsk_..."'
        )
    if not api_key.startswith("gsk_"):
        return None, (
            "GROQ_API_KEY looks invalid. A Groq API key must start with 'gsk_'. "
            "Update the value in .env or Streamlit app Secrets."
        )

    try:
        from langchain_groq import ChatGroq
    except Exception as exc:
        return None, f"Could not initialize Groq client: {exc}"

    return ChatGroq(model=model_name, api_key=api_key), ""


def content_to_text(content: Any) -> str:
    """Normalize LangChain message content to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def parse_tool_args(raw_args: Any) -> dict[str, Any]:
    """Parse tool call arguments from provider-specific formats."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        raw_args = raw_args.strip()
        if not raw_args:
            return {}
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"query": raw_args}
    return {}


def run_tool_calling_agent(
    *,
    llm,
    system_prompt: str,
    user_prompt: str,
    tools: list,
    result_key: str,
    agent_name: str,
) -> dict[str, Any]:
    """Run a ReAct-style tool-calling loop for one agent.

    The LLM decides whether to call a tool and with which arguments. Tool
    results are fed back to the LLM so it can produce a final structured answer.
    """
    if llm is None:
        return {
            result_key: f"{agent_name} unavailable: LLM is not configured.",
            "messages": [AIMessage(content=f"[{agent_name}] Skipped (LLM not configured).")],
            "llm_calls": 0,
            "agent_trace": [{"agent": agent_name, "status": "skipped", "tool_called": False}],
        }

    llm_with_tools = llm.bind_tools(tools)
    tool_map = {tool.name: tool for tool in tools}
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

    llm_calls = 0
    tool_called = False
    tool_names: list[str] = []
    max_rounds = 4

    try:
        for _ in range(max_rounds):
            response = llm_with_tools.invoke(messages)
            llm_calls += 1
            messages.append(response)

            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                text = content_to_text(response.content) or f"No response produced by {agent_name}."
                return {
                    result_key: text,
                    "messages": [AIMessage(content=f"[{agent_name}] {text}")],
                    "llm_calls": llm_calls,
                    "agent_trace": [{
                        "agent": agent_name,
                        "status": "ok",
                        "tool_called": tool_called,
                        "tools": tool_names,
                    }],
                }

            for call in tool_calls:
                tool_called = True
                name = call.get("name", "")
                args = parse_tool_args(call.get("args", {}))
                tool_names.append(name)
                tool = tool_map.get(name)

                if tool is None:
                    tool_output = f"Requested tool '{name}' is not available."
                else:
                    try:
                        tool_output = tool.invoke(args)
                    except Exception as exc:
                        tool_output = f"Tool '{name}' failed: {exc}"

                messages.append(
                    ToolMessage(
                        content=str(tool_output),
                        tool_call_id=call.get("id", name or "tool_call"),
                        name=name or "unknown_tool",
                    )
                )

        # Safety net: force a final answer without tools.
        final = llm.invoke(
            messages
            + [HumanMessage(content="Provide the final answer now. Do not call tools.")]
        )
        llm_calls += 1
        text = content_to_text(final.content) or f"{agent_name} did not produce a final answer."
        return {
            result_key: text,
            "messages": [AIMessage(content=f"[{agent_name}] {text}")],
            "llm_calls": llm_calls,
            "agent_trace": [{
                "agent": agent_name,
                "status": "ok",
                "tool_called": tool_called,
                "tools": tool_names,
            }],
        }

    except Exception as exc:
        return {
            result_key: f"{agent_name} encountered an error: {exc}",
            "messages": [AIMessage(content=f"[{agent_name}] Error: {exc}")],
            "llm_calls": llm_calls,
            "agent_trace": [{
                "agent": agent_name,
                "status": "error",
                "tool_called": tool_called,
                "tools": tool_names,
                "error": str(exc),
            }],
        }


def run_llm_agent(
    *,
    llm,
    system_prompt: str,
    user_prompt: str,
    result_key: str,
    agent_name: str,
) -> dict[str, Any]:
    """Run an LLM-only agent (no tools)."""
    if llm is None:
        return {
            result_key: f"{agent_name} unavailable: LLM is not configured.",
            "messages": [AIMessage(content=f"[{agent_name}] Skipped (LLM not configured).")],
            "llm_calls": 0,
            "agent_trace": [{"agent": agent_name, "status": "skipped"}],
        }

    try:
        response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        text = content_to_text(response.content) or f"No response produced by {agent_name}."
        return {
            result_key: text,
            "messages": [AIMessage(content=f"[{agent_name}] {text}")],
            "llm_calls": 1,
            "agent_trace": [{"agent": agent_name, "status": "ok"}],
        }
    except Exception as exc:
        return {
            result_key: f"{agent_name} encountered an error: {exc}",
            "messages": [AIMessage(content=f"[{agent_name}] Error: {exc}")],
            "llm_calls": 1,
            "agent_trace": [{"agent": agent_name, "status": "error", "error": str(exc)}],
        }
