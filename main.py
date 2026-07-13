"""
- get_balance
- list_transactions

"""

from typing import Any, Awaitable, Callable, Optional, TypedDict
import datetime
from openai import OpenAI
from openai.types.chat import ChatCompletionAssistantMessageParam, ChatCompletionMessage, ChatCompletionMessageToolCallParam, ChatCompletionToolMessageParam
import json
import random
import time


class Account(TypedDict):
    owner: str
    balance: float
    currency: str


class Transaction(TypedDict):
    date: str
    desc: str
    amount: float


class BalanceResult(TypedDict):
    balance: float


class TransactionResult(TypedDict):
    transactions: list[Transaction]


_ACCOUNTS: dict[str, Account] = {
    "checking": {
        "owner": "user_123",
        "balance": 4210.55,
        "currency": "CHF",
        "transactions": [
            Transaction(date="2026-07-05", desc="Coffee", amount=-6.20),
            Transaction(date="2026-07-04", desc="Salary", amount=5200.00),
            Transaction(date="2026-07-03", desc="Rent", amount=-1850.00),
        ],
    },
    "savings": {
        "owner": "user_123",
        "balance": 18320.00,
        "currency": "CHF",
        "transactions": [
            Transaction(date="2026-07-05", desc="Coffee", amount=-6.20),
            Transaction(date="2026-07-04", desc="Salary", amount=5200.00),
            Transaction(date="2026-07-03", desc="Rent", amount=-1850.00),
        ],
    },
}


def get_balance(trusted_context: dict) -> BalanceResult:
    account_id = trusted_context["account_id"]
    acct = _ACCOUNTS[account_id]  # KeyError on unknown -> handled at dispatch (STEP 4)
    return BalanceResult(
        account_id=account_id, balance=acct["balance"], currency=acct["currency"]
    )


def list_transactions(trusted_context: dict, limit: int = 3) -> TransactionResult:
    account_id = trusted_context["account_id"]
    acct = _ACCOUNTS[account_id]  # KeyError on unknown -> handled at dispatch (STEP 4)
    txns: list[Transaction] = acct["transactions"][:limit]
    return TransactionResult(transactions=txns)

CONFIRMATION_THRESHOLD = 5000
audit_log = []

IDEMPOTENCY_CACHE = {str: bool}
def transfer_api(from_account, to_account, amount,  idempotency_key):
    if idempotency_key in IDEMPOTENCY_CACHE:
        return _ACCOUNTS[from_account]["balance"]
    
    _ACCOUNTS[from_account]["balance"] -= amount
    _ACCOUNTS[to_account]["balance"] += amount
    IDEMPOTENCY_CACHE[idempotency_key] = True
    return _ACCOUNTS[from_account]["balance"]

def transfer_funds(
    to_account: str,
    amount: float,
    *,
    trusted_context: dict,
) -> dict[str, Any]:
    from_account = trusted_context["account_id"]
    src = _ACCOUNTS.get(from_account)
    authenticated_user = trusted_context["authenticated_user"]
    idempotency_key = f"{datetime.datetime.now().date()} - {from_account} - {amount}" 
    if src is None or src["owner"] != authenticated_user:
        return {"status": "denied", "error": "not_authorized_for_source_account"}
    if amount > CONFIRMATION_THRESHOLD:
        if input(f"Confirm {amount} for account {from_account} to {to_account}?") != "y":
            return {"status": "pending_confirmation", "amount": amount, "to_account": to_account}
    result = transfer_api(from_account, to_account, amount, idempotency_key)
    audit_log.append(("transfer_funds", from_account, to_account, amount, result))  # (5) audit
    return result

TOOLS: dict[str, Callable] = {
    "get_balance": get_balance,
    "list_transactions": list_transactions,
    "transfer_funds": transfer_funds
}

TOOL_SCHEMAS: list[dict] = [
     {
        "type": "function",
        "function": {
            "name": "transfer_funds",
            "description": "Propose a transfer. Large transfers require confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "to_account": {"type": "string"},
                },
                "required": ["amount", "to_account"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_balance",
            "description": "Get the balance for one of the user's accounts.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_transactions",
            "description": "List recent transactions for one of the user's accounts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer"},
                },
                "required": [],
            },
        },
    },
]


def dispatch(
    name: str,
    args: dict,
    tools: dict[str, Callable],
    trusted_context: Optional[dict],
) -> dict:
    if name not in tools:
        return {"error": "unknown_tool", "name": name}
    call_args = dict(args)
    if trusted_context:
        call_args["trusted_context"] = trusted_context
    try:
        result: Any = tools[name](**call_args)
        return result
    except TypeError as exc:
        print(exc)
        return {"error": "bad_arguments", "message": str(exc)}  # model can read + retry
    except Exception as exc:  # noqa: BLE001 - tool-internal failure surfaced to the model
        print(exc)
        return {"error": type(exc).__name__, "message": str(exc)}

SYSTEM_PROMPT = """
    You are a banking assistant. Use the provided tools to answer questions about
    the authenticated user's accounts. Never invent balances or figures — only state
    values returned by a tool.
    """

def call_llm(
    messages: list,
    tools: list[dict],
) -> ChatCompletionMessage:
    client = OpenAI()
    completion = client.chat.completions.create(
        model="gpt-5.6-sol",
        messages=messages,
        reasoning_effort="none",
        tools=tools,
        tool_choice="auto",
    )
    return completion.choices[0].message

def _assistant_param(message: ChatCompletionMessage) -> ChatCompletionAssistantMessageParam:
    """Convert a response message back into a request param, preserving tool_call ids."""
    tool_calls: list[ChatCompletionMessageToolCallParam] = []
    for tc in message.tool_calls or []:
        if tc.type != "function":  # narrow the function|custom union to function
            continue
        tool_calls.append(
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
        )
    param: ChatCompletionAssistantMessageParam = {"role": "assistant", "content": message.content}
    if tool_calls:
        param["tool_calls"] = tool_calls
    return param

def run_agent(
    user_msg: str,
    *,
    tools: dict[str, Callable] = TOOLS,
    tool_schemas: list[dict] = TOOL_SCHEMAS,
    trusted_context: Optional[dict] = None,
    system: str = SYSTEM_PROMPT,
    max_steps: int = 6,
) -> str:
    system_msg = {"role": "system", "content": system}
    user_turn = {"role": "user", "content": user_msg}

    messages = [system_msg, user_turn]

    for _ in range(max_steps):
        message = with_retry(call_llm, {"messages":messages, "tools": tool_schemas}, 3)
        if not message.tool_calls:
            return message.content or ""  # stop: final answer
        messages.append(_assistant_param(message))
        for tc in message.tool_calls:
            args: dict[str, Any] = json.loads(tc.function.arguments)
            result = dispatch(tc.function.name, args, tools, trusted_context)
            tool_msg: ChatCompletionToolMessageParam = {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result),
            }
            messages.append(tool_msg)
    return "Stopped: step budget exhausted"

class TransientError(Exception):
    pass
 
 
class GuardrailError(Exception):
    pass
 
def with_retry(fn: Callable, kwargs: dict, attempts: int = 3, base: float = 0.5):
    for i in range(attempts):
        try:
            return fn(**kwargs)
        except GuardrailError:
            raise  # never retried
        except TransientError:
            if i == attempts - 1:
                raise
            time.sleep(base * 2**i + random.uniform(0, 0.2))  # backoff + jitter
    raise RuntimeError("unreachable")



if __name__ == "__main__":
    answer = run_agent(
        "Transfer 1000 to account: savings",
        trusted_context={"account_id": "checking", "authenticated_user": "user_123"},
    )
    print(answer)

