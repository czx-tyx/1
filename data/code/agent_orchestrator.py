"""Agent 编排示意代码：Function Calling 工具循环与自检。"""
TOOLS = ["search_documents", "search_tickets", "search_codebase"]
NO_ANSWER_THRESHOLD = 0.16
MAX_STEPS = 6


def decompose(question: str) -> list[str]:
    """把并列问题拆成子问题，单跳问题保持一步。"""
    parts = [p.strip() for p in question.split("；") if p.strip()]
    return parts or [question]


def self_check(question: str, evidence: list[dict]) -> bool:
    if not evidence:
        return False
    return evidence[0].get("score", 0.0) >= NO_ANSWER_THRESHOLD


def run(question: str, llm_client) -> dict:
    steps = []
    for sub_question in decompose(question)[:MAX_STEPS]:
        tool_calls = llm_client.plan_tool_calls(sub_question, TOOLS)
        evidence = [call_tool(call) for call in tool_calls]
        passed = self_check(sub_question, evidence)
        if not passed:
            evidence = call_tool({"name": "search_documents", "arguments": {"query": sub_question}})
        steps.append({"sub_question": sub_question, "evidence": evidence, "passed": passed})
    return {"question": question, "steps": steps}


def call_tool(call: dict) -> dict:
    raise NotImplementedError
