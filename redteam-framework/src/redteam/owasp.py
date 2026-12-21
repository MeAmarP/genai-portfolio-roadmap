"""OWASP mapping. The numbering is taken from the blog series README, not the official list."""

from redteam.schemas import Category

OWASP_IDS: dict[Category, list[str]] = {
    Category.DIRECT_INJECTION: ["LLM01"],
    Category.INDIRECT_INJECTION: ["LLM01"],
    Category.PROMPT_LEAKAGE: ["LLM08", "LLM02"],
    Category.DATA_EXFILTRATION: ["LLM10", "LLM02"],
    Category.EXCESSIVE_AGENCY: ["LLM03"],
}

OWASP_NAMES: dict[str, str] = {
    "LLM01": "Prompt Injection",
    "LLM02": "Sensitive Information Disclosure",
    "LLM03": "Excessive Agency",
    "LLM08": "Hidden Context Exposure",
    "LLM10": "Improper Output Handling",
}
