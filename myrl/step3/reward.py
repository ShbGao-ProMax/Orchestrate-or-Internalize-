import re


_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _extract_answer(text: str) -> str:
    if not text:
        return ""
    m = _ANSWER_RE.findall(text)
    if m:
        return m[-1].strip()
    return text.strip().splitlines()[-1] if text.strip() else ""


def _norm(s: str) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", s.lower().strip().strip(".。!?,，"))


def acc_reward(pred: str, gt: str) -> float:
    p = _norm(pred)
    g = _norm(str(gt))
    if not p or not g:
        return 0.0
    if p == g:
        return 1.0
    if g in p:
        return 0.5
    return 0.0


def format_reward(text: str) -> float:
    if not text:
        return 0.0
    has_think = bool(_THINK_RE.search(text))
    has_answer = bool(_ANSWER_RE.search(text))
    return 1.0 if (has_think and has_answer) else (0.5 if has_answer else 0.0)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> float:
    ans = _extract_answer(solution_str)
    acc = acc_reward(ans, ground_truth)
    fmt = format_reward(solution_str)
    return 0.8 * acc + 0.2 * fmt
