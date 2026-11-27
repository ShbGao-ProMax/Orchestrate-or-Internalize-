import re


def _extract_boxed(text: str) -> str:
    if text is None:
        return ""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    start = i
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return ""


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _normalize(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    s = s.strip("$").strip()
    s = s.rstrip(".。, ")
    s = s.lower()
    s = s.replace(" ", "")
    return s


def _grade(pred: str, gt: str) -> bool:
    if not pred or gt is None:
        return False
    p = _normalize(pred)
    g = _normalize(str(gt))
    if p == g:
        return True
    pm = _NUM_RE.findall(p)
    gm = _NUM_RE.findall(g)
    if pm and gm:
        try:
            return abs(float(pm[-1]) - float(gm[-1])) < 1e-3
        except Exception:
            return False
    return False


def format_reward(predict_str: str) -> float:
    if predict_str is None:
        return 0.0
    pattern = re.compile(r"<think>.*</think>.*\\boxed\{.*\}.*", re.DOTALL)
    return 1.0 if pattern.fullmatch(predict_str) else 0.0


def acc_reward(predict_str: str, ground_truth: str) -> float:
    ans = _extract_boxed(predict_str)
    return 1.0 if _grade(ans, ground_truth) else 0.0


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> float:
    acc = acc_reward(solution_str, ground_truth)
    fmt = format_reward(solution_str)
    return 0.9 * acc + 0.1 * fmt
