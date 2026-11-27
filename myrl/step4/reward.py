import ast
import os
import random
import re


_client = None
_model_name = None
_judge_inited = False


def _init_judge():
    global _client, _model_name, _judge_inited
    if _judge_inited:
        return
    _judge_inited = True
    base_url = os.environ.get("ARK_BASE_URL")
    api_key = os.environ.get("ARK_API_KEY")
    model = os.environ.get("ARK_MODEL")
    if not (base_url and api_key and model):
        return
    try:
        from openai import OpenAI
        _client = OpenAI(base_url=base_url, api_key=api_key)
        _model_name = model
        print("[reward] ARK judge ready")
    except Exception as e:
        print(f"[reward] judge unavailable: {e}; using rule-based fallback")


def _relax_match(pred: str, gt: str, portion: float = 0.9) -> float:
    p = (pred or "").strip().lower().rstrip(".")
    g = (gt or "").strip().lower().rstrip(".")
    if not p or not g:
        return 0.0
    if p == g:
        return 1.0
    if p in g and len(p) >= portion * len(g):
        return 1.0
    if g in p and len(g) >= portion * len(p):
        return 1.0
    return 0.0


_JUDGE_CHAT_TEMPLATE = """
Below are two answers to a question. [Question] is the question, [Standard Answer] is
the reference answer, and [Model_answer] is the answer produced by a model.

Rate how semantically consistent the model answer is with the standard answer on an
INTEGER scale from 0 to 10:
- 10 = fully consistent, same meaning / covers the same key events.
- 5  = partially consistent, overlaps on some key points but misses or adds others.
- 0  = unrelated or contradictory.

Output ONLY a single integer from 0 to 10, nothing else.
"""


def _judge_score(pred: str, gt: str, question: str) -> float:
    if _client is None:
        return _relax_match(pred, gt)
    prompt = f"{_JUDGE_CHAT_TEMPLATE}\n[Question]: {question}\n[Standard Answer]: {gt}\n[Model_answer]: {pred}\nScore:"
    try:
        resp = _client.chat.completions.create(
            model=_model_name,
            messages=[
                {"role": "system", "content": "You are a strict evaluation assistant."},
                {"role": "user", "content": prompt},
            ],
            seed=random.randint(0, 1000000),
            temperature=0.3,
        )
        text = resp.choices[0].message.content.strip()
        m = re.search(r"\d+", text)
        if not m:
            return 0.0
        val = int(m.group(0))
        val = max(0, min(10, val))
        return val / 10.0
    except Exception as e:
        print(f"[reward] judge call failed: {e}; relax-match fallback")
        return _relax_match(pred, gt)


def _check_format(predict_str: str) -> bool:
    c_t1 = predict_str.count("<think>")
    c_t2 = predict_str.count("</think>")
    c_tc1 = predict_str.count("<tool_call>")
    c_tc2 = predict_str.count("</tool_call>")
    c_a1 = predict_str.count("<answer>")
    c_a2 = predict_str.count("</answer>")

    if c_t1 != c_t2 or c_t1 == 0:
        return False
    if c_tc1 != c_tc2:
        return False
    if c_a1 != c_a2 or c_a1 != 1:
        return False

    if c_tc1 == 0:
        if not re.match(r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$", predict_str, re.DOTALL):
            return False
    else:
        s = predict_str.strip()
        if not (s.startswith("<think>") and s.endswith("</answer>")):
            return False
        tags = re.findall(r"<(think|tool_call|answer)>", s)
        expected = ["think"]
        for _ in range(c_tc1):
            expected.extend(["tool_call", "think"])
        expected.append("answer")
        if tags != expected:
            return False
    return True


def _iou_reward(predict_str: str, gt_seg) -> float:
    try:
        gt_start, gt_end = float(gt_seg[0]), float(gt_seg[1])
    except Exception:
        return 0.0
    last = None
    for tc in reversed(re.findall(r"<tool_call>(.*?)</tool_call>", predict_str, re.DOTALL)):
        try:
            d = ast.literal_eval(tc.strip())
            if isinstance(d, dict) and d.get("name") == "crop_video":
                a = d.get("arguments", {})
                last = (float(a["start_time"]), float(a["end_time"]))
                break
        except Exception:
            continue
    if last is None:
        return 0.0
    ps, pe = last
    inter = max(0.0, min(pe, gt_end) - max(ps, gt_start))
    union = max(pe, gt_end) - min(ps, gt_start)
    if union <= 0:
        return 1.0 if inter > 0 else 0.0
    return inter / union


def _tool_called(predict_str: str) -> bool:
    return "<tool_call>" in predict_str and "</tool_call>" in predict_str


def _tool_succeeded(predict_str: str) -> bool:
    if "<tool_response>" in predict_str:
        return "Tool execution failed" not in predict_str
    return "The tool executed successfully" in predict_str and "Tool execution failed" not in predict_str


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kwargs):
    predict_str = solution_str or ""
    extra_info = extra_info or {}

    fmt_ok = _check_format(predict_str)
    if "<answer>" in predict_str and "</answer>" in predict_str:
        answer = predict_str.split("<answer>")[-1].split("</answer>")[0].strip()
    else:
        answer = ""

    if not answer:
        acc = 0.0
    else:
        _init_judge()
        acc = _judge_score(answer, ground_truth or "", extra_info.get("question", ""))

    if len(answer) >= 1000:
        acc = 0.0
        fmt_ok = False

    fmt = 1.0 if fmt_ok else 0.0
    use_tool = bool(kwargs.get("tool_use_reward", False))
    use_iou = bool(kwargs.get("use_iou_reward", False))
    use_new = bool(kwargs.get("use_new_reward", False))

    tool_reward = 0.0
    iou = 0.0

    if use_tool:
        tool_reward = 1.0 if _tool_succeeded(predict_str) and acc >= 0.5 else 0.0
        score = acc + fmt + tool_reward
    elif use_iou:
        gt_seg = extra_info.get("video_segment")
        if _tool_succeeded(predict_str) and gt_seg is not None:
            iou = _iou_reward(predict_str, gt_seg)
        score = acc + fmt + iou
    elif use_new:
        score = acc + fmt
    else:
        score = 0.8 * acc + 0.2 * fmt

    return {
        "score": score,
        "acc": acc,
        "format": fmt,
        "tool": tool_reward,
        "iou": iou,
    }
