import json
import os
import re
import time
from copy import deepcopy
from math import *

import numpy as np
from latex2sympy2 import latex2sympy
from tqdm import tqdm


def timestamp() -> str:
    nowtime = time.strftime("-%Y%m%d-%H%M", time.localtime(time.time()))
    print(nowtime)
    return nowtime


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def save_jsonl(path: str, data: list, t_stamp=True) -> None:
    if t_stamp:
        file_name = f"{path.replace('.jsonl','')}{timestamp()}.jsonl"
    else:
        file_name = path
    with open(file_name, "w", encoding="utf-8") as f:
        for line in tqdm(data, desc="save"):
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh.readlines() if line]


def eval_tuple(s):
    sl = s[1:-1].split(",")

    try:
        if s[0] == "(" and s[-1] == ")" and len(sl) > 1:
            s = ",".join([str(round(eval(str(latex2sympy(sub))), 2)) if "infty" not in sub and sub not in ["a", "-a"] else sub for sub in sl])
            return f"({s})"

        elif s[0] == "[" and s[-1] == "]" and len(sl) > 1:
            s = ",".join([str(round(eval(str(latex2sympy(sub))), 2)) if "infty" not in sub and sub not in ["a", "-a"] else sub for sub in sl])
            return f"[{s}]"

    except Exception:
        return s

    return s


def is_equal(asw: str, gt_asw: str) -> bool:


    asw = asw.lower()
    gt_asw = gt_asw.lower()

    if asw.replace(" ", "") == "" or gt_asw.replace(" ", "") == "":
        return False

    if gt_asw.strip() == asw.strip():
        return True

    asw = eval_tuple(asw)
    gt_asw = eval_tuple(gt_asw)

    if gt_asw == asw:
        return True

    try:
        if round(eval(str(latex2sympy(gt_asw))), 2) == round(eval(str(latex2sympy(asw))), 2):
            return True

        else:
            return False
    except:
        return False


def in_area(id: str, area: str) -> bool:

    if area == "all":
        return True

    if f"/{area}/" in id or f"{area}_test.csv" in id:
        return True

    else:
        return False


def extract_nums(s):
    s = s.replace(",", "")
    nums = re.findall(r"[+-]? *(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s)
    return_list = []
    for i in range(len(nums)):
        try:
            return_list.append(eval(nums[i].strip().lstrip(" 0")))
        except:
            pass
    return return_list


def find_formula(step):
    assert step.count("<<") == step.count(">>") == 1
    left, right = step.find("<<") + 2, step.find(">>")
    return step[left:right]


def extract_answer(completion):
    ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
    match = ANS_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    else:
        assert False


def delete_extra_zero(n):
    try:
        n = float(n)
    except ValueError:
        print("None {}".format(n))
        return n

    if isinstance(n, int):
        return str(n)

    if isinstance(n, float):
        n = str(n).rstrip("0")
        n = int(n.rstrip(".")) if n.endswith(".") else float(n)
        return str(n)


def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]

    if len(substrs) > 1:
        substrs = substrs[1:]

        for substr in substrs:
            new_str += "\\frac"
            if len(substr) > 0 and substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except:
                    return string

                a = substr[0]
                b = substr[1]

                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b

    string = new_str
    return string


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string

    a, b = string.split("/")

    try:
        a = int(a)
        b = int(b)

        assert string == "{}/{}".format(a, b)

        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string

    except:
        return string


def _remove_right_units(string):
    splits = string.split("\\text{ ")

    return splits[0]


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string

    splits = string.split("\\sqrt")

    new_string = splits[0]

    for split in splits[1:]:
        if len(split) > 0 and split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr

    return new_string


def _strip_string(string):
    string = string.replace("\n", "")

    string = string.replace("\\!", "")

    string = string.replace("\\\\", "\\")

    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")

    string = string.replace("\\left", "")
    string = string.replace("\\right", "")

    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    string = string.replace("\\$", "")
    string = string.replace("$", "")

    string = _remove_right_units(string)

    string = string.replace("\\%", "")
    string = string.replace("\%", "")

    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    if len(string.split("=")) == 2:
        string = string.split("=")[-1]
    if len(string.split("\\approx")) == 2:
        string = string.split("\\approx")[-1]

    if "sqrt" in string:
        string = _fix_sqrt(string)

    string = string.replace(" ", "")

    if "sqrt" in string:
        string = _fix_fracs(string)

    if string == "0.5":
        string = "\\frac{1}{2}"

    string = _fix_a_slash_b(string)

    return string


def find_math_answer(s: str) -> str:
    s = s.lower()
    if "{}" in s:
        s = s.replace("{}", "")

    try:
        pattern = re.compile("oxed{(.*)}", flags=re.S)
        ans = pattern.findall(s)[-1]
    except:
        ans = s

    if ans.find("}") != -1 and (ans.find("{") == -1 or ans.find("}") < ans.find("{")):
        ans = ans.split("}")[0]

    ans = ans.split("=")[-1]
    ans = ans.split("\\approx")[-1]

    ans = ans.replace(" ", "").replace("\\,", "").replace("∞", "\\infty")
    ans = ans.replace("+\infty", "\infty").replace("\\\\", "\\").replace("\n", "")
    ans = ans.replace("\\text", "").replace("\\mbox", "").replace("bmatrix", "pmatrix")
    ans = ans.replace("\\left", "").replace("\\right", "").replace("^{\\circ}", "")
    ans = ans.replace("^\\circ", "").replace("{m}^3", "").replace("m^3", "")
    ans = ans.replace("{units}", "").replace("units", "").replace("{km}", "").replace("km", "")

    return _strip_string(ans)
