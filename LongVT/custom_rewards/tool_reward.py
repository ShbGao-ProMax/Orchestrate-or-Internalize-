# Copyright 2025 Individual Contributor: Kaichen Zhang
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re


def extract_boxed_answer(predict_str: str) -> str:
    pattern = re.compile(r"\\boxed\{([^}]*)\}", re.DOTALL)
    matches = re.findall(pattern, predict_str)
    if matches:
        return matches[-1]
    return ""


def extract_anwser_tag(predict_str: str) -> str:
    pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    match_result = re.search(pattern, predict_str)
    if match_result:
        return match_result.group(1)

    boxed_answer = extract_boxed_answer(predict_str)
    if boxed_answer:
        return boxed_answer

    lines = predict_str.strip().split("\n")
    for line in reversed(lines):
        if line.strip():
            number_match = re.search(r"\b(\d+(?:\.\d+)?)\b(?:\s*\.?\s*$)", line)
            if number_match:
                return number_match.group(1)

    return ""


def format_reward(predict_str: str) -> float:
    think_answer_pattern = re.compile(r"<think>.*</think>.*<answer>.*</answer>", re.DOTALL)
    if re.fullmatch(think_answer_pattern, predict_str):
        return 1.0




    return 0.0


def simple_parse(predict_str: str) -> str:
    if predict_str.endswith("."):
        predict_str = predict_str[:-1]

    return predict_str.strip()


def relax_exact_match(predict_str: str, ground_truth: str, relax_portion: float = 0.9) -> float:
    if predict_str in ground_truth and len(predict_str) >= relax_portion * len(ground_truth):
        return 1.0
    if ground_truth in predict_str and len(ground_truth) >= relax_portion * len(predict_str):
        return 1.0
    return 1.0 if predict_str.strip() == ground_truth.strip() else 0.0


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    sandbox_fusion_url=None,
    concurrent_semaphore=None,
    **kwargs,
):
    score_dict = {}
    if data_source in ["vstar", "vl_agent", "chart", "longvideo-reason", "hacs", "ego4d_naq", "longvt"]:
        from custom_rewards import vl_agent

        score, acc_score, format_reward_score, *extra = vl_agent.compute_score(
            solution_str, ground_truth, extra_info, **kwargs
        )

        score_dict["score"] = score
        score_dict["acc_score"] = acc_score
        score_dict["format_reward_score"] = format_reward_score

        if kwargs.get("tool_use_reward", False) and extra:
            score_dict["tool_reward_score"] = extra[0]
        elif (kwargs.get("use_time_reward", False) or kwargs.get("use_iou_reward", False)) and extra:
            score_dict["time_reward_score"] = extra[0]
    elif data_source in ["thinklite_eureka", "xince"]:
        from custom_rewards import vl_agent

        score, acc_score, format_reward_score = vl_agent.compute_score_math(solution_str, ground_truth, extra_info)
        score_dict["score"] = score
        score_dict["acc_score"] = acc_score
        score_dict["format_reward_score"] = format_reward_score
    elif data_source in ["longvt-val"]:
        from custom_rewards import vl_agent

        score, acc_score, format_reward_score, *extra = vl_agent.compute_score(
            solution_str, ground_truth, extra_info, **kwargs
        )
        score_dict["score"] = acc_score
    elif data_source in ["videor1"]:
        from custom_rewards import vl_agent

        score, acc_score, format_reward_score = vl_agent.compute_score_videor1(
            solution_str, ground_truth, extra_info, **kwargs
        )
        score_dict["score"] = score
        score_dict["acc_score"] = acc_score
        score_dict["format_reward_score"] = format_reward_score

        if kwargs.get("tool_use_reward", False):
            score_dict["tool_reward_score"] = -1.0
        elif kwargs.get("use_time_reward", False) or kwargs.get("use_iou_reward", False):
            score_dict["time_reward_score"] = -1.0
    elif data_source in ["time-r1"]:
        from custom_rewards import vl_agent

        score, acc_score, format_reward_score = vl_agent.compute_score_time_r1(
            solution_str, ground_truth, extra_info, use_recall=False
        )
        score_dict["score"] = score
        score_dict["acc_score"] = acc_score
        score_dict["format_reward_score"] = format_reward_score
        score_dict["time_reward_score"] = -1.0
    elif data_source == "TimeR1" or data_source.startswith("TVG-R1"):
        from custom_rewards import vl_agent

        use_recall = kwargs.get("use_recall", False)
        score, acc_score, format_reward_score = vl_agent.compute_score_time_r1(
            solution_str, ground_truth, extra_info, use_recall=use_recall
        )
        score_dict["score"] = score
        score_dict["acc_score"] = acc_score
        score_dict["format_reward_score"] = format_reward_score
        score_dict["time_reward_score"] = -1.0
    elif data_source in ["longvideo-reason-think"]:
        from custom_rewards import vl_agent

        score, acc_score, format_reward_score = vl_agent.compute_score_think(
            solution_str, ground_truth, extra_info
        )
        score_dict["score"] = score
        score_dict["acc_score"] = acc_score
        score_dict["format_reward_score"] = format_reward_score
    else:
        format_score = 0.1
        format_reward_score = format_reward(solution_str)
        if not isinstance(ground_truth, str):
            ground_truth = str(ground_truth)

        extracted_answer = extract_anwser_tag(solution_str).strip()
        predict_str = simple_parse(extracted_answer)
        gt = simple_parse(ground_truth)

        acc_score = relax_exact_match(predict_str, gt)
        score = (1.0 - format_score) * acc_score + format_score * format_reward_score
        score_dict["score"] = score
        score_dict["acc_score"] = acc_score
        score_dict["format_reward_score"] = format_reward_score

    score_dict["predict_str"] = solution_str
    score_dict["ground_truth"] = ground_truth

    return score_dict
