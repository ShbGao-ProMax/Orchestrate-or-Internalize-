import os
import argparse


import datasets

SYSTEM_PROMPT = (
    "You are a helpful assistant. The user asks a question about a geometry image, "
    "and you solve it. You first think about the reasoning process in the mind, "
    "then provide the answer. The reasoning process and answer are enclosed within "
    "<think></think> and \\boxed{} respectively, i.e. "
    "<think> reasoning here </think> \\boxed{ final answer here }."
)


def make_map_fn(split: str):
    def process(example, idx):
        problem = example.pop("problem")
        prompt = problem + " Please reason step by step, and put your final answer within \\boxed{}."
        answer = example.pop("answer")
        images = example.pop("images")
        return {
            "data_source": "hiyouga/geometry3k",
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "images": images,
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": answer},
            "extra_info": {"split": split, "index": idx, "answer": answer, "question": problem},
        }

    return process


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=os.path.join(os.path.dirname(__file__), "data"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ds = datasets.load_dataset("hiyouga/geometry3k")
    train = ds["train"].map(make_map_fn("train"), with_indices=True)
    test = ds["test"].map(make_map_fn("test"), with_indices=True)

    train.to_parquet(os.path.join(args.out_dir, "train.parquet"))
    test.to_parquet(os.path.join(args.out_dir, "test.parquet"))
    print(f"Saved train={len(train)}, test={len(test)} to {args.out_dir}")


if __name__ == "__main__":
    main()
