import argparse
import os
import re

from datasets import load_dataset


INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'


def extract_solution(answer_str: str) -> str:
    m = re.search(r"#### (\-?[0-9\.\,]+)", answer_str)
    assert m is not None, f"No #### in: {answer_str}"
    return m.group(1).replace(",", "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", required=True)
    args = parser.parse_args()

    ds = load_dataset("openai/gsm8k", "main")

    def make_map_fn(split: str):
        def process_fn(example, idx):
            question = example.pop("question") + " " + INSTRUCTION
            answer = example.pop("answer")
            solution = extract_solution(answer)
            return {
                "data_source": "openai/gsm8k",
                "prompt": [{"role": "user", "content": question}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer,
                    "question": question,
                },
            }

        return process_fn

    train_ds = ds["train"].map(make_map_fn("train"), with_indices=True)
    test_ds = ds["test"].map(make_map_fn("test"), with_indices=True)

    os.makedirs(args.local_dir, exist_ok=True)
    train_ds.to_parquet(os.path.join(args.local_dir, "train.parquet"))
    test_ds.to_parquet(os.path.join(args.local_dir, "test.parquet"))
    print(f"Saved to {args.local_dir}/train.parquet ({len(train_ds)} rows)")
    print(f"Saved to {args.local_dir}/test.parquet ({len(test_ds)} rows)")


if __name__ == "__main__":
    main()
