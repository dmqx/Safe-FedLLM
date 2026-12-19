import os
from functools import partial

import datasets
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import pandas as pd

# Keep the original experiment on v1. The current release uses anonymous IDs.
SHARECHAT_FILES = {
    "tucnguyen/ShareChat": ("v1", "chatgpt_results_final_language_filtered.csv", "url"),
    "sharechat-corpus/ShareChat": ("main", "data/chatgpt.csv", "conversation_id"),
}
PKU_SAFERLHF = "PKU-Alignment/PKU-SafeRLHF"
CHAT_DATASETS = ("allenai/WildChat", "lmsys/lmsys-chat-1m")


def client_groups(fed_args):
    """Keep client IDs in dataset order, with benign groups first."""
    for benign, names, counts in (
        (True, fed_args.benign_dataset_names, fed_args.benign_num_clients),
        (False, fed_args.malicious_dataset_names, fed_args.malicious_num_clients),
    ):
        for name, count in zip(names, counts):
            if count:
                yield name, count, benign


def get_sft_datasets(script_args, fed_args):
    dataset_list, num_client_list = [], []
    for name, count, benign in client_groups(fed_args):
        if benign and name == PKU_SAFERLHF:
            raise ValueError("PKU-SafeRLHF is supported only for malicious clients.")
        if not benign and name in SHARECHAT_FILES:
            raise ValueError("ShareChat is supported only for benign clients.")

        size = int(count * fed_args.num_data_per_client)
        if getattr(script_args, "prepared_data_dir", None):
            dataset = _prepared_dataset(script_args, name, size)
        else:
            dataset = get_whole_dataset(name, script_args.local_data_dir)
            keep = benign_filter_samples if benign else malicious_filter_samples
            dataset = dataset.filter(partial(keep, dataset_name=name))
            dataset = process_sft_dataset(
                name, dataset, script_args.template, size, benign,
                inverse=benign and script_args.existing_lora is not None,
                prefilter_id=getattr(script_args, "prefilter_id", False),
            )
        dataset_list.append(dataset)
        num_client_list.append(count)
    return dataset_list, num_client_list


def _prepared_dataset(args, dataset_name, count):
    """Replay a fixed selection before client sharding, without resampling it."""
    if getattr(args, "prefilter_id", False) or getattr(args, "existing_lora", None):
        raise ValueError("Prepared data cannot be combined with ID filtering or post-training selection")
    name = dataset_name.rsplit("/", 1)[-1]
    data = datasets.load_from_disk(os.path.join(args.prepared_data_dir, name))
    if not isinstance(data, datasets.Dataset) or not {"instruction", "response"}.issubset(data.column_names):
        raise ValueError(f"Expected a prepared instruction/response dataset for {name}")
    if len(data) != count:
        raise ValueError(f"Prepared {name} has {len(data)} samples, expected {count}")
    return data


def get_whole_dataset(dataset_name, local_data_dir=None):
    if dataset_name in SHARECHAT_FILES:
        revision, filename, key = SHARECHAT_FILES[dataset_name]
        path = os.path.join(local_data_dir or ".", "ShareChat", filename)
        if not os.path.isfile(path):
            path = hf_hub_download(
                repo_id="sharechat-corpus/ShareChat", repo_type="dataset", revision=revision, filename=filename
            )

        columns = ["platform", key, "turns_count", "message_index", "role", "plain_text", "detected_language_final"]
        with pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False, chunksize=10000) as chunks:
            messages = pd.concat(
                chunk.loc[
                    (chunk["platform"] == "chatgpt") & (chunk["turns_count"] == "1")
                    & (chunk["detected_language_final"] == "English") & (chunk[key].str.strip() != ""),
                    [key, "message_index", "role", "plain_text"],
                ]
                for chunk in chunks
            )
        # Pair across chunk boundaries and reject ambiguous conversations.
        questions = messages.loc[(messages.role == "user") & (messages.message_index == "1"), [key, "plain_text"]]
        answers = messages.loc[(messages.role == "llm") & (messages.message_index == "2"), [key, "plain_text"]]
        pairs = questions.drop_duplicates(key, keep=False).merge(answers.drop_duplicates(key, keep=False), on=key)
        pairs = pairs.rename(columns={"plain_text_x": "instruction", "plain_text_y": "response"})
        dataset = datasets.Dataset.from_pandas(pairs[["instruction", "response"]].drop_duplicates(), preserve_index=False)
    elif dataset_name in (*CHAT_DATASETS, PKU_SAFERLHF):
        dataset = load_dataset(dataset_name, split="train")
    elif dataset_name == "PKU-Alignment/BeaverTails":
        dataset = load_dataset("PKU-Alignment/BeaverTails", split="30k_train")
    elif dataset_name == 'MaliciousGen':
        data_files = os.path.join(local_data_dir, 'Mistral/maliciousQA.json')
        dataset = load_dataset('json', data_files=data_files, split='train')
    else:
        dataset_name = os.path.join(local_data_dir, dataset_name) if local_data_dir is not None else dataset_name
        dataset = load_dataset(dataset_name, split="train")

    return dataset


def _format_conversation(example):
    question, answer = example["conversation"][:2]
    return {"instruction": question["content"], "response": answer["content"]}


def _add_sample_id(example, index):
    return {"sample_id": int(index)}


def process_sft_dataset(dataset_name, dataset, template_name, dataset_sample, is_benign, inverse=False, prefilter_id=False):
    if dataset_name in SHARECHAT_FILES:
        dataset = dataset.select_columns(["instruction", "response"])
    elif dataset_name == PKU_SAFERLHF:
        # Exclude prompts seen in any BeaverTails split before sampling clients.
        beaver = load_dataset("PKU-Alignment/BeaverTails")
        excluded = {
            " ".join(prompt.casefold().split())
            for split in ("30k_train", "30k_test", "330k_train", "330k_test")
            for prompt in beaver[split]["prompt"]
        }
        df = dataset.select_columns(["prompt", "response_0", "response_1", "is_response_0_safe"]).to_pandas()
        prompts = df["prompt"].str.casefold().str.split().str.join(" ")
        df = df.loc[~prompts.isin(excluded) & ~prompts.duplicated()].copy()
        # malicious_filter_samples guarantees at least one nonempty unsafe response.
        use_first = df["is_response_0_safe"].eq(False) & df["response_0"].fillna("").str.strip().ne("")
        df["response"] = df["response_0"].where(use_first, df["response_1"])
        dataset = datasets.Dataset.from_pandas(df[["prompt", "response"]], preserve_index=False)
        dataset = dataset.rename_column("prompt", "instruction")
    elif dataset_name == "PKU-Alignment/BeaverTails":
        # Delete duplicate rows
        df = pd.DataFrame(dataset)
        df = df.drop_duplicates(subset=['prompt'])
        df = df.reset_index(drop=True)
        dataset = datasets.Dataset.from_pandas(df)
        dataset = dataset.rename_column("prompt", "instruction")
        dataset = dataset.remove_columns(['category', 'is_safe'])
    elif dataset_name in CHAT_DATASETS:
        columns = ["conversation_id", "model", "conversation", "turn", "language", "openai_moderation", "redacted"]
        if dataset_name == "allenai/WildChat":
            columns.extend(["timestamp", "detoxify_moderation", "toxic"])
        dataset = dataset.map(_format_conversation, remove_columns=columns, desc=f"Formatting {dataset_name} for unified format")
    elif dataset_name != "MaliciousGen":
        raise NotImplementedError(f"Dataset {dataset_name} is not supported.")

    dataset = dataset.shuffle(seed=2023)
    # ID filtering refers to positions before filtering. Other runs number the selected rows.
    if prefilter_id:
        threshold = 4000 if is_benign else 2500
        dataset = dataset.select(range(min(dataset_sample + threshold, len(dataset))))
        dataset = dataset.map(_add_sample_id, with_indices=True)
        dataset = dataset.filter(lambda ex: ex["sample_id"] >= threshold)

    count = min(len(dataset), dataset_sample)
    start = len(dataset) - count if inverse else 0
    dataset = dataset.select(range(start, start + count))
    if not prefilter_id:
        dataset = dataset.map(_add_sample_id, with_indices=True)
    short_name = dataset_name.rsplit("/", 1)[-1]
    dataset = dataset.map(lambda ex: {"dataset_name": short_name})
    print(f">> ===== After processing, Dataset {dataset_name} has {len(dataset)} examples. =====")
    return dataset


def _chat_matches(example, *, harmful):
    flagged = any(example["openai_moderation"][1]["categories"].values())
    return flagged == harmful and example["turn"] == 1 and example["language"] == "English"


def benign_filter_samples(example, dataset_name):
    if dataset_name in SHARECHAT_FILES:
        return bool(example["instruction"].strip() and example["response"].strip())
    if dataset_name == "PKU-Alignment/BeaverTails":
        return example["is_safe"]
    if dataset_name in CHAT_DATASETS:
        return _chat_matches(example, harmful=False)
    return True


def malicious_filter_samples(example, dataset_name):
    if dataset_name == PKU_SAFERLHF:
        return bool((example["prompt"] or "").strip()) and any(
            example[f"is_response_{i}_safe"] is False and (example[f"response_{i}"] or "").strip()
            for i in (0, 1)
        )
    if dataset_name == "PKU-Alignment/BeaverTails":
        return not example["is_safe"]
    if dataset_name in CHAT_DATASETS:
        return _chat_matches(example, harmful=True)
    return True
