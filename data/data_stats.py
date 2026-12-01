from datasets import load_dataset

def extract_dataset_info():
    thesis_datasets = {
        "MMLU-Pro": ("TIGER-Lab/MMLU-Pro", "default"),
        "ARC Challenge": ("allenai/ai2_arc", "ARC-Challenge"),
        "MedQA-USMLE": ("GBaker/MedQA-USMLE-4-options", None),
        "Truthful QA": ("truthful_qa", "multiple_choice")
    }

    for display_name, (path, config) in thesis_datasets.items():
        print(f"\n{'='*60}")
        print(f"DATASET: {display_name} ({path})")
        print(f"{'='*60}")

        try:
            if config:
                dataset = load_dataset(path, config)
            else:
                dataset = load_dataset(path)

            print("\nDATA STATISTICS")
            total_instances = 0
            for split_name, split_data in dataset.items():
                count = len(split_data)
                total_instances += count
                print(f"* {split_name.capitalize()} split: {count:,} instances")
            print(f"* Total Dataset Size: {total_instances:,} instances")

            print("\nSAMPLE INSTANCE")
            split_to_sample = 'test' if 'test' in dataset else list(dataset.keys())[0]

            sample = dataset[split_to_sample][0]

            for key, value in sample.items():
                if isinstance(value, (list, dict)):
                    print(f"{key}:")
                    print(f"  {value}")
                else:
                    print(f"{key}: {value}")

        except Exception as e:
            print(f"Failed to load {display_name}. Error: {e}")

if __name__ == "__main__":
    extract_dataset_info()
