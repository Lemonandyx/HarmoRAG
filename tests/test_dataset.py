import json
import tempfile
import unittest
from pathlib import Path

from harmorag.dataset.dataset import Dataset, Item


class DatasetContractTest(unittest.TestCase):
    def test_item_supports_attribute_and_mapping_access(self):
        item = Item({"id": "q1", "question": "Where?", "source": "nq"})
        item.update_output("pred", "Here")

        self.assertEqual(item["source"], "nq")
        self.assertEqual(item["pred"], "Here")
        with self.assertRaises(AttributeError):
            _ = item["missing"]

    def test_empty_in_memory_dataset(self):
        dataset = Dataset(config={"dataset_name": "test"}, data=[])

        self.assertEqual(len(dataset), 0)
        self.assertEqual(dataset.question, [])

    def test_json_and_jsonl_loaders(self):
        records = [
            {"id": "q1", "question": "One", "golden_answers": ["1"]},
            {"id": "q2", "question": "Two", "golden_answers": ["2"]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            json_path = root / "queries.json"
            jsonl_path = root / "queries.jsonl"
            json_path.write_text(json.dumps(records), encoding="utf-8")
            jsonl_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            config = {"dataset_name": "test"}
            json_dataset = Dataset(config=config, dataset_path=str(json_path))
            jsonl_dataset = Dataset(config=config, dataset_path=str(jsonl_path))

        self.assertEqual(json_dataset.question, ["One", "Two"])
        self.assertEqual(jsonl_dataset.golden_answers, [["1"], ["2"]])
        self.assertEqual(
            list(json_dataset.get_batch_data("question", batch_size=1)),
            [["One"], ["Two"]],
        )


if __name__ == "__main__":
    unittest.main()
