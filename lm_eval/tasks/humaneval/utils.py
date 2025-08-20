import evaluate as hf_evaluate
import json


try:
    compute_ = hf_evaluate.load("code_eval")
    test_cases = ["assert add(2, 3)==5"]
    candidates = [["def add(a,b): return a*b"]]
    results = compute_.compute(references=test_cases, predictions=candidates, k=[1])
except Exception as e:
    raise e


def pass_at_k(references: list[str], predictions: list[list[str]], k: list[int] = None):
    global compute_
    assert k is not None
    if isinstance(k, int):
        k = [k]
    res = compute_.compute(
        references=references,
        predictions=predictions,
        k=k,
    )
    return res[0]


def build_predictions(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    return [[doc["prompt"] + r for r in resp] for resp, doc in zip(resps, docs)]


def build_predictions_instruct(
    resps: list[list[str]], docs: list[dict]
) -> list[list[str]]:
    return [
        [
            doc["prompt"] + (r if r.find("```") == -1 else r[: r.find("```")])
            for r in resp
        ]
        for resp, doc in zip(resps, docs)
    ]


def extract_code_from_json(samples: list[str]) -> list[str]:
    """
    Parses a list of strings, expecting each to be a JSON object.
    Extracts the value associated with the "code" key.
    """
    extracted_code = []
    for sample in samples:
        try:
            # Find the JSON object within the string
            start_index = sample.find('{')
            end_index = sample.rfind('}')
            if start_index != -1 and end_index != -1:
                json_str = sample[start_index : end_index + 1]
                data = json.loads(json_str)
                code = data.get("code", "")
                extracted_code.append(code)
            else:
                # If no JSON object is found, append an empty string
                extracted_code.append("")
        except (json.JSONDecodeError, TypeError):
            # If parsing fails, append an empty string to indicate failure
            extracted_code.append("")
    return extracted_code