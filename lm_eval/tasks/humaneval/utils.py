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



def json_ng_to_json(r:str) -> str:
    ## pass
    r_list:list[str] = r.split("🚪")
    for idx in range(len(r_list)):
        if idx % 2 != 0: # 只处理两个 🚪 🚪中间的
            org_comp = r_list[idx]
            processed_comp = json.dumps(org_comp)[1:-1]

            r_list[idx] = processed_comp

    return '"'.join(r_list)


def build_json_ng_to_json(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    all_predictions = []

    # Iterate over each response list and its corresponding document.
    # The `doc` is not used, but `zip` ensures we only process as many responses
    # as there are documents.
    for resp, doc in zip(resps, docs):
        single_doc_predictions = []
        for r in resp:
            processed_r = json_ng_to_json(r)

            print(f"✨{r}\n------\n{processed_r}\n-----")
            single_doc_predictions.append(processed_r)

        # Add the list of processed predictions to our final list.
        all_predictions.append(single_doc_predictions)

    return all_predictions


def remove_quote(r:str) -> str:
    # If `r` contains text in ```...``` format, extract the content.

    parts = r.split("```")
    if len(parts) >= 3:
        content = parts[1]
        # If the first line of the content is a language identifier (e.g., "python"),
        # remove it from the extracted content.
        if '\n' in content:
            first_line, rest = content.split('\n', 1)
            # Check if the first line is a simple, single-word identifier.
            if first_line == "" or first_line.lower() in ("python", "json", "code"):
                processed_r = rest
            else:
                processed_r = content

            return processed_r

    return r


def build_predictions_full(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    all_predictions = []

    # Iterate over each response list and its corresponding document.
    # The `doc` is not used, but `zip` ensures we only process as many responses
    # as there are documents.
    for resp, doc in zip(resps, docs):
        single_doc_predictions = []
        for r in resp:
            processed_r = remove_quote(r)

            print(f"🐶{r}\n------\n{processed_r}\n-----")
            single_doc_predictions.append(processed_r)

        # Add the list of processed predictions to our final list.
        all_predictions.append(single_doc_predictions)


    return all_predictions


def extract_code_from_json(resps: list[list[str]], docs: list[dict] = None) -> list[list[str]]:
    """
    Parses a list of lists of strings, expecting each string to contain a JSON object.
    Extracts the value associated with the "code" key from the JSON.
    The `docs` argument is unused but required to match the filter signature.
    """
    
    def _parse_and_extract(text: str) -> str:
        """Helper function to robustly parse a single string."""
        try:
            # Find the first '{' and last '}' to isolate the JSON object
            start_index = text.find('{')
            end_index = text.rfind('}')
            if start_index == -1 or end_index == -1:
                print("❌json parse failed")
                return "" # No JSON object found

            json_str = text[start_index : end_index + 1]
            data = json.loads(json_str)
            
            # Return the value of the "code" key, or "" if not found.
            return data.get("code", "")
        except (json.JSONDecodeError, TypeError):
            # If JSON is malformed or not a dictionary, fail gracefully.
            print("❌json parse failed")
            return ""

    # This will be the final list of lists that we return.
    all_extracted_codes = []

    # The outer loop iterates through each document's list of responses.
    # 'resp' is a list of strings, e.g., ["response1_for_doc1", "response2_for_doc1"]
    for resp in resps:
        
        # Create a new list to hold the processed codes for the current document.
        single_doc_extracted_codes = []
        
        # The inner loop iterates through each individual response string 'r'.
        for r in resp:
            processed_r = remove_quote(r)

            # Call the helper function to parse the string and get the code.
            extracted_code = _parse_and_extract(processed_r)
            
            # Add the extracted code to our list for this document.
            single_doc_extracted_codes.append(extracted_code)

            print(f"🐒{r}\n------\n{extracted_code}\n-----")


        # Add the list of extracted codes for this document to our main list.
        all_extracted_codes.append(single_doc_extracted_codes)
        
    return all_extracted_codes