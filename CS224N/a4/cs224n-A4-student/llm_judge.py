import re
import json
import os
from typing import List, Dict

from tqdm import tqdm
from dotenv import load_dotenv
import matplotlib.pyplot as plt

from client.models import Query, QueryResponse
from client.query import query_model


# You may find these constants useful for structuring the judge's output.
MODEL_E_PREFERED_TAG = "<MODEL_E_BETTER>"
MODEL_F_PREFERED_TAG = "<MODEL_F_BETTER>"
NO_PREFERENCE_FOUND_TAG = "<NO_PREFERENCE_FOUND>"


def load_alpaca_data() -> List[Dict[str, str]]:

    dataset = []
    with open("./data/alpaca_eval_first_30.jsonl", "r") as f:
        for line in f:
            example = json.loads(line)
            dataset.append(example)

    return dataset

def llm_judge_template(query: str, response_E: str, response_F: str) -> str:
    """
    Construct a prompt for an LLM judge to evaluate two model responses.

    Args:
        query: the question given to the two models (from AlpacaEval)
        response_E: output from model E on query
        response_F: output from model F on query
    Returns:
        Prompt for the LLM judge.
    
    Consider: The judge is an LLM that will output free-form text. How will you 
    design the prompt so that you can reliably determine which response it preferred?
    Your llm_judge_template and extract_llm_judge_preference should work together.
    """
    prompt = f"""You are an impartial judge evaluating two AI assistants' responses to a user query.

User query: "{query}"

Response A:
{response_E}

Response B:
{response_F}

Which response is better? Carefully consider which response is more helpful, relevant, accurate, and concise.

At the end of your evaluation, output exactly one of the following tags on its own line:
- {MODEL_E_PREFERED_TAG} if Response A is better
- {MODEL_F_PREFERED_TAG} if Response B is better
- {NO_PREFERENCE_FOUND_TAG} if they are equally good or equally bad
"""

    return prompt

def extract_llm_judge_preference(judge_output: str) -> str:
    """
    Extract the judge's preference from its output.

    Args:
        judge_output: the string sampled from the LLM judge.
    Returns:
        A string representing which response the judge preferred.
    
    This function should work in tandem with your llm_judge_template design.
    What if the judge's output is malformed or ambiguous?
    """
    # Check for each tag in order of priority
    for tag in [MODEL_E_PREFERED_TAG, MODEL_F_PREFERED_TAG, NO_PREFERENCE_FOUND_TAG]:
        if tag in judge_output:
            return tag

    # If no tag found, try to infer from sentiment
    judge_lower = judge_output.lower()
    e_keywords = ["response a is better", "response a is superior", "prefer response a"]
    f_keywords = ["response b is better", "response b is superior", "prefer response b"]
    
    e_score = sum(1 for kw in e_keywords if kw in judge_lower)
    f_score = sum(1 for kw in f_keywords if kw in judge_lower)
    
    if e_score > f_score:
        return MODEL_E_PREFERED_TAG
    elif f_score > e_score:
        return MODEL_F_PREFERED_TAG
    
    return NO_PREFERENCE_FOUND_TAG

def run_llm_judge_eval():
    """
    Run the LLM-as-a-judge evaluation comparing models E and F on AlpacaEval data.
    Use model Z as the judge.
    
    For each AlpacaEval instruction, you'll need responses from both models E and F,
    then have the judge compare them.
    
    Remember to save your results (model responses + judge outputs) - you will 
    need them for Parts C and D.
    """
    dataset = load_alpaca_data()

    results = []
    e_preferred = 0
    f_preferred = 0
    no_preference = 0

    for i, item in enumerate(tqdm(dataset, desc="Running LLM judge eval")):
        instruction = item["instruction"]

        # Get response from model E
        query_e = Query(turns=[{"user": instruction}])
        resp_e = query_model(model_id="E", query=query_e)

        # Get response from model F
        query_f = Query(turns=[{"user": instruction}])
        resp_f = query_model(model_id="F", query=query_f)

        # Have judge Z compare them
        judge_prompt = llm_judge_template(instruction, resp_e.text, resp_f.text)
        judge_query = Query(turns=[{"user": judge_prompt}])
        judge_resp = query_model(model_id="Z", query=judge_query)

        preference = extract_llm_judge_preference(judge_resp.text)

        if preference == MODEL_E_PREFERED_TAG:
            e_preferred += 1
        elif preference == MODEL_F_PREFERED_TAG:
            f_preferred += 1
        else:
            no_preference += 1

        results.append({
            "instruction": instruction,
            "response_E": resp_e.text,
            "response_F": resp_f.text,
            "judge_output": judge_resp.text,
            "preference": preference,
            "len_E": len(resp_e.text),
            "len_F": len(resp_f.text),
        })

    total = len(dataset)
    print(f"\nResults:")
    print(f"Model E preferred: {e_preferred}/{total} ({e_preferred/total*100:.1f}%)")
    print(f"Model F preferred: {f_preferred}/{total} ({f_preferred/total*100:.1f}%)")
    print(f"No preference: {no_preference}/{total} ({no_preference/total*100:.1f}%)")

    # Save results for later analysis
    with open("judge_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nResults saved to judge_results.json")
    
def plot_model_output_lengths() -> None:
    """
    For Part D: Plot histograms of response lengths for preferred vs. not-preferred outputs.
    """
    # Load saved results
    with open("judge_results.json", "r") as f:
        results = json.load(f)

    preferred_lengths = []
    not_preferred_lengths = []

    for r in results:
        if r["preference"] == MODEL_E_PREFERED_TAG:
            preferred_lengths.append(r["len_E"])
            not_preferred_lengths.append(r["len_F"])
        elif r["preference"] == MODEL_F_PREFERED_TAG:
            preferred_lengths.append(r["len_F"])
            not_preferred_lengths.append(r["len_E"])
        # Skip no-preference cases

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(preferred_lengths, bins=15, alpha=0.7, color="green", edgecolor="black")
    axes[0].set_xlabel("Response Length (chars)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Preferred Responses Length Distribution")

    axes[1].hist(not_preferred_lengths, bins=15, alpha=0.7, color="red", edgecolor="black")
    axes[1].set_xlabel("Response Length (chars)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Not-Preferred Responses Length Distribution")

    plt.tight_layout()
    plt.savefig("response_lengths_histogram.png", dpi=150)
    plt.show()
    print("Histogram saved to response_lengths_histogram.png")

if __name__=="__main__":

    load_dotenv()

    ## Uncomment to run your code
    #run_llm_judge_eval()
    #plot_model_output_lengths()
