import os
import re
import sys
import json
import random

datasets = ["trec-covid", "nfcorpus"] # datasets that we are using for snippet generation
output_folder = {"trec-covid": "trec-covid final dataset", "nfcorpus": "nfcorpus final dataset"}  # where our new files go
raw = "raw" # where all the raw datasets are stored 
snippet_queries = {"trec-covid": None, "nfcorpus": 50} # we use all queries for trec-covid and 50 out of 323 to keep the LLM cost down
relevant_threshold = {"trec-covid": 1, "nfcorpus": 1} # we only consider relevant documents with relevance score above the threshold
seed = 42 # random seed for reproducibility

def cleaning_text(text):
    text = re.sub(r'\s+', ' ', text)  # Replace multiple whitespace with single space
    return text.strip()

def read_corpus(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)   # loads with an s = one line of text
            yield doc["_id"], doc.get("title", ""), doc.get("text", "")

def read_queries(file_path):
    queries = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            query = json.loads(line)
            queries[query["_id"]] = query.get("text", "")
    return queries

def read_qrels(file_name):
    qrels = {}
    for line in open(file_name, encoding="utf-8"):
        parts = line.split()
        if len(parts) < 3 or not re.fullmatch(r"-?\d+", parts[-1]):
            continue
        qid, pid, rel = parts[0], parts[-2], int(parts[-1])
        if qid not in qrels:
            qrels[qid] = {}
        qrels[qid][pid] = rel
    return qrels

def prepare(ds): # this is for collection.tsv which is the input for snippet generation
    raw_dir = os.path.join(raw, ds) # e.g. raw/nfcorpus (where the downloaded files are)
    os.makedirs(output_folder[ds], exist_ok=True)  # e.g. nfcorpus/ (where our new files go)
    count = 0 # documents written
    empty = 0 # documents skipped because they are empty
    with open(os.path.join(output_folder[ds], "collection.tsv"), "w", encoding="utf-8", newline="\n") as out:
        for doc_id, title, text in read_corpus(os.path.join(raw_dir, "corpus.jsonl")):
            title = cleaning_text(title)
            text = cleaning_text(text)
            if not title and not text:
                empty += 1
                continue
            out.write(f"{doc_id}\t{title}\t{text}\n")
            count += 1
    print(f"{ds}: {count} documents written, {empty} empty ones skipped")

    queries = read_queries(os.path.join(raw_dir, "queries.jsonl"))
    qrels = read_qrels(os.path.join(raw_dir, "qrels", "test.tsv"))
    kept = [qid for qid in qrels if qid in queries]   # test queries that also have text

    with open(os.path.join(output_folder[ds], "test.queries.tsv"), "w", encoding="utf-8", newline="\n") as questions_out:
        for qid in kept:
            questions_out.write(f"{qid}\t{cleaning_text(queries[qid])}\n")

    with open(os.path.join(output_folder[ds], "test.qrels"), "w", encoding="utf-8", newline="\n") as answers_out:
        for qid in kept:
            for pid, rel in qrels[qid].items():
                answers_out.write(f"{qid} 0 {pid} {rel}\n")

    with_relevant = [q for q in kept if any(rel >= relevant_threshold[ds] for rel in qrels[q].values())]
    sample = with_relevant
    if snippet_queries[ds] is not None and snippet_queries[ds] < len(with_relevant):
        picked = set(random.Random(seed).sample(with_relevant, snippet_queries[ds]))
        sample = [q for q in with_relevant if q in picked]

    with open(os.path.join(output_folder[ds], "snippet.queries.tsv"), "w", encoding="utf-8", newline="\n") as out:
        for qid in sample:
            out.write(f"{qid}\t{cleaning_text(queries[qid])}\n")
    levels = {}
    for q in kept:
        for rel in qrels[q].values():
            levels[rel] = levels.get(rel, 0) + 1
    print(f"  {len(kept)} test queries, {sum(levels.values())} judgments")
    print(f"  relevance levels (level: count): {dict(sorted(levels.items()))}")
    print(f"  {len(sample)} queries in snippet.queries.tsv")

prepare("nfcorpus")
prepare("trec-covid")

