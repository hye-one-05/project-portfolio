"""Search fictional graduation clauses using the project's lexical scoring functions."""
import argparse
import json
from pathlib import Path
import re


def normalize(s):
    return re.sub(r"[^a-z0-9가-힣]", "", s.lower())


def lexical_score(query, document):
    q, d = normalize(query), normalize(document)
    grams = {q[i:i+2] for i in range(max(0, len(q)-1))}
    return sum(g in d for g in grams) / max(len(grams), 1)


def main():
    parser = argparse.ArgumentParser(description="가상 규정에 대한 문자 검색")
    parser.add_argument("question")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "examples" / "rules.json"
    rules = json.loads(path.read_text(encoding="utf-8"))
    for rule in rules:
        rule["score"] = lexical_score(args.question, rule["title"] + " " + rule["text"])
    for rule in sorted(rules, key=lambda item: -item["score"]):
        if rule["score"] > 0:
            print(f"{rule['score']:.2f}  {rule['title']}  {rule['text']}")
    if not any(rule["score"] > 0 for rule in rules):
        print("일치하는 조항이 없습니다.")


if __name__ == "__main__":
    main()
