"""Retry a catalogue read on the allocated node, without asking for generation."""
import argparse
from pathlib import Path
import time

from rhca.llm import LLMError, model_info, provider
from rhca.util import write_json

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("base",type=Path)
    args = cli.parse_args()
    p = provider()
    for attempt in range(1,21):
        try:
            result = model_info(p)
        except LLMError as problem:
            print("catalog",attempt,type(problem).__name__,str(problem)[:125],flush=True)
            if not problem.transient or attempt==20:
                raise
            time.sleep(90)
            continue
        write_json(args.base/"catalog.json", {"model":result, "effort":p.reasoning_effort,"thinking":p.thinking})
        print("catalog verified", result,flush=True)
        break
