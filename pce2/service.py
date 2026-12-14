"""Non-billable availability checks for the configured provider."""
import argparse
import urllib.request
import urllib.error
from pathlib import Path

from rhca.llm import model_info, provider
from rhca.util import write_json


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("base",type=Path)
    args=cli.parse_args()
    options=provider()
    try:
        info=model_info(options)
    except Exception:
        try:
            with urllib.request.urlopen(options.models_endpoint,timeout=20) as response:
                print("public endpoint HTTP",response.status)
        except urllib.error.HTTPError as error:
            print("public endpoint HTTP",error.code)
        except urllib.error.URLError as error:
            print("network error",type(error.reason).__name__,getattr(error.reason,"errno",None),
                  getattr(error.reason,"verify_message",None))
        raise
    write_json(args.base / "catalog.json",{"model":info,"effort":options.reasoning_effort,"thinking":options.thinking})
    print("verified model",info,flush=True)
