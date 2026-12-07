"""Verify each native checkpoint's offline tokenizer and account for the completed segment."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def verify(root, group, step):
    output=root/"training"/group
    receipts=output/"paired_receipts"
    gate=json.loads((receipts/f"gate_{step}.json").read_text())
    model=output/"checkpoints"/f"{step:06d}"/"pretrained_model"
    config=json.loads((root/f"{group}_TRAIN_CONFIG.json").read_text())
    pre=json.loads((model/"policy_preprocessor.json").read_text())
    post=json.loads((model/"policy_postprocessor.json").read_text())
    tokenizer_dir=model/"tokenizer"
    assert tokenizer_dir.is_dir() and (model/"model.safetensors").stat().st_size > 1_000_000
    tokenizer=AutoTokenizer.from_pretrained(str(tokenizer_dir),local_files_only=True)
    original=AutoTokenizer.from_pretrained(config["policy"]["text_tokenizer_name"],local_files_only=True)
    sentences=["Grasp the bottle at 5 N.\n", "Grasp the toy at 3 N.\n"]
    tokens=tokenizer(sentences,padding=True)["input_ids"]
    assert tokens == original(sentences,padding=True)["input_ids"]
    assert (model/"train_config.json").is_file()
    assert "relative_actions_processor" in json.dumps(pre)
    assert "absolute_actions_processor" in json.dumps(post)
    rows = [json.loads(line) for line in (receipts/gate["trace"]).read_text().splitlines()]
    assert rows[-1]["step"] == step
    dest=receipts/f"tokenizer_{step}.json"
    dest.write_text(json.dumps({"passed":True,"checkpoint":str(model),"local_tokenizer":str(tokenizer_dir),
                               "compared_to":config["policy"]["text_tokenizer_name"],"sentences":sentences,
                               "tokens":tokens,"micro_batches_in_segment":len(rows)},indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("group",choices=["A6","A7"])
    cli.add_argument("step",type=int,choices=[50,300,500])
    args=cli.parse_args()
    verify(args.root,args.group,args.step)

