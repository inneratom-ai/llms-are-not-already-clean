"""Workflow-script generator for the Part 2 label study, as used to make every labelling, judging, detection and second-look
run (see PROCEDURE.md). Plain JavaScript for Claude Code's workflow feature, one file per phase, each at most 400 KB (parts
<phase>-p1.js, -p2.js, ... when larger). No TypeScript, no Date / Math.random, no file access; meta is a pure literal. Every
prompt already starts with the no-tool sentence (prompts/labeller.txt, prompts/judge.txt, prompts/detect.txt,
prompts/second_look.txt).

python make_workflow.py --batches batches_<phase>.json [--outdir workflow] [--limit 400000]
                        [--name-prefix study --desc-prefix "Label study"] [--skip-done labels.jsonl --tag r1]

--batches is a JSON file {"phase": ..., "kind": "label" | "judge" | "detect" | "second", "schema": "prompts/<schema>.json",
"batches": [{"id": ..., "items": [<set or call ids>], "prompt": <the full prompt text>}, ...]}. In the study every label batch
held one set (one isolated agent per set). Writes the .js files and <phase>_workflow.json (file names, sha256, batch ids per
file). Parts are packed automatically (any number of batches; each part at most --limit bytes). Resume by item id: --skip-done
drops every batch whose items are all valid in the given collector file(s) (JSONL records with item_id and valid), and --tag
names the new parts so earlier ones are kept. Every part is read back before it is written: its JavaScript string values must
equal the ids and prompts byte for byte (roundtrip()).

This is the study's file with only this docstring and the default --outdir and name prefix changed. The name and description
prefixes change only the script's meta line (a display name), never the prompts, the schema or the agent() call. With the
study's own name prefix it regenerated the 37 production scripts of the main labelling run byte for byte; with any other
prefix only the meta line differs. The two scripts of the second-model spot check were the same except for model: 'fable' in
the agent() options.
"""
import argparse, hashlib, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
NO_TOOL = "Do not use any tool except the structured output tool; everything you need is below."


import unicodedata
CF = re.compile("[\x7f-\x9f" + "".join(re.escape(chr(c)) for c in range(0x110000) if unicodedata.category(chr(c)) == "Cf") + "]")


def _utf16(ch):
    b = ch.encode("utf-16-be"); return [int.from_bytes(b[i:i + 2], "big") for i in range(0, len(b), 2)]


def js_str(s):
    """a JSON string literal is a valid JavaScript string literal once U+2028 and U+2029 are escaped."""
    out = json.dumps(s, ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    # C0/C1 controls and DEL as \uXXXX escapes (the approval prompt cannot show them); the JS string value is unchanged
    # C1 controls, DEL and every Unicode format character (category Cf: bidi controls, zero-width marks) as \\uXXXX escapes;
    # the JS string value is unchanged
    return CF.sub(lambda m: "".join("\\u%04x" % u for u in _utf16(m.group(0))), out)


def script(name, desc, phase, schema, batches):
    lines = [f"export const meta = {{ name: {js_str(name)}, description: {js_str(desc)}, phases: [{{ title: {js_str(phase)} }}] }}",
             f"const SCHEMA = {json.dumps(schema, separators=(',', ':'))}",
             "const B = ["]
    lines += [f"  {{ id: {js_str(b['id'])}, prompt: {js_str(b['prompt'])} }}," for b in batches]
    lines += ["]",
              f"const r = await parallel(B.map(b => () => agent(b.prompt, {{ label: b.id, phase: {js_str(phase)}, schema: SCHEMA, agentType: 'web-fetch', model: 'opus', effort: 'medium' }})))",
              "return { batches: B.length, returned: r.filter(Boolean).length }", ""]
    return "\n".join(lines)


LINE = re.compile(r'^  \{ id: (".*?"), prompt: (".*") \},$')


def roundtrip(js, batches):
    """the JavaScript string values of the B array, read back with a JSON parser (the literals are JSON strings with \\uXXXX escapes),
    must equal the batches' ids and prompts byte for byte; returns the number of entries checked."""
    got = [LINE.match(l) for l in js.split("\n") if l.startswith("  { id: ")]
    assert len(got) == len(batches) and all(got), "B array shape"
    for m, b in zip(got, batches):
        assert json.loads(m.group(1)) == b["id"] and json.loads(m.group(2)).encode() == b["prompt"].encode(), b["id"]
    return len(got)


def pack(batches, phase, schema, limit):
    """greedy parts in batch order: a batch joins the current part unless the part would exceed `limit` bytes (sizes summed
    incrementally; the same partition as building each trial script, with the 40/60-character placeholder name and description)."""
    head = len(script("x" * 40, "y" * 60, phase, schema, []).encode())
    groups, size = [[]], head
    for b in batches:
        add = len(f"  {{ id: {js_str(b['id'])}, prompt: {js_str(b['prompt'])} }},".encode()) + 1
        if groups[-1] and size + add > limit:
            groups.append([]); size = head
        groups[-1].append(b); size += add
    return groups


def done_ids(paths):
    ids = set()
    for p in paths or []:
        for line in open(p):
            r = json.loads(line)
            if r.get("valid"):
                ids.add(r["item_id"])
    return ids


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--batches", required=True); ap.add_argument("--outdir", default=f"{HERE}/workflow")
    ap.add_argument("--limit", type=int, default=400000)
    ap.add_argument("--name-prefix", default="study"); ap.add_argument("--desc-prefix", default="Label study pilot")
    ap.add_argument("--skip-done", action="append", help="resume: a collector labels_/judgements_*.jsonl; batches whose items are all valid there are left out")
    ap.add_argument("--tag", help="resume: file and meta suffix for this generation (e.g. r1), so earlier parts are not overwritten")
    a = ap.parse_args()
    rec = json.load(open(a.batches)); phase = rec["phase"]; schema = json.load(open(f"{HERE}/{rec['schema']}"))
    kind = {"label": "labelling", "detect": "detection", "second": "second-look"}.get(rec["kind"], "judging"); short = phase.replace("pilot-", "")
    done = done_ids(a.skip_done); batches = [b for b in rec["batches"] if not (done and all(i in done for i in b["items"]))]
    for b in batches:
        assert b["prompt"].startswith(NO_TOOL), b["id"]
    os.makedirs(a.outdir, exist_ok=True); stem = phase + (f"-{a.tag}" if a.tag else ""); sshort = short + (f"-{a.tag}" if a.tag else "")
    whole = script(f"{a.name_prefix}-{sshort}", f"{a.desc_prefix}, {kind} batches", phase, schema, batches)
    if len(whole.encode()) <= a.limit:
        parts = [(f"{stem}.js", whole, batches)]
    else:
        parts = []
        for k, g in enumerate(pack(batches, phase, schema, a.limit), 1):
            s = script(f"{a.name_prefix}-{sshort}-p{k}", f"{a.desc_prefix}, {kind} batches (part {k})", phase, schema, g)
            assert len(s.encode()) <= a.limit, (k, len(s.encode()))
            parts.append((f"{stem}-p{k}.js", s, g))
    out = dict(phase=phase, tag=a.tag, skipped_done_batches=len(rec["batches"]) - len(batches), files=[])
    for fn, s, g in parts:
        roundtrip(s, g)
        open(f"{a.outdir}/{fn}", "w").write(s)
        f = dict(file=os.path.relpath(f"{a.outdir}/{fn}", HERE), bytes=len(s.encode()), sha256=hashlib.sha256(s.encode()).hexdigest(), batches=[b["id"] for b in g])
        if a.tag or a.skip_done:
            f["items"] = [i for b in g for i in b["items"]]
        out["files"].append(f)
    json.dump(out, open(f"{a.outdir}/{stem}_workflow.json", "w"), indent=1)
    print(json.dumps(dict(phase=phase, files=len(out["files"]), batches=len(batches), skipped_done_batches=out["skipped_done_batches"],
                          max_bytes=max(f["bytes"] for f in out["files"])), indent=1))


if __name__ == "__main__":
    main()
