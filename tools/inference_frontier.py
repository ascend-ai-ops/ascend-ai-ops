"""Rebuild the limited MLPerf selection, without running any model or submitting any data."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
from urllib.request import urlopen

REV = "6623c6c8bac460c46a8768ac261bc0889c9c7f13"
SUMMARY = "87980a2dfba85139ca806b63634305bcbc4ad6803bf2d520351e022ba905065a"
ROOT = "https://raw.githubusercontent.com/mlcommons/inference_results_v6.1/" + REV + "/"
MODEL = ("deepseek-r1", "gpt-oss-120b", "llama2-70b-99.9", "llama3.1-8b")
PLATFORM = "GB300-NVL72_GB300-288GB_aarch64x72_TRT"


def read(cache, name, path):
    if cache:
        return (cache / name).read_bytes()
    with urlopen(ROOT + path, timeout=45) as response:
        return response.read()


def latency(raw, row):
    values = {}
    for line in raw.decode().splitlines():
        key, sep, value = line.partition(":")
        if sep:
            values[key.strip()] = value.strip()
    tokens = float(values["Completed tokens per second"])
    if values["Result is"] != "VALID" or abs(tokens/float(row["Result"])-1) > 0.00001:
        raise ValueError("performance log disagrees with summary")
    fields = dict(limit_ttft="ttft_latency", limit_tpot="tpot_latency",
                  p99_ttft="99.00 percentile first token latency",
                  p99_tpot="99.00 percentile time to output token",
                  p99_request="99.00 percentile latency")
    return dict(samples_s=values["Completed samples per second"],
                **{k+"_ms": int(values[v+" (ns)"])/1e6 for k,v in fields.items()},
                log_sha256=sha256(raw).hexdigest())


def build(cache):
    data = read(cache, "ml.csv", "summary.csv")
    if sha256(data).hexdigest() != SUMMARY:
        raise ValueError("unexpected summary revision")
    pool = [r for r in csv.DictReader(io.StringIO(data.decode()))
            if r["version"] == "v6.1" and r["Division"] == "closed" and r["SystemType"] == "datacenter"
            and r["Units"] == "Tokens/s" and r["errors"] == "0" and int(r["total_accelerators"] or 0) > 0]
    def total(r):
        return float(r["Result"])
    def per_device(r):
        return total(r)/int(r["total_accelerators"])
    for model in MODEL:
        for scenario in ("Server", "Offline", "Interactive"):
            group = [r for r in pool if r["MlperfModel"] == model and r["Scenario"] == scenario
                     and (scenario == "Interactive" or r["inferred"] == "0")]
            available = [r for r in group if r["Availability"] == "available"]
            selections = [("system", max(available, key=total)),
                          ("mean_per_device", max(available, key=per_device))]
            if model in MODEL[:2] and scenario != "Offline":
                pair, = [r for r in available if r["Organization"] == "NVIDIA" and r["Platform"] == PLATFORM]
                selections.append(("same_platform",pair))
            if model == MODEL[0] and scenario == "Interactive":
                preview, = [r for r in group if r["Availability"] == "preview" and r["Organization"]=="NVIDIA"]
                selections.append(("preview_only",preview))
            for why, r in selections:
                path = r["Location"].removeprefix("./") + "/mlperf_log_summary.txt"
                result = dict(model=model, scenario=scenario, selection=why,
                              available_rows=len(available), status=r["Availability"],
                              organization=r["Organization"], platform=r["Platform"],
                              accelerator=r["accelerator_model_name"], devices=r["total_accelerators"],
                              weights=r["weight_data_types"], inferred=r["inferred"],
                              tokens_s=round(total(r), 2), mean_per_device=round(per_device(r), 2),
                              log_url=ROOT+path)
                if why == "same_platform":
                    result.update(latency(read(cache, model+scenario+".txt", path), r))
                yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="Use local ml.csv and four <model><scenario>.txt files only")
    parser.add_argument("--output", type=Path, default=Path("inference-frontier.csv"))
    args = parser.parse_args()
    rows = list(build(args.cache))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(k for row in rows for k in row), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
