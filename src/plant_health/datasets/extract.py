"""Extract only official archive members into manifest-matched project paths."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import json
import os
import shutil
import threading
import zipfile
from plant_health.paths import DOWNLOADS, MANIFESTS, METADATA, RAW, ROOT

LOCAL = threading.local()


def open_archive(source):
    LOCAL.archive = zipfile.ZipFile(source)


def extract_member(item):
    info, target, reusable = item
    if reusable:
        return False
    temporary = target.with_name(target.name + ".extracting")
    with LOCAL.archive.open(info.filename) as input_stream, temporary.open("wb") as output:
        shutil.copyfileobj(input_stream, output, length=1024 * 1024)
    temporary.replace(target)
    return True


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["plantnet", "plantwild"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for dataset, archive in [("plantnet", "plantnet_300K.zip"), ("plantwild", "plantwild.zip")]:
        if args.dataset and args.dataset != dataset:
            continue
        source = DOWNLOADS / archive
        rows = list(csv.DictReader((MANIFESTS / f"{dataset}.csv").open()))
        expected = {r["path"].split("/", 1)[1]: r["path"] for r in rows}
        found = set()
        with zipfile.ZipFile(source) as zipped:
            jobs, targets = ([], set())
            for info in zipped.infolist():
                if info.is_dir():
                    continue
                parts = Path(info.filename).parts
                candidates = ["/".join(parts[i:]) for i in range(len(parts))]
                match = [name for name in candidates if name in expected]
                if match:
                    found.add(match[0])
                    target = RAW / expected[match[0]]
                elif parts[-1].endswith((".json", ".txt", ".csv")):
                    target = RAW / dataset / "official_metadata" / parts[-1]
                else:
                    continue
                if target in targets:
                    continue
                targets.add(target)
                jobs.append((info, target))
            wanted = {}
            for info, target in jobs:
                wanted.setdefault(target.parent, set()).add(target.name)

            def inventory(directory):
                directory.mkdir(parents=True, exist_ok=True)
                with os.scandir(directory) as entries:
                    sizes = {
                        entry.name: entry.stat().st_size
                        for entry in entries
                        if entry.name in wanted[directory]
                    }
                return (directory, sizes)

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                existing = dict(pool.map(inventory, wanted))
            jobs = [
                (info, target, existing[target.parent].get(target.name) == info.file_size)
                for info, target in jobs
            ]
            print(
                dataset,
                "directory inventory complete;",
                sum((item[2] for item in jobs)),
                "already complete members reused",
                flush=True,
            )
            written = 0
            with ThreadPoolExecutor(
                max_workers=args.workers,
                initializer=open_archive,
                initargs=(source,),
            ) as pool:
                for copied in pool.map(extract_member, jobs):
                    written += int(copied)
        if dataset == "plantwild":
            official = ROOT / str(RAW / "plantwild/official_metadata/trainval.txt")
            records = {}
            for line in official.read_text().splitlines():
                if line.strip():
                    name, label, mode = line.rsplit("=", 2)
                    records[int(label), Path(name.replace("\\", "/")).name] = {
                        1: "train",
                        2: "val",
                        0: "test",
                    }[int(mode)]
            for row in rows:
                assert records[int(row["class_id"]), Path(row["path"]).name] == row["split"]
        (METADATA / f"{dataset}_extraction.json").write_text(
            json.dumps(
                {
                    "official_archive": str(source),
                    "verified_images": len(found),
                    "split_check": (
                        "official trainval records"
                        if dataset == "plantwild"
                        else "official archive split directories"
                    ),
                },
                indent=2,
            )
        )
        print(dataset, len(found), "official paths matched", flush=True)


if __name__ == "__main__":
    main()
