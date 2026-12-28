import argparse
import subprocess
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import ssgetpy

start_time = datetime.now()
print(f"Begin: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

parser = argparse.ArgumentParser()
parser.add_argument('--input', type=str, required = True) 
parser.add_argument('--output', type=str, required = True) 
args = parser.parse_args()

with open(args.input, 'r') as file:
    names = [line.strip().replace('.mtx', '') for line in file.readlines() if line.strip()]

total = len(names)
print(f'{total} graphs detected')

output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)

# Reclaim interrupted downloads before starting another large transfer.
# Only remove archives belonging to graphs in this input list.
for entry in names:
    archive = output / f"{Path(entry).name}.tar.gz"
    if archive.is_file() and not archive.is_symlink():
        archive.unlink()
        print(f"Removed leftover archive: {archive.name}", flush=True)

for index, name in enumerate(names, start=1):
    progress = f"[{index}/{total}]"
    # Get search results
    if '/' in name:
        group, name = name.split('/')[-2:]
        results = ssgetpy.search(name=name, group=group)
    else:
        results = ssgetpy.search(name=name)

    # Nothing was found
    if not results:
        print(f"{progress} NOT FOUND: {name}")
        continue

    exact = [r for r in results if r.name == name]
    # Results were found, but none is an exact match
    if not exact:
        print(f"{progress} NOT FOUND (no exact match): {name}")
        continue

    match = exact[0]

    # Skip if already existing
    extracted_path = output / match.name
    if extracted_path.exists():
        print(f"{progress} SKIPPING (already exists): {match.name}")
        continue

    # Build URL and download
    url = f"https://sparse.tamu.edu/MM/{match.group}/{match.name}.tar.gz"
    print(f"{progress} Downloading {match.name} from {url}", flush=True)
    try:
        # An unnamed file releases its space even if the process is killed.
        with TemporaryFile(dir=output) as archive, TemporaryDirectory(dir=output) as temp:
            subprocess.run(["curl", "-fsSL", url], stdout=archive,
                           stderr=subprocess.PIPE, text=True, check=True)
            archive.seek(0)
            subprocess.run(["tar", "-xzf", "-", "-C", temp], stdin=archive,
                           capture_output=True, text=True, check=True)
            # Only a complete extraction should trigger SKIPPING on the next run.
            (Path(temp) / match.name).rename(extracted_path)
    except subprocess.CalledProcessError as error:
        message = " ".join(error.stderr.splitlines())
        print(f"{progress} FAILED: {name} — {message}")
    except OSError as error:
        print(f"{progress} FAILED: {name} — {error}")

end_time = datetime.now()
print(f"End: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Elapsed: {end_time - start_time}")


