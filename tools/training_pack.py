"""Which files of the workspace do these experiments need? The list for copying them to a cloud GPU.

    python -m tools.training_pack merged_190k_tags merged_190k_tags_fixed_directions \\
        --also data/vizina_eval.csv > pack.txt
    python -m tools.training_pack --everything > pack.txt
    rsync -a --files-from=pack.txt "$STRNADI_WS/" user@host:/workspace/strnadi-ml/

The whole audio cache is 140 GB; one experiment reads a part of it. The list holds, relative to
the workspace: every table named in the experiments' `TrainSettings` (labelled table, extra
tables, noise / species / song banks), every cached recording those tables point to (their `npy`
column) and `data/duplicate_recordings.csv`. `--also` adds tables that only an evaluation reads
(`evaluation.element_frames` needs `data/vizina_eval.csv`).

The settings are read from the experiment's source without importing it, so the tool needs
neither torch nor a GPU. The tables hold absolute paths under the workspace they were built in
(`--built-in`, default: the first path found); on the other machine either mount the copy at that
same path or run `python -m tools.relocate_workspace`.

`--everything` lists the whole dataset instead: all of `audio32k/` and `data/` (140 GB), so that
any later experiment finds its files. `data/meta/` is left out unless `--with-meta` is given: it
holds the observers' names from the project database and no training reads it.

The summary (files, gigabytes, anything missing) goes to stderr, the list to stdout.
"""

import argparse
import ast
import csv
import os
import sys

from config import WS

EXPERIMENT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments'
)
#: `TrainSettings` arguments that name a file of the workspace.
FILE_SETTINGS = (
    'labelled_table',
    'unlabelled_table',
    'bag_table',
    'noise_bank',
    'species_bank',
    'song_bank',
)
ALWAYS = ('data/duplicate_recordings.csv',)


def settings_files(experiment):
    """Workspace files named in the `TrainSettings(...)` call of an experiment script."""
    with open(os.path.join(EXPERIMENT_DIR, f'{experiment}.py')) as file:
        tree = ast.parse(file.read())
    files = []
    for node in ast.walk(tree):
        is_settings = isinstance(node, ast.Call) and getattr(node.func, 'id', '') == 'TrainSettings'
        if not is_settings:
            continue
        for keyword in node.keywords:
            try:
                value = ast.literal_eval(keyword.value)
            except ValueError:
                continue  # not a literal: nothing this tool can follow
            if keyword.arg in FILE_SETTINGS and value:
                files.append(value)
            elif keyword.arg == 'extra_tables':
                files.extend(value)
    if not files:
        sys.exit(f'{experiment}: no TrainSettings(...) with literal file names found')
    return files


def recordings_of(table_path):
    """The cached recordings (`npy` column) a table points to."""
    with open(table_path, newline='') as file:
        reader = csv.DictReader(file)
        if 'npy' not in (reader.fieldnames or []):
            return set()
        return {row['npy'] for row in reader if row['npy']}


def pack_files(experiments=(), also=(), built_in=None):
    """Files the experiments need: ({workspace-relative path: bytes}, [missing], built_in)."""
    named = list(ALWAYS) + list(also)
    for experiment in experiments:
        named.extend(settings_files(experiment))

    files, missing = {}, []
    for name in dict.fromkeys(named):  # in order, without repeats
        path = name if os.path.isabs(name) else os.path.join(WS, name)
        if not os.path.exists(path):
            if name not in ALWAYS:
                missing.append(name)
            continue
        files[os.path.relpath(path, WS)] = os.path.getsize(path)
        if not path.endswith('.csv'):
            continue
        for recording in recordings_of(path):
            if built_in is None:
                built_in = recording.split('/audio32k/')[0] if '/audio32k/' in recording else WS
            relative = os.path.relpath(recording, built_in)
            local = os.path.join(WS, relative)
            if relative.startswith('..') or not os.path.exists(local):
                missing.append(recording)
            else:
                files[relative] = os.path.getsize(local)
    return files, missing, built_in or WS


def all_files(with_meta=False):
    """The whole dataset: every file under audio32k/ and data/ ({relative path: bytes})."""
    files = {}
    for top in ('audio32k', 'data'):
        for directory, _, names in os.walk(os.path.join(WS, top)):
            relative_directory = os.path.relpath(directory, WS)
            if not with_meta and (relative_directory + '/').startswith('data/meta/'):
                continue
            for name in names:
                if name.endswith('.before_relocate'):
                    continue
                path = os.path.join(directory, name)
                if os.path.isfile(path):
                    files[os.path.join(relative_directory, name)] = os.path.getsize(path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('experiments', nargs='*')
    parser.add_argument('--also', nargs='*', default=[], help='further tables (evaluation only)')
    parser.add_argument('--built-in', default=None, help='workspace path the tables were built in')
    parser.add_argument('--everything', action='store_true', help='all of audio32k/ and data/')
    parser.add_argument('--with-meta', action='store_true', help='with data/meta/ (personal data)')
    arguments = parser.parse_args()

    if arguments.everything:
        files, missing, built_in = all_files(arguments.with_meta), [], WS
    elif arguments.experiments:
        files, missing, built_in = pack_files(
            arguments.experiments, arguments.also, arguments.built_in
        )
    else:
        parser.error('name the experiments, or pass --everything')

    for relative in sorted(files):
        print(relative)
    total = sum(files.values())
    print(
        f'{len(files)} files, {total / 1e9:.1f} GB under {WS} '
        f'(tables built in {built_in}); missing: {len(missing)}',
        file=sys.stderr,
    )
    for name in missing[:20]:
        print(f'  missing: {name}', file=sys.stderr)
    if missing:
        sys.exit(1)


if __name__ == '__main__':
    main()
