"""Recompute the published MM09 force phases without simulation or network access.

From a repository checkout:
    python reports/mm10_replan_20261211/check_force_phase.py --check

For a review checkout without the published waves:
    python reports/mm10_replan_20261211/check_force_phase.py --wave-dir audit --check

--wave-dir accepts the original filenames directly or below subdirectories. Source
Git blob identities are checked before reading arrays. Output uses repository paths.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

REPORT = Path(__file__).resolve().parent
SOURCES = (
    (
        'hybrid-0069',
        'results/multimodal/mm09_20261210/batches/0003065-0003131/film-hybrid-0069-loads.npz',
        '1d8dd589eb7d80ae198ed03682fb8fbbbf07de09',
    ),
    (
        'visible-0069',
        'results/multimodal/mm09_20261210/batches/0005774-0005850/film-visible-0069-loads.npz',
        'd1bdf468493de06667975d5924a0a652971beecc',
    ),
)


def source_bytes(repo_root, wave_dir, relative, expected_blob):
    candidates = [repo_root / relative]
    if wave_dir is not None:
        candidates.extend([wave_dir / relative, wave_dir / Path(relative).name])
        if wave_dir.exists():
            candidates.extend(sorted(wave_dir.rglob(Path(relative).name)))
    seen = set()
    mismatches = []
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        data = path.read_bytes()
        actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if actual == expected_blob:
            return path, data
        mismatches.append(str(path))
    if mismatches:
        raise ValueError('Published source identity differs for ' + relative + ': ' + ', '.join(mismatches))
    raise FileNotFoundError('Missing published wave ' + relative + '. Supply its original file using --wave-dir.')


def recompute(repo_root, wave_dir):
    result = {
        'source_commit': '5845e604a1157bf8d4a50477df1bf4da4126469c',
        'dt_s': 0.002,
        'control_substeps': 10,
        'schema': ['phase', 'tcp_m', 'jaw_m', 'net_N', 'left_N', 'right_N', 'xy_m', 'yaw_deg'],
        'note': 'Rows are 0-based solved physical substeps. Row i is after step i+1. Endpoint is right-censored by the original failure threshold and is not an interior local maximum. Same draw with two handoff methods is paired evidence, not independent environments.',
        'peak_definition': {'minimum_prominence_N': 1.0, 'minimum_distance_substeps': 5, 'tail_substeps': 125},
        'cases': {},
    }
    for name, relative, expected_blob in SOURCES:
        path, data = source_bytes(repo_root, wave_dir, relative, expected_blob)
        with np.load(path, allow_pickle=False) as archive:
            wave = archive['wave']
        if wave.ndim != 2 or wave.shape[1] != 8 or not np.isfinite(wave).all():
            raise ValueError('Invalid force table ' + relative)
        force = wave[:, 3]
        count = len(wave)
        start = count - 125
        indices, properties = find_peaks(force[start:], prominence=1.0, distance=5)
        indices += start
        block_starts = np.arange((count - 1) // 10 - 12, (count - 1) // 10) * 10
        blocks = force[block_starts[:, None] + np.arange(10)]
        opening = np.flatnonzero(wave[:, 0] == 4)
        opening_indices, _ = find_peaks(force[opening[0]:], prominence=1.0, distance=5)
        opening_indices += opening[0]
        result['cases'][name] = {
            'file': relative,
            'git_blob': expected_blob,
            'sha256': hashlib.sha256(data).hexdigest(),
            'n': count,
            'end_s': count * 0.002,
            'opening_first_row0': int(opening[0]),
            'opening_first_sample_s': (int(opening[0]) + 1) * 0.002,
            'last_sample': wave[-1].tolist(),
            'last250ms': {
                'first_row0': start,
                'local_peak_rows0': indices.tolist(),
                'local_peak_times_s': ((indices + 1) * 0.002).tolist(),
                'local_peak_N': force[indices].tolist(),
                'local_peak_prominence_N': properties['prominences'].tolist(),
                'peak_interval_ms': (np.diff(indices) * 2).tolist(),
                'peak_phase_row0_mod10': (indices % 10).tolist(),
                'last_endpoint_phase_row0_mod10': (count - 1) % 10,
            },
            'last12_complete_control_intervals': {
                'start_rows0': block_starts.tolist(),
                'maximum_phase': blocks.argmax(1).tolist(),
                'maximum_N': blocks.max(1).tolist(),
                'mean_force_by_substep_N': blocks.mean(0).tolist(),
                'median_force_by_substep_N': np.median(blocks, axis=0).tolist(),
            },
            'opening_all': {
                'strong_local_peak_count': len(opening_indices),
                'at_first_substep': int((opening_indices % 10 == 0).sum()),
                'peaks_ms_intervals': (np.diff(opening_indices) * 2).tolist(),
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=REPORT.parents[1])
    parser.add_argument('--wave-dir', type=Path)
    parser.add_argument('--output', type=Path, default=REPORT / 'force_phase.json')
    parser.add_argument('--check', action='store_true', help='Compare with saved JSON without writing it.')
    args = parser.parse_args()
    evidence = recompute(args.repo_root, args.wave_dir)
    if args.check:
        saved = json.loads(args.output.read_text())
        if saved != evidence:
            raise ValueError('Recomputed evidence differs from ' + str(args.output))
        print('Verified published wave identities and all saved force-phase evidence.')
    else:
        args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n')
        print('Wrote ' + str(args.output))
    for name, case in evidence['cases'].items():
        tail = case['last250ms']
        print(name, 'interior strong peaks', len(tail['local_peak_rows0']),
              'intervals ms', tail['peak_interval_ms'],
              'terminal N', case['last_sample'][3])


if __name__ == '__main__':
    main()
