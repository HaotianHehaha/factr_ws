#!/usr/bin/env python3
import argparse
import glob
import json
import os
import warnings
from typing import Dict, List, Optional

import cv2


def _gather_mp4_files(inputs: List[str]) -> List[str]:
    files: List[str] = []
    for item in inputs:
        if os.path.isfile(item):
            if item.lower().endswith('.mp4'):
                files.append(os.path.abspath(item))
            continue
        if not os.path.isdir(item):
            raise FileNotFoundError(f'Input path not found: {item}')
        files.extend(glob.glob(os.path.join(item, '**', '*.mp4'), recursive=True))
    files = sorted(set(os.path.abspath(path) for path in files))
    if not files:
        raise FileNotFoundError(f'No .mp4 files found in: {inputs}')
    return files


def _try_import_imageio():
    try:
        import imageio.v2 as imageio  # type: ignore

        return imageio
    except Exception:
        return None


def _check_with_cv2(path: str) -> Dict[str, object]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {
            'backend': 'cv2',
            'open_ok': False,
            'meta_frame_count': None,
            'fps': None,
            'readable_frame_count': 0,
            'first_frame_ok': False,
            'last_frame_seek_ok': False,
            'read_error_frame': 0,
        }

    meta_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    first_frame_ok, _ = cap.read()
    readable = 1 if first_frame_ok else 0
    read_error_frame: Optional[int] = None
    while first_frame_ok:
        first_frame_ok, _ = cap.read()
        if first_frame_ok:
            readable += 1
        else:
            read_error_frame = readable
            break

    last_frame_seek_ok = False
    if meta_frame_count > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, meta_frame_count - 1)
        last_frame_seek_ok, _ = cap.read()

    cap.release()
    return {
        'backend': 'cv2',
        'open_ok': True,
        'meta_frame_count': meta_frame_count,
        'fps': fps,
        'readable_frame_count': readable,
        'first_frame_ok': readable > 0,
        'last_frame_seek_ok': bool(last_frame_seek_ok),
        'read_error_frame': read_error_frame,
    }


def _filter_relevant_imageio_warnings(warning_messages: List[str]) -> List[str]:
    relevant_patterns = [
        'bytes wanted but 0 bytes read',
        'using the last valid frame instead',
        'error while decoding',
        'invalid data found',
        'corrupt',
        'truncated',
        'partial file',
    ]
    filtered = []
    for message in warning_messages:
        lowered = message.lower()
        if any(pattern in lowered for pattern in relevant_patterns):
            filtered.append(message)
    return filtered


def _check_with_imageio(path: str, imageio) -> Dict[str, object]:
    warning_messages: List[str] = []
    frame_count = 0
    open_ok = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        reader = None
        try:
            reader = imageio.get_reader(path)
            open_ok = True
            for _ in reader:
                frame_count += 1
        finally:
            if reader is not None:
                reader.close()
        for item in caught:
            warning_messages.append(str(item.message))

    relevant_warnings = _filter_relevant_imageio_warnings(warning_messages)
    return {
        'backend': 'imageio',
        'open_ok': open_ok,
        'warning_count': len(warning_messages),
        'relevant_warning_count': len(relevant_warnings),
        'warnings': warning_messages,
        'relevant_warnings': relevant_warnings,
        'readable_frame_count': frame_count,
    }


def _summarize_result(path: str, cv2_result: Dict[str, object], imageio_result: Optional[Dict[str, object]]) -> Dict[str, object]:
    size_bytes = os.path.getsize(path)
    meta_frame_count = cv2_result.get('meta_frame_count')
    readable_frame_count = cv2_result.get('readable_frame_count')
    issues: List[str] = []

    if not cv2_result.get('open_ok', False):
        issues.append('cv2_open_failed')
    if meta_frame_count is None or int(meta_frame_count) <= 0:
        issues.append('missing_frame_count')
    if cv2_result.get('open_ok', False) and readable_frame_count != meta_frame_count:
        issues.append('cv2_frame_count_mismatch')
    if cv2_result.get('open_ok', False) and meta_frame_count and not cv2_result.get('last_frame_seek_ok', False):
        issues.append('cv2_last_frame_seek_failed')

    if imageio_result is not None:
        imageio_readable = int(imageio_result.get('readable_frame_count', 0))
        if imageio_readable != readable_frame_count:
            issues.append('imageio_cv2_count_mismatch')
        if imageio_result.get('relevant_warning_count', 0):
            issues.append('imageio_warning')
    else:
        imageio_readable = None

    return {
        'path': path,
        'size_bytes': size_bytes,
        'meta_frame_count': meta_frame_count,
        'fps': cv2_result.get('fps'),
        'cv2_readable_frame_count': readable_frame_count,
        'cv2_read_error_frame': cv2_result.get('read_error_frame'),
        'cv2_last_frame_seek_ok': cv2_result.get('last_frame_seek_ok'),
        'imageio_available': imageio_result is not None,
        'imageio_readable_frame_count': imageio_readable,
        'imageio_warning_count': None if imageio_result is None else imageio_result.get('warning_count', 0),
        'imageio_relevant_warning_count': None if imageio_result is None else imageio_result.get('relevant_warning_count', 0),
        'imageio_warnings': [] if imageio_result is None else imageio_result.get('warnings', []),
        'imageio_relevant_warnings': [] if imageio_result is None else imageio_result.get('relevant_warnings', []),
        'issues': issues,
        'ok': len(issues) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Check MP4 files for read/integrity issues')
    parser.add_argument('input', nargs='+', help='One or more .mp4 files or directories')
    parser.add_argument('--limit', type=int, default=None, help='Only inspect the first N files')
    parser.add_argument('--output-json', default=None, help='Optional JSON output path')
    parser.add_argument(
        '--only-problems',
        action='store_true',
        help='Only print files with detected issues',
    )
    args = parser.parse_args()

    mp4_files = _gather_mp4_files(args.input)
    if args.limit is not None:
        mp4_files = mp4_files[: args.limit]

    imageio = _try_import_imageio()
    results: List[Dict[str, object]] = []

    for idx, path in enumerate(mp4_files, start=1):
        cv2_result = _check_with_cv2(path)
        imageio_result = _check_with_imageio(path, imageio) if imageio is not None else None
        result = _summarize_result(path, cv2_result, imageio_result)
        results.append(result)

        if args.only_problems and result['ok']:
            continue

        issue_text = 'ok' if result['ok'] else ','.join(result['issues'])
        print(
            f'[{idx}/{len(mp4_files)}] {issue_text} | '
            f'frames={result["cv2_readable_frame_count"]}/{result["meta_frame_count"]} | '
            f'last_seek={int(bool(result["cv2_last_frame_seek_ok"]))} | '
            f'imageio_warn={result["imageio_warning_count"]} | '
            f'imageio_relevant_warn={result["imageio_relevant_warning_count"]} | '
            f'{path}'
        )

        warnings_list = result['imageio_relevant_warnings']
        if warnings_list:
            print(f'  warning: {warnings_list[0]}')

    bad_results = [item for item in results if not item['ok']]
    print()
    print(
        f'Checked {len(results)} files | '
        f'problems={len(bad_results)} | '
        f'imageio_available={imageio is not None}'
    )

    if args.output_json:
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f'Wrote report: {args.output_json}')


if __name__ == '__main__':
    main()
