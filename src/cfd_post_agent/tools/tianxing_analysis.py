"""
TianXing multibody dynamics case analysis.
Parses main.tdy (model definition) and result/ directory.
Returns a structured JSON summary.
"""
import json
import os
import re
from pathlib import Path
from xml.etree import ElementTree as ET

from sim_parse.core.read_office.read_office import read_office

try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


# ── main.tdy parser ─────────────────────────────────────────────────────

def _to_value(s: str):
    """Convert a string to int / float / str, preserving original case."""
    s = s.strip().strip('"')
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _quote_split(s: str) -> list[str]:
    """Split s by ',' but not inside double-quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quote = False
    for ch in s:
        if ch == '"':
            in_quote = not in_quote
            current.append(ch)
        elif ch == ',' and not in_quote:
            parts.append(''.join(current))
            current = []
        else:
            current.append(ch)
    if current:
        parts.append(''.join(current))
    return parts


def _parse_keyword_body(body: str) -> list:
    """
    Generic TDY line-body parser.
    Comma-splits (quote-aware), then:
      - token with '=' → {key: value}  (key/value case preserved)
      - token without '=' → plain value (int / float / str)
    """
    result = []
    for tok in _quote_split(body):
        tok = tok.strip()
        if not tok:
            continue
        if '=' in tok:
            k, v = tok.split('=', 1)
            result.append({k.strip(): _to_value(v)})
        else:
            result.append(_to_value(tok))
    return result


def _parse_kv_block(lines: list[str], start: int) -> dict:
    """
    Collect key=value pairs from a keyword block and its continuation lines.
    Continuation lines start with ','; stops at next non-continuation line.
    Original case is preserved.
    """
    buf = lines[start]
    i = start + 1
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith('!'):
            i += 1
            continue
        if s.startswith(','):
            buf += ' ' + s
            i += 1
        else:
            break

    result = {}
    for m in re.finditer(r',\s*([A-Za-z_]\w*)\s*=\s*("?[^,\s{}]+)"?', buf):
        k = m.group(1)          # keep original case
        v = m.group(2).strip('"')
        result[k] = _to_value(v)
    return result


def _parse_block_content(lines: list[str], start: int) -> tuple[str, dict]:
    """
    Parse a '{...}' block starting at `start`.
    Returns (block_name, {keyword: [parsed_body_arrays]}).
    Each inner keyword line is parsed with _parse_keyword_body.
    """
    header = lines[start].strip()
    after_slash = header.split('/', 1)[1] if '/' in header else header
    name = after_slash.split('{')[0].strip().split(',')[0].strip()

    content: dict[str, list] = {}
    brace_depth = 0
    i = start

    # Advance into the block (find and consume opening '{')
    while i < len(lines):
        s = lines[i].strip()
        brace_depth += s.count('{') - s.count('}')
        i += 1
        if brace_depth > 0:
            break

    # Parse every keyword line inside the block
    while i < len(lines) and brace_depth > 0:
        s = lines[i].strip()
        if not s or s.startswith('!'):
            i += 1
            continue
        brace_depth += s.count('{') - s.count('}')
        if brace_depth <= 0:
            break
        m = re.match(r'^([A-Za-z][A-Za-z0-9_]*)\s*/', s)
        if m:
            kw = m.group(1)
            body = s.split('/', 1)[1] if '/' in s else ''
            content.setdefault(kw, []).append(_parse_keyword_body(body))
        i += 1

    return name, content


def _parse_tdy(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()

    intpar: dict = {}
    parameters: dict = {}
    units_info: list = []
    accgrav: list = []
    keyword_counts: dict = {}
    brace_depth = 0
    femparts: list = []
    vfemparts: list = []
    rigidparts: list = []
    instances: list = []
    joints: list = []
    motions: list = []
    contacts: list = []
    springdampers: list = []
    sforces: list = []

    for i, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith('!'):
            continue

        if brace_depth > 0:
            brace_depth += s.count('{') - s.count('}')
            continue

        m = re.match(r'^([A-Za-z][A-Za-z0-9_]*)\s*/', s)
        if m:
            kw = m.group(1).upper()
            if kw == 'INTPAR':
                intpar = _parse_kv_block(lines, i)
                after_slash = s.split('/', 1)[1].strip() if '/' in s else ''
                first = after_slash.split()[0] if after_slash.strip() else ''
                if first:
                    intpar['METHOD'] = first
                # capture TYPE flag: first continuation line with no '=' at all
                j = i + 1
                while j < len(lines):
                    ls = lines[j].strip()
                    if not ls or ls.startswith('!'):
                        j += 1
                        continue
                    if ls.startswith(','):
                        flag_text = ls.lstrip(',').strip()
                        if flag_text and '=' not in flag_text:
                            intpar['TYPE'] = flag_text.split()[0]
                            break   # only the first such flag is the sim type
                        j += 1
                    else:
                        break
            elif kw == 'PARAMETER':
                parameters = _parse_kv_block(lines, i)
                parameters = {k: v for k,
                              v in parameters.items() if not k.isdigit()}
            elif kw == 'UNITS':
                units_info = _parse_keyword_body(
                    s.split('/', 1)[1] if '/' in s else s)
            elif kw == 'ACCGRAV':
                accgrav = _parse_keyword_body(
                    s.split('/', 1)[1] if '/' in s else s)
            elif kw == 'FEMPART':
                name, content = _parse_block_content(lines, i)
                femparts.append({"name": name, **content})
            elif kw == 'VFEMPART':
                name, content = _parse_block_content(lines, i)
                vfemparts.append({"name": name, **content})
            elif kw == 'RIGIDPART':
                name, content = _parse_block_content(lines, i)
                rigidparts.append({"name": name, **content})
            elif kw == 'INSTANCE':
                body = s.split('/', 1)[1] if '/' in s else s
                instances.append(_parse_keyword_body(body))
            elif kw == 'JOINT':
                body = s.split('/', 1)[1] if '/' in s else s
                joints.append(_parse_keyword_body(body))
            elif kw == 'MOTION':
                body = s.split('/', 1)[1] if '/' in s else s
                motions.append(_parse_keyword_body(body))
            elif kw == 'CONTACT_RIGID_RIGID':
                body = s.split('/', 1)[1] if '/' in s else s
                contacts.append(_parse_keyword_body(body))
            elif kw == 'SPRINGDAMPER':
                body = s.split('/', 1)[1] if '/' in s else s
                springdampers.append(_parse_keyword_body(body))
            elif kw == 'SFORCE':
                body = s.split('/', 1)[1] if '/' in s else s
                sforces.append(_parse_keyword_body(body))
            else:
                keyword_counts[kw] = keyword_counts.get(kw, 0) + 1

        brace_depth += s.count('{') - s.count('}')

    model = {
        "femparts": femparts,
        "vfemparts": vfemparts,
        "rigidparts": rigidparts,
        "instances": instances,
        "joints": joints,
        "motions": motions,
        "contacts": contacts,
        "springdampers": springdampers,
        "sforces": sforces,
        "fempart_count": len(femparts),
        "vfempart_count": len(vfemparts),
        "rigidpart_count": len(rigidparts),
        "instance_count": len(instances),
        "joint_count": len(joints),
        "motion_count": len(motions),
        "contact_count": len(contacts),
        "springdamper_count": len(springdampers),
        "sforce_count": len(sforces),
    }

    return {
        "intpar": intpar,
        "accgrav": accgrav,
        "parameters": parameters,
        "units": units_info,
        "model": model,
    }


# ── result/ parsers ─────────────────────────────────────────────────────

def _parse_overview(result_dir: Path) -> dict:
    p = result_dir / "overview.xml"
    if not p.exists():
        return {}
    root = ET.parse(str(p)).getroot()
    frames = root.findall('Frame')
    if not frames:
        return {}
    times = [float(f.get('time', 0)) for f in frames]
    return {
        "type": root.get('type', ''),
        "version": root.get('version', ''),
        "date": root.get('date', ''),
        "frame_count": len(frames),
        "time_range": {"start": times[0], "end": times[-1]},
        "res_files": sorted(set(f.get('resfile', '') for f in frames if f.get('resfile'))),
        "vres_files": sorted(set(f.get('vresfile', '') for f in frames if f.get('vresfile'))),
        "topo_files": sorted(set(f.get('topofile', '') for f in frames if f.get('topofile'))),
    }


def _parse_topo(result_dir: Path, topo_file: str = "topo_0.xml") -> dict:
    p = result_dir / topo_file
    if not p.exists():
        return {}
    model = ET.parse(str(p)).getroot().find('MODEL')
    if model is None:
        return {}
    femparts = [
        {
            "name": fp.get('GlobalName') or fp.get('name', ''),
            "nodes": int(fp.get('NumberOfNodes', 0)),
            "elements": int(fp.get('NumberOfElements', 0)),
        }
        for fp in model.findall('FEMPART')
    ]
    return {
        "instances": int(model.get('NumberOfInstances', 0)),
        "markers": int(model.get('NumberOfMarkers', 0)),
        "constraints": int(model.get('NumberOfConstraints', 0)),
        "loads": int(model.get('NumberOfLoads', 0)),
        "group_loads": int(model.get('NumberOfGroupLoads', 0)),
        "requests": int(model.get('NumberOfRequests', 0)),
        "femparts": femparts,
    }


def _parse_requests(result_dir: Path) -> dict:
    req_files = sorted(result_dir.glob("req_*.req"))
    if not req_files:
        return {}

    all_channels: list[str] = []
    channel_stats: dict[str, dict] = {}
    frame_count = 0
    t_start = t_end = None

    for rp in req_files:
        try:
            lines = rp.read_text(
                encoding="utf-8",
                errors="replace").splitlines()
        except Exception:
            continue
        if not lines:
            continue

        cols = lines[0].split()
        if not cols or cols[0].lower() != 'time':
            continue

        ch_names = cols[1:]
        all_channels.extend(ch_names)

        ch_min = [float('inf')] * len(ch_names)
        ch_max = [float('-inf')] * len(ch_names)

        data = [l for l in lines[2:] if l.strip()]
        if data:
            try:
                t_start = min(
                    t_start, float(
                        data[0].split()[0])) if t_start is not None else float(
                    data[0].split()[0])
                t_end = max(t_end, float(
                    data[-1].split()[0])) if t_end is not None else float(data[-1].split()[0])
                frame_count = max(frame_count, len(data))
            except (ValueError, IndexError):
                pass

            for row in data:
                vals = row.split()
                for j in range(len(ch_names)):
                    try:
                        v = float(vals[j + 1])
                        if v < ch_min[j]:
                            ch_min[j] = v
                        if v > ch_max[j]:
                            ch_max[j] = v
                    except (ValueError, IndexError):
                        pass

        for j, ch in enumerate(ch_names):
            if ch_min[j] != float('inf'):
                channel_stats[ch] = {"min": ch_min[j], "max": ch_max[j]}

    return {
        "file_count": len(req_files),
        "channel_count": len(all_channels),
        "channels": all_channels,
        "channel_stats": channel_stats,
        "frame_count": frame_count,
        "time_range": {"start": t_start, "end": t_end},
    }


def _parse_res_files(result_dir: Path) -> list:
    return [
        {"name": p.name, "size_bytes": p.stat().st_size}
        for p in sorted(result_dir.glob("*.res"))
    ]


def _parse_res_variable_stats(result_dir: Path) -> dict:
    """
    Read result_1.res (binary float64 frames) and compute per-variable min/max
    for every FEMPART / VFEMPART / RIGIDPART entry listed in topo_0.xml.

    Layout: overview.xml supplies per-frame startpos/length; topo_0.xml supplies
    per-variable byte offsets within each frame.  Frames are contiguous, so the
    file is loaded once as a 2-D numpy array [n_frames × frame_f64_len] and each
    variable is extracted with a single column slice.
    """
    if not _HAS_NUMPY:
        return {}

    overview_path = result_dir / "overview.xml"
    if not overview_path.exists():
        return {}

    ov_root = ET.parse(str(overview_path)).getroot()
    frames = ov_root.findall('Frame')
    if not frames:
        return {}

    # Only process the primary resfile (non-virtual)
    resfile = frames[0].get('resfile', '')
    if not resfile:
        return {}
    res_path = result_dir / resfile
    if not res_path.exists():
        return {}

    frame_len_bytes = int(frames[0].get('length', 0))
    if frame_len_bytes == 0 or frame_len_bytes % 8 != 0:
        return {}

    # Collect frames that belong to this resfile, in order
    res_frames = [(int(f.get('startpos', 0)), int(f.get('length', 0)))
                  for f in frames if f.get('resfile') == resfile]
    n_frames = len(res_frames)

    # Verify uniform, contiguous layout
    expected_starts = [i * frame_len_bytes for i in range(n_frames)]
    actual_starts = [sp for sp, _ in res_frames]
    if actual_starts != expected_starts:
        return {}

    # Load topo variable layout
    topo_name = frames[0].get('topofile', 'topo_0.xml')
    topo_path = result_dir / topo_name
    if not topo_path.exists():
        return {}
    topo_root = ET.parse(str(topo_path)).getroot()
    model = topo_root.find('MODEL')
    if model is None:
        return {}

    # Read entire file as 2-D float64 array [n_frames, values_per_frame]
    frame_f64_len = frame_len_bytes // 8
    raw = np.fromfile(str(res_path), dtype='<f8')
    # Trim to exact multiple of frame in case of trailing padding
    raw = raw[: n_frames * frame_f64_len]
    data = raw.reshape(n_frames, frame_f64_len)

    out: dict = {}
    for tag in ('FEMPART', 'VFEMPART', 'RIGIDPART'):
        for part in model.findall(tag):
            pname = part.get('GlobalName') or part.get('name', '')
            pdata: dict = {}
            for gname in (
                'PartVariables',
                'NodeVariables',
                    'ElementVariables'):
                vg = part.find(gname)
                if vg is None:
                    continue
                gdata: dict = {}
                for var in vg:
                    vname = var.get('name', '')
                    voff = int(var.get('offset', 0))
                    vsize = int(var.get('size', 0))
                    nc = int(var.get('NumberOfComponents', 1))
                    f64_s = voff // 8
                    f64_e = f64_s + vsize // 8
                    if f64_e > frame_f64_len:
                        continue
                    chunk = data[:, f64_s:f64_e]   # shape [n_frames, n_vals]
                    gdata[vname] = {
                        'components': nc,
                        'min': round(float(chunk.min()), 6),
                        'max': round(float(chunk.max()), 6),
                    }
                if gdata:
                    pdata[gname] = gdata
            if pdata:
                out[pname] = {'type': tag, **pdata}

    return out


def _parse_solver_log(result_dir: Path) -> dict:
    p = result_dir / "solver.log"
    if not p.exists():
        return {}
    data_lines = [l for l in p.read_text(encoding="utf-8", errors="replace").splitlines()
                  if l.strip() and not l.strip().upper().startswith('STEPS')]
    if not data_lines:
        return {}
    cols = data_lines[-1].split()
    try:
        return {
            "total_steps": int(float(cols[0])),
            "final_time": float(cols[1]),
            "final_step_size": float(cols[2]),
            "final_cpu_time": float(cols[-1]),
        }
    except (ValueError, IndexError):
        return {"raw_last_line": data_lines[-1]}


def _parse_solver_msg(result_dir: Path) -> dict:
    p = result_dir / "solver.msg"
    if not p.exists():
        return {}
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    warnings = [l.strip()
                for l in lines if l.strip().lower().startswith('warning')]
    errors = [l.strip()
              for l in lines if l.strip().lower().startswith('error')]
    return {
        "warning_count": len(warnings),
        "error_count": len(errors),
        "warnings": warnings[:10],
        "errors": errors[:10],
    }


# ── entry point ─────────────────────────────────────────────────────────

def TianXingAnalysis(dir_path: str) -> str:
    """
    Analyze a TianXing multibody dynamics case directory.
    Parses main.tdy (model + solver parameters) and result/ (frames, topology,
    request channels, solver log/messages).
    Returns a structured JSON summary.
    """
    root = Path(dir_path)
    tdy_path = root / "main.tdy"

    if not tdy_path.exists():
        return json.dumps(
            {"error": f"main.tdy not found in: {dir_path}"}, ensure_ascii=False)

    try:
        tdy = _parse_tdy(tdy_path)
    except Exception as exc:
        return json.dumps(
            {"error": f"Failed to parse main.tdy: {exc}"}, ensure_ascii=False)

    out: dict = {
        "intpar": tdy["intpar"],
        "accgrav": tdy["accgrav"],
        "parameters": tdy["parameters"],
        "units": tdy["units"],
        "model": tdy["model"],
    }

    result_dir = root / "result"
    if result_dir.is_dir():
        overview = _parse_overview(result_dir)
        topo_file = (overview.get("topo_files") or ["topo_0.xml"])[0]
        out["result"] = {
            "overview": overview,
            "topology": _parse_topo(result_dir, topo_file),
            "requests": _parse_requests(result_dir),
            "res_files": _parse_res_files(result_dir),
            "res_variables": _parse_res_variable_stats(result_dir),
            "solver_log": _parse_solver_log(result_dir),
            "solver_messages": _parse_solver_msg(result_dir),
        }

    folder = Path(__file__).resolve().parent / "ResultDocs" / "tianxing_analysis"
    files = [str(item) for item in folder.iterdir() if item.is_file()] if folder.is_dir() else []
    i = 0
    out['desc_files'] = {}
    for f in files:
        office_content = read_office(f)
        out['desc_files'][f'desc_{i}'] = office_content
        i = i + 1

    return json.dumps(out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    res = TianXingAnalysis(r'C:\Users\13054\Desktop\Rocket_Cable_TIANXING')
    with open('output.json', 'w', encoding='utf-8') as f:
        json.dump(json.loads(res), f, ensure_ascii=False, indent=4)
