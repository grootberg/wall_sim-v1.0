import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union


PBH_COLUMNS = (
    't', 't_first', 't_last', 'mass', 'mass_lab', 'radius_max', 'radius_eff',
    'area', 'n_verts', 'v_COM_mag', 'centroid_x', 'centroid_y', 'centroid_z', 'region',
)


def _centroid_xyz(rec: Dict[str, Any]):
    c = rec.get('centroid')
    if isinstance(c, (list, tuple)) and len(c) >= 3:
        return float(c[0]), float(c[1]), float(c[2])
    if isinstance(c, str):
        try:
            p = json.loads(c)
            return float(p[0]), float(p[1]), float(p[2])
        except (json.JSONDecodeError, ValueError, TypeError, IndexError):
            pass
    return float('nan'), float('nan'), float('nan')


def save_pbh_txt(records: List[Dict[str, Any]],
                 path: Union[str, Path],
                 ) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['\t'.join(PBH_COLUMNS)]
    for rec in records:
        cx, cy, cz = _centroid_xyz(rec)
        region = rec.get('region', -1)
        row = [
            str(rec.get('t', '')),
            str(rec.get('t_first', '')),
            str(rec.get('t_last', '')),
            str(rec.get('mass', '')),
            str(rec.get('mass_lab', '')),
            str(rec.get('radius_max', '')),
            str(rec.get('radius_eff', '')),
            str(rec.get('area', '')),
            str(rec.get('n_verts', '')),
            str(rec.get('v_COM_mag', '')),
            str(cx), str(cy), str(cz),
            str(region),
        ]
        lines.append('\t'.join(row))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def load_pbh_txt(path: Union[str, Path]) -> List[Dict[str, Any]]:
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    rows = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not rows:
        return []
    header_cells: Sequence[str] = rows[0].split('\t')
    idx = {name: i for i, name in enumerate(header_cells)}
    out: List[Dict[str, Any]] = []
    for ln in rows[1:]:
        cells = ln.split('\t')
        while len(cells) < len(PBH_COLUMNS):
            cells.append('')
        def g(name: str) -> str:
            j = idx.get(name)
            if j is None or j >= len(cells):
                return ''
            return cells[j]

        def to_float(cell: str) -> float:
            try:
                return float(cell)
            except ValueError:
                return float('nan')

        def to_int(cell: str) -> int:
            try:
                return int(float(cell))
            except ValueError:
                return -1

        cx = to_float(g('centroid_x'))
        cy = to_float(g('centroid_y'))
        cz = to_float(g('centroid_z'))
        out.append({
            't': to_float(g('t')),
            't_first': to_float(g('t_first')),
            't_last': to_float(g('t_last')),
            'mass': to_float(g('mass')),
            'mass_lab': to_float(g('mass_lab')),
            'radius_max': to_float(g('radius_max')),
            'radius_eff': to_float(g('radius_eff')),
            'area': to_float(g('area')),
            'n_verts': to_int(g('n_verts')),
            'v_COM_mag': to_float(g('v_COM_mag')),
            'centroid': [cx, cy, cz],
            'region': to_int(g('region')),
        })
    return out
