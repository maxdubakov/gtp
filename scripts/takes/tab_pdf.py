"""A take's tab as a PDF with its playing techniques drawn (gtp.tab_pdf): the corrected tab when one is saved.

Usage:
  uv run scripts/takes/tab_pdf.py take=20261205_122549_unnamed5-line
  uv run scripts/takes/tab_pdf.py take=20261205_122549_unnamed5-line end=20
  uv run scripts/takes/tab_pdf.py take=... source=prediction out=/tmp/tab.pdf
"""

from pathlib import Path

import hydra

from gtp import REPO_ROOT, tab_pdf, takes


@hydra.main(version_base='1.3', config_path=str(REPO_ROOT / 'conf' / 'takes'), config_name='tab_pdf')
def main(cfg):
    d = takes.take_dir(REPO_ROOT / cfg.takes_dir, cfg.take)
    whole = cfg.start <= 0 and cfg.end is None
    span = '' if whole else f'_{cfg.start:g}-{"end" if cfg.end is None else format(cfg.end, "g")}s'
    out = Path(cfg.out) if cfg.out else REPO_ROOT / cfg.out_dir / f'{cfg.take}{span}.tab.pdf'
    out.parent.mkdir(parents=True, exist_ok=True)
    source = tab_pdf.write_take(d, out, start=cfg.start, end=cfg.end, source=cfg.source)
    print(f'Wrote {out} ({source} tab)')


if __name__ == '__main__':
    main()
